"""Dual-Mode Flower (flwr 1.40.0) Persistent gRPC Coordinator on :8080.

- Mode 1 (Normal FL): Runs FedAvg fit_round + evaluate_round across HEALTHY clients only.
- Mode 2 (Targeted Rollout): Pushes Model v(t+1) + Global Prototypes ONLY to HEALTHY clients
  via Flower evaluate_round (with automatic WS/HTTP sync backup if a client proxy is reconnecting),
  explicitly SKIPPING AFFECTED_ISOLATED clients.
"""
from __future__ import annotations

import copy
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import flwr as fl
import numpy as np
import torch
from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    GetPropertiesIns,
    Parameters,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_manager import SimpleClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.criterion import Criterion
from flwr.server.server import Server
from flwr.server.strategy import FedAvg
from flwr.server.superlink.fleet.grpc_bidi.grpc_server import start_grpc_server
from sklearn.metrics import accuracy_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from server.client_registry import ClientRegistry
from shared.anonymizer import deserialize_graph
from shared.config import (
    FLOWER_HOST,
    FLOWER_PORT,
    MODELS_DIR,
    SEED,
    VALIDATION_GATE_BASE_4CLS_MIN,
    VALIDATION_GATE_NEW_CLS_MIN,
)
from shared.fcil_utils import (
    build_stitched_class_graphs,
    stitch_attack_subgraph_with_normal_bg,
    strip_to_core_data,
)
from shared.gat_model import BotnetGAT, compute_weights_sha256, load_model_checkpoint, save_model_checkpoint
from shared.ood_engine import DualSpaceOODEngine
from shared.schemas import (
    ClientDeployOutcome,
    FLRoundRecord,
    RetrainEpochMetric,
    RetrainResult,
    SerializedGraph,
)

logger = logging.getLogger("tnver5.flower_server")


class TargetClientCriterion(Criterion):
    """Selects ONLY Flower clients whose logical client_id is in the allowed healthy set."""

    def __init__(self, allowed_client_ids: Set[str], cid_resolver: Callable[[ClientProxy], Optional[str]]) -> None:
        self.allowed_client_ids = set(allowed_client_ids)
        self._resolve = cid_resolver

    def select(self, client: ClientProxy) -> bool:
        logical_id = self._resolve(client)
        return logical_id is not None and logical_id in self.allowed_client_ids


class DualModeStrategy(FedAvg):
    """FedAvg Strategy customized with HealthyClientCriterion & dynamic rollout/eval configs."""

    def __init__(
        self,
        criterion: Criterion,
        initial_parameters: Parameters,
        fit_config: Optional[Dict[str, Any]] = None,
        eval_config: Optional[Dict[str, Any]] = None,
        min_clients: int = 1,
    ) -> None:
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=min_clients,
            min_evaluate_clients=min_clients,
            min_available_clients=min_clients,
            initial_parameters=initial_parameters,
        )
        self._criterion = criterion
        self._fit_config = fit_config or {}
        self._eval_config = eval_config or {}

    def _target_sample_count(self, client_manager) -> int:
        avail = max(1, client_manager.num_available())
        allowed = getattr(self._criterion, "allowed_client_ids", None)
        if allowed:
            return max(1, min(avail, len(allowed)))
        return avail

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        clients = client_manager.sample(
            num_clients=self._target_sample_count(client_manager),
            min_num_clients=self.min_fit_clients,
            criterion=self._criterion,
        )
        cfg = dict(self._fit_config)
        cfg["server_round"] = server_round
        fit_ins = FitIns(parameters, cfg)
        return [(c, fit_ins) for c in clients]

    def configure_evaluate(self, server_round: int, parameters: Parameters, client_manager):
        clients = client_manager.sample(
            num_clients=self._target_sample_count(client_manager),
            min_num_clients=self.min_evaluate_clients,
            criterion=self._criterion,
        )
        cfg = dict(self._eval_config)
        cfg["server_round"] = server_round
        eval_ins = EvaluateIns(parameters, cfg)
        return [(c, eval_ins) for c in clients]


class ClassAwareFCILStrategy(DualModeStrategy):
    """Class-Aware FedAvg for Federated Class-Incremental Learning (FCIL).

    - Backbone & shared projection layers: standard sample-weighted FedAvg across ALL clients.
    - Output head `classifier.4` row `c`: averaged ONLY across clients that actually observed
      class `c` locally, preventing zero-sample non-victim peers from diluting the new attack row!
    """

    def __init__(
        self,
        criterion: Criterion,
        initial_parameters: Parameters,
        param_keys: List[str],
        num_classes: int,
        old_num_classes: int = 4,
        fit_config: Optional[Dict[str, Any]] = None,
        eval_config: Optional[Dict[str, Any]] = None,
        min_clients: int = 1,
    ) -> None:
        super().__init__(
            criterion=criterion,
            initial_parameters=initial_parameters,
            fit_config=fit_config,
            eval_config=eval_config,
            min_clients=min_clients,
        )
        self.param_keys = list(param_keys)
        self.num_classes = int(num_classes)
        self.old_num_classes = int(old_num_classes)
        self._last_global_weights: List[np.ndarray] = parameters_to_ndarrays(initial_parameters)

    def aggregate_fit(self, server_round: int, results, failures):
        if not results:
            return None, {}

        parsed: List[Tuple[List[np.ndarray], int, Set[int]]] = []
        total_examples = 0
        for _, fit_res in results:
            w_list = parameters_to_ndarrays(fit_res.parameters)
            n_ex = max(1, int(fit_res.num_examples))
            seen_raw = fit_res.metrics.get("seen_classes_json")
            seen_set: Set[int] = (
                set(int(c) for c in json.loads(str(seen_raw)))
                if seen_raw
                else set(range(self.num_classes))
            )
            parsed.append((w_list, n_ex, seen_set))
            total_examples += n_ex

        agg_weights: List[np.ndarray] = []
        for idx, key in enumerate(self.param_keys):
            if key in ("classifier.4.weight", "classifier.4.bias"):
                out_arr = self._last_global_weights[idx].copy().astype(np.float32)
                for cls_c in range(self.num_classes):
                    pos_contribs = [
                        (w_list[idx][cls_c], float(n_ex))
                        for w_list, n_ex, seen_set in parsed
                        if cls_c in seen_set
                    ]
                    if pos_contribs:
                        all_contribs = list(pos_contribs)
                        if server_round >= 2:
                            # Tiny 0.10x weight for peer true-FP-only calibration
                            neg_contribs = [
                                (w_list[idx][cls_c], 0.10 * float(n_ex))
                                for w_list, n_ex, seen_set in parsed
                                if cls_c not in seen_set
                            ]
                            all_contribs.extend(neg_contribs)
                        denom = float(sum(w for _, w in all_contribs))
                        out_arr[cls_c] = sum(
                            arr.astype(np.float32) * (w / denom) for arr, w in all_contribs
                        )
                # Weight Alignment (Zhao et al., CVPR 2020): cap new-class weight vector norm
                # at mean norm of base classes so new classes never bias logits over base 4 classes.
                if (
                    key == "classifier.4.weight"
                    and self.old_num_classes > 0
                    and self.num_classes > self.old_num_classes
                ):
                    base_norms = np.linalg.norm(out_arr[: self.old_num_classes], axis=1)
                    mean_base_norm = float(base_norms.mean())
                    for cls_c in range(self.old_num_classes, self.num_classes):
                        c_norm = float(np.linalg.norm(out_arr[cls_c]))
                        if c_norm > mean_base_norm * 1.05 and c_norm > 1e-6:
                            out_arr[cls_c] = out_arr[cls_c] * (mean_base_norm * 1.05 / c_norm)
                agg_weights.append(out_arr)
            else:
                denom = float(total_examples)
                avg_arr = sum(
                    w_list[idx].astype(np.float32) * (float(n_ex) / denom)
                    for w_list, n_ex, _ in parsed
                )
                agg_weights.append(avg_arr)

        self._last_global_weights = [a.copy() for a in agg_weights]
        return ndarrays_to_parameters(agg_weights), {}


class PersistentFlowerCoordinator:
    """Hosts a continuous Flower gRPC Server (:8080) inside FastAPI without main-thread signal traps."""

    def __init__(
        self,
        registry: ClientRegistry,
        host: str = FLOWER_HOST,
        port: int = FLOWER_PORT,
        models_dir: Optional[Path] = None,
    ) -> None:
        self.registry = registry
        self.host = host
        self.port = port
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.client_manager = SimpleClientManager()
        self._grpc_server = None
        self._lock = threading.Lock()
        self._cid_to_logical: Dict[str, str] = {}
        self.running: bool = False

    def start(self) -> None:
        if self.running:
            return
        address = f"{self.host}:{self.port}"
        try:
            self._grpc_server = start_grpc_server(
                client_manager=self.client_manager,
                server_address=address,
            )
            self.running = True
            logger.info("Flower persistent gRPC server listening on %s", address)
        except Exception as exc:
            logger.error("Failed to start Flower gRPC server on %s: %s", address, exc)
            self.running = False

    def stop(self) -> None:
        if self._grpc_server is not None:
            try:
                self._grpc_server.stop(grace=0)
            except Exception:
                pass
            self._grpc_server = None
        self.running = False

    def _resolve_logical_id(self, proxy: ClientProxy) -> Optional[str]:
        if proxy.cid in self._cid_to_logical:
            return self._cid_to_logical[proxy.cid]
        try:
            res = proxy.get_properties(GetPropertiesIns(config={}), timeout=4.0, group_id=0)
            cid_logical = res.properties.get("client_id")
            if cid_logical:
                self._cid_to_logical[proxy.cid] = str(cid_logical)
                return str(cid_logical)
        except Exception:
            pass
        return None

    def get_connected_flower_clients(self) -> Dict[str, ClientProxy]:
        """Return mapping logical_client_id -> active Flower ClientProxy."""
        active: Dict[str, ClientProxy] = {}
        for proxy in list(self.client_manager.all().values()):
            lid = self._resolve_logical_id(proxy)
            if lid:
                active[lid] = proxy
        return active

    def run_fedavg_rounds(
        self,
        checkpoint_path: Path,
        current_version: int,
        class_names: List[str],
        mitigation_families: Dict[str, str],
        rounds: int = 2,
        local_epochs: int = 2,
    ) -> Tuple[List[FLRoundRecord], Optional[Path], Optional[str], int]:
        """Mode 1: Run Flower FedAvg rounds exclusively across HEALTHY connected clients."""
        with self._lock:
            healthy_ids = set(self.registry.get_healthy_client_ids())
            skipped_ids = self.registry.get_isolated_client_ids()
            connected = self.get_connected_flower_clients()
            eligible_ids = sorted(healthy_ids & set(connected.keys()))

            if not eligible_ids:
                raise RuntimeError(
                    f"No HEALTHY Flower clients connected on gRPC :{self.port}. "
                    f"(Healthy in registry: {sorted(healthy_ids)}, Connected via Flower: {sorted(connected.keys())})"
                )

            model, ckpt_info = load_model_checkpoint(checkpoint_path, device="cpu")
            params = ndarrays_to_parameters(model.get_numpy_weights())

            criterion = TargetClientCriterion(set(eligible_ids), self._resolve_logical_id)
            fit_cfg = {
                "local_epochs": local_epochs,
                "lr": 0.0008,
                "version": current_version,
                "class_names_json": json.dumps(class_names),
            }
            eval_cfg = {
                "apply_update": False,
                "version": current_version,
                "class_names_json": json.dumps(class_names),
            }
            strategy = DualModeStrategy(
                criterion=criterion,
                initial_parameters=params,
                fit_config=fit_cfg,
                eval_config=eval_cfg,
                min_clients=1,
            )
            fl_server = Server(client_manager=self.client_manager, strategy=strategy)
            fl_server.parameters = params

            records: List[FLRoundRecord] = []
            for r_idx in range(1, rounds + 1):
                fit_out = fl_server.fit_round(server_round=r_idx, timeout=60.0)
                if fit_out is None or fit_out[0] is None:
                    raise RuntimeError(f"Flower fit_round {r_idx} returned no aggregated weights.")
                agg_params, _, (fit_results, _) = fit_out
                fl_server.parameters = agg_params

                train_losses = [
                    float(res.metrics.get("train_loss", 0.0)) for _, res in fit_results
                ]
                avg_loss = sum(train_losses) / max(1, len(train_losses))

                # Evaluate aggregated parameters across the same healthy clients
                eval_out = fl_server.evaluate_round(server_round=r_idx, timeout=60.0)
                accs: List[float] = []
                f1s: List[float] = []
                participants: List[str] = []
                if eval_out is not None:
                    _, _, (eval_results, _) = eval_out
                    for _, eres in eval_results:
                        accs.append(float(eres.metrics.get("accuracy", 0.0)))
                        f1s.append(float(eres.metrics.get("macro_f1", 0.0)))
                        if "client_id" in eres.metrics:
                            participants.append(str(eres.metrics["client_id"]))

                records.append(
                    FLRoundRecord(
                        round_number=r_idx,
                        model_version=current_version + 1,
                        participating_clients=sorted(participants or eligible_ids),
                        skipped_clients=skipped_ids,
                        avg_loss=round(avg_loss, 4),
                        global_acc=round(sum(accs) / max(1, len(accs)), 2),
                        macro_f1=round(sum(f1s) / max(1, len(f1s)), 2),
                    )
                )

            # Persist updated FedAvg checkpoint as next minor/global version
            new_version = current_version + 1
            final_weights = parameters_to_ndarrays(fl_server.parameters)
            model.set_numpy_weights(final_weights)
            out_ckpt = self.models_dir / f"global_model_v{new_version}.pth"
            sha = save_model_checkpoint(
                model=model,
                path=out_ckpt,
                version=new_version,
                class_names=class_names,
                prototypes=ckpt_info.get("prototypes"),
                mitigation_families=mitigation_families,
                metadata={"origin": "flower_fedavg", "rounds": rounds, "clients": eligible_ids},
            )
            return records, out_ckpt, sha, new_version

    @staticmethod
    @torch.no_grad()
    def _eval_split(model: BotnetGAT, graphs: Sequence[Data], device: str = "cpu") -> float:
        if not graphs:
            return 100.0
        model.eval()
        loader = DataLoader(list(graphs), batch_size=32, shuffle=False)
        preds: List[int] = []
        targets: List[int] = []
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            preds.extend(out.argmax(dim=-1).cpu().numpy().tolist())
            targets.extend(batch.y.cpu().numpy().tolist())
        return float(accuracy_score(targets, preds) * 100.0)

    @staticmethod
    def _calibrate_federated_head_ccvr(
        model: BotnetGAT,
        teacher_model: BotnetGAT,
        old_num_classes: int,
        base_train_graphs: Sequence[Data],
        prior_train_graphs: Sequence[Data],
        new_train_graphs: Sequence[Data],
        device: str = "cpu",
        steps: int = 40,
    ) -> None:
        """CCVR (Luo et al., NeurIPS 2021) Convex Linear-Head Calibration with LwF for Non-IID FCIL.

        Freezes 100% of the federated GATv2 backbone & shared projection (`classifier.0/1`)
        learned across all Edge Clients via Flower FedAvg, and solves the strictly convex
        final linear layer (`classifier.4`, 64xK params) on train replay + anonymized incident
        subgraphs (never touching validation splits) with LwF distillation from `teacher_model`.
        """
        calib_graphs = list(base_train_graphs) + list(prior_train_graphs) + list(new_train_graphs)[:44]
        if not calib_graphs:
            return

        model.eval()
        teacher_model.eval()
        feats_list: List[torch.Tensor] = []
        t_logits_list: List[torch.Tensor] = []
        ys_list: List[torch.Tensor] = []
        with torch.no_grad():
            loader = DataLoader(calib_graphs, batch_size=64, shuffle=False)
            for batch in loader:
                batch = batch.to(device)
                g_emb = model.encode_graph(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                h = model.classifier[2](model.classifier[1](model.classifier[0](g_emb)))
                t_out = teacher_model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                feats_list.append(h.cpu())
                t_logits_list.append(t_out.cpu())
                ys_list.append(batch.y.cpu())

        feats = torch.cat(feats_list, dim=0).to(device)
        t_logits = torch.cat(t_logits_list, dim=0).to(device)
        ys = torch.cat(ys_list, dim=0).to(device)
        old_mask = ys < old_num_classes

        head: torch.nn.Linear = model.classifier[4]  # type: ignore[assignment]
        anchor_w = head.weight.detach().clone()
        anchor_b = head.bias.detach().clone()

        # Slightly upweight base 4 classes (0..3) so non-IID new-class samples never erode base accuracy
        num_cls = head.out_features
        cls_weights = torch.ones(num_cls, device=device)
        cls_weights[: min(4, num_cls)] = 1.4
        crit = torch.nn.CrossEntropyLoss(weight=cls_weights)
        kd_temp = 2.0

        opt = torch.optim.AdamW(head.parameters(), lr=0.012, weight_decay=1e-4)
        for _ in range(steps):
            opt.zero_grad()
            logits = head(feats)
            ce = crit(logits, ys)
            if old_mask.any():
                s_log_p = torch.log_softmax(logits[old_mask, :old_num_classes] / kd_temp, dim=-1)
                t_p = torch.softmax(t_logits[old_mask, :old_num_classes] / kd_temp, dim=-1)
                kd = torch.nn.functional.kl_div(s_log_p, t_p, reduction="batchmean") * (kd_temp ** 2)
            else:
                kd = torch.tensor(0.0, device=device)
            reg = (
                1.5 * ((head.weight[:old_num_classes] - anchor_w[:old_num_classes]) ** 2).mean()
                + 1.5 * ((head.bias[:old_num_classes] - anchor_b[:old_num_classes]) ** 2).mean()
                + 0.1 * ((head.weight - anchor_w) ** 2).mean()
            )
            (ce + 1.8 * kd + reg).backward()
            opt.step()
        model.eval()

    def run_fcil_retrain_rounds(
        self,
        incident_id: str,
        run_id: int,
        current_checkpoint_path: Path,
        current_class_names: List[str],
        current_mitigation_families: Dict[str, str],
        target_version: int,
        assigned_label: str,
        label_mode: str,
        mitigation_family: str,
        victim_client_ids: List[str],
        anonymized_graphs: List[SerializedGraph],
        base_train: List[Data],
        base_val: List[Data],
        prior_store: Dict[int, Dict[str, List[Data]]],
        fl_rounds: int = 5,
        epochs: int = 15,
        backbone_lr: float = 3e-4,
        head_lr: float = 3e-3,
        on_epoch: Optional[Callable[[RetrainEpochMetric], None]] = None,
    ) -> Tuple[RetrainResult, Optional[Dict[str, Any]], List[FLRoundRecord], Dict[int, Dict[str, List[Data]]]]:
        """Mode 2 Pure Federated FCIL: Server expands weights (K -> K+1) & sends parameters + label
        down to ALL connected Edge Clients via Flower gRPC; clients retrain locally and Server
        aggregates with Class-Aware FedAvg + Validation Gate.
        """
        with self._lock:
            # Wait briefly for Flower clients (especially victim client) to finish gRPC handshake
            victim_set = set(victim_client_ids)
            connected = self.get_connected_flower_clients()
            deadline = time.time() + 6.0
            while time.time() < deadline and not (victim_set & set(connected.keys())):
                time.sleep(0.3)
                connected = self.get_connected_flower_clients()

            eligible_ids = sorted(connected.keys())
            if not eligible_ids:
                raise RuntimeError(
                    f"No Flower clients connected on gRPC :{self.port} for Federated FCIL retraining."
                )
            if not (victim_set & set(eligible_ids)):
                raise RuntimeError(
                    f"Victim client(s) {sorted(victim_set)} not connected via Flower gRPC "
                    f"(connected: {eligible_ids})."
                )

            torch.manual_seed(SEED + target_version)
            rng = np.random.default_rng(SEED + target_version)

            model, _ = load_model_checkpoint(current_checkpoint_path, device="cpu")
            old_num_classes = int(model.classifier[4].out_features)
            teacher_model = copy.deepcopy(model)
            teacher_model.eval()
            for p in teacher_model.parameters():
                p.requires_grad_(False)

            new_class_names = list(current_class_names)
            new_mit_fams = dict(current_mitigation_families)
            if label_mode == "MERGE_VARIANT" and assigned_label in new_class_names:
                target_cls_id = new_class_names.index(assigned_label)
            else:
                if assigned_label in new_class_names:
                    target_cls_id = new_class_names.index(assigned_label)
                else:
                    target_cls_id = len(new_class_names)
                    new_class_names.append(assigned_label)
                    model.expand_classes(len(new_class_names))
            new_mit_fams[assigned_label] = mitigation_family

            # Build Server Validation Gate splits & Prototype calibration pool (same apples-to-apples split)
            base_train_clean = [strip_to_core_data(g) for g in base_train]
            base_val_clean = [strip_to_core_data(g) for g in base_val]
            normal_bg_pool = [g for g in base_train_clean if int(g.y.item()) == 0]
            normal_val_pool = [g for g in base_val_clean if int(g.y.item()) == 0]

            raw_subgraphs = [deserialize_graph(sg, label_id=target_cls_id) for sg in anonymized_graphs]
            n_raw = len(raw_subgraphs)
            val_split_idx = max(1, n_raw // 4)
            if n_raw >= 4:
                sub_val_src = raw_subgraphs[:val_split_idx]
                sub_train_src = raw_subgraphs[val_split_idx:]
            else:
                sub_train_src = raw_subgraphs
                sub_val_src = raw_subgraphs

            new_val_graphs: List[Data] = []
            for i in range(20):
                src_sub = sub_val_src[i % len(sub_val_src)]
                bg_g = normal_val_pool[int(rng.integers(0, len(normal_val_pool)))]
                new_val_graphs.append(
                    stitch_attack_subgraph_with_normal_bg(
                        src_sub, bg_g, label_id=target_cls_id, rng=rng, noise_std=0.09
                    )
                )

            new_proto_graphs = build_stitched_class_graphs(
                raw_subgraphs=sub_train_src,
                normal_bg_pool=normal_bg_pool,
                label_id=target_cls_id,
                rng=rng,
                n_stitched=44,
                n_direct=12,
                noise_std=0.07,
            )

            prior_train: List[Data] = []
            prior_val: List[Data] = []
            for cid_k, bundle_k in prior_store.items():
                if int(cid_k) != target_cls_id and int(cid_k) < len(new_class_names):
                    prior_train.extend([strip_to_core_data(g) for g in bundle_k.get("train", [])])
                    prior_val.extend([strip_to_core_data(g) for g in bundle_k.get("val", [])])
            all_val_dataset = list(base_val_clean) + prior_val + new_val_graphs

            # Split total epochs cleanly into Flower rounds x local epochs per client
            eff_rounds = max(2, min(int(fl_rounds), max(2, int(epochs))))
            local_epochs = max(2, int(round(float(epochs) / float(eff_rounds))))

            params = ndarrays_to_parameters(model.get_numpy_weights())
            param_keys = list(model.state_dict().keys())
            criterion = TargetClientCriterion(set(eligible_ids), self._resolve_logical_id)
            fit_cfg: Dict[str, Any] = {
                "mode": "fcil_retrain",
                "incident_id": incident_id,
                "version": int(target_version),
                "target_cls_id": int(target_cls_id),
                "old_num_classes": int(old_num_classes),
                "class_names_json": json.dumps(new_class_names),
                "victim_client_ids_json": json.dumps(sorted(victim_set)),
                "local_epochs": int(local_epochs),
                "total_rounds": int(eff_rounds),
                "backbone_lr": float(backbone_lr),
                "head_lr": float(head_lr),
                "seed": int(SEED),
            }
            strategy = ClassAwareFCILStrategy(
                criterion=criterion,
                initial_parameters=params,
                param_keys=param_keys,
                num_classes=len(new_class_names),
                old_num_classes=old_num_classes,
                fit_config=fit_cfg,
                min_clients=1,
            )
            fl_server = Server(client_manager=self.client_manager, strategy=strategy)
            fl_server.parameters = params

            best_state = copy.deepcopy(model.state_dict())
            best_score = (-1.0, -1.0, -1.0)
            best_metrics = (0.0, 0.0, 0.0, 0.0)
            epoch_history: List[RetrainEpochMetric] = []
            fl_records: List[FLRoundRecord] = []
            participants_seen: Set[str] = set()

            for r_idx in range(1, eff_rounds + 1):
                fit_out = fl_server.fit_round(server_round=r_idx, timeout=90.0)
                if fit_out is None or fit_out[0] is None:
                    raise RuntimeError(f"Flower FCIL fit_round {r_idx} returned no aggregated weights.")
                agg_params, _, (fit_results, _) = fit_out
                fl_server.parameters = agg_params

                agg_weights = parameters_to_ndarrays(agg_params)
                model.set_numpy_weights(agg_weights)
                # CCVR (NeurIPS 2021): calibrate only final linear head classifier.4 on train splits
                # after Flower FedAvg to remove non-IID class-prior bias while keeping federated backbone intact
                self._calibrate_federated_head_ccvr(
                    model=model,
                    teacher_model=teacher_model,
                    old_num_classes=old_num_classes,
                    base_train_graphs=base_train_clean,
                    prior_train_graphs=prior_train,
                    new_train_graphs=new_proto_graphs,
                )
                fl_server.parameters = ndarrays_to_parameters(model.get_numpy_weights())
                strategy._last_global_weights = model.get_numpy_weights()

                round_losses = [float(res.metrics.get("train_loss", 0.0)) for _, res in fit_results]
                avg_loss = sum(round_losses) / max(1, len(round_losses))
                round_clients = sorted(
                    str(res.metrics.get("client_id") or self._resolve_logical_id(proxy) or "")
                    for proxy, res in fit_results
                )
                round_clients = [c for c in round_clients if c]
                participants_seen.update(round_clients)

                base_acc = self._eval_split(model, base_val_clean)
                new_acc = self._eval_split(model, new_val_graphs)
                overall_acc = self._eval_split(model, all_val_dataset)

                ep_metric = RetrainEpochMetric(
                    epoch=r_idx,
                    total_epochs=eff_rounds,
                    loss=round(avg_loss, 4),
                    base_4cls_acc=round(base_acc, 2),
                    new_cls_acc=round(new_acc, 2),
                    overall_acc=round(overall_acc, 2),
                )
                epoch_history.append(ep_metric)
                if on_epoch:
                    on_epoch(ep_metric)

                fl_records.append(
                    FLRoundRecord(
                        round_number=r_idx,
                        model_version=target_version,
                        participating_clients=round_clients or eligible_ids,
                        skipped_clients=[],
                        avg_loss=round(avg_loss, 4),
                        global_acc=round(overall_acc, 2),
                        macro_f1=round(min(base_acc, new_acc), 2),
                    )
                )

                passes = (
                    1.0
                    if (
                        base_acc >= VALIDATION_GATE_BASE_4CLS_MIN
                        and new_acc >= VALIDATION_GATE_NEW_CLS_MIN
                    )
                    else 0.0
                )
                score_tuple = (passes, overall_acc, base_acc + new_acc)
                if score_tuple >= best_score:
                    best_score = score_tuple
                    best_state = copy.deepcopy(model.state_dict())
                    best_metrics = (avg_loss, base_acc, new_acc, overall_acc)

            # Load best aggregated global model & run Pre-Release Validation Gate
            model.load_state_dict(best_state)
            model.eval()
            final_loss, final_base_acc, final_new_acc, final_overall_acc = best_metrics
            participants_list = sorted(participants_seen or set(eligible_ids))

            gate_passed = (
                final_base_acc >= VALIDATION_GATE_BASE_4CLS_MIN
                and final_new_acc >= VALIDATION_GATE_NEW_CLS_MIN
            )
            gate_details = (
                f"PASSED [Federated FCIL: {eff_rounds} FL rounds × {local_epochs} local epochs | "
                f"Clients: {', '.join(participants_list)}] "
                f"(Base 4-Class {final_base_acc:.2f}% >= {VALIDATION_GATE_BASE_4CLS_MIN:.1f}%, "
                f"New Class '{assigned_label}' {final_new_acc:.2f}% >= {VALIDATION_GATE_NEW_CLS_MIN:.1f}%)"
                if gate_passed
                else f"FAILED [Federated FCIL: {eff_rounds} FL rounds] "
                f"(Base 4-Class {final_base_acc:.2f}% vs {VALIDATION_GATE_BASE_4CLS_MIN:.1f}%, "
                f"New Class '{assigned_label}' {final_new_acc:.2f}% vs {VALIDATION_GATE_NEW_CLS_MIN:.1f}%)"
            )

            ckpt_path_str: Optional[str] = None
            ckpt_sha: Optional[str] = None
            global_prototypes_dict: Optional[Dict[str, Any]] = None
            updated_prior_store = dict(prior_store)

            if gate_passed:
                proto_graphs = list(base_train_clean) + prior_train + new_proto_graphs
                ood_engine = DualSpaceOODEngine(class_names=new_class_names, version=target_version)
                proto_payload = ood_engine.fit_from_graphs(
                    model=model,
                    graphs=proto_graphs,
                    class_names=new_class_names,
                    version=target_version,
                    device="cpu",
                )
                global_prototypes_dict = proto_payload.model_dump()

                out_ckpt = self.models_dir / f"global_model_v{target_version}.pth"
                ckpt_sha = save_model_checkpoint(
                    model=model,
                    path=out_ckpt,
                    version=target_version,
                    class_names=new_class_names,
                    prototypes=global_prototypes_dict,
                    mitigation_families=new_mit_fams,
                    metadata={
                        "origin": "federated_fcil",
                        "incident_id": incident_id,
                        "assigned_label": assigned_label,
                        "fl_rounds": eff_rounds,
                        "local_epochs": local_epochs,
                        "participants": participants_list,
                        "base_4cls_acc": round(final_base_acc, 2),
                        "new_cls_acc": round(final_new_acc, 2),
                        "overall_acc": round(final_overall_acc, 2),
                    },
                )
                ckpt_path_str = str(out_ckpt)
                updated_prior_store[target_cls_id] = {
                    "train": new_proto_graphs[:44],
                    "val": new_val_graphs[:16],
                }

            result = RetrainResult(
                incident_id=incident_id,
                run_id=run_id,
                target_version=target_version,
                class_names=new_class_names,
                epochs_run=eff_rounds,
                final_loss=round(final_loss, 4),
                base_4cls_acc=round(final_base_acc, 2),
                new_cls_acc=round(final_new_acc, 2),
                overall_acc=round(final_overall_acc, 2),
                gate_passed=gate_passed,
                gate_details=gate_details,
                checkpoint_path=ckpt_path_str,
                checkpoint_sha256=ckpt_sha,
                retrain_mode="federated",
                participating_clients=participants_list,
                fl_rounds_run=eff_rounds,
                epoch_history=epoch_history,
            )
            return result, global_prototypes_dict, fl_records, updated_prior_store

    def push_rollout_via_flower(
        self,
        checkpoint_path: Path,
        version: int,
        target_client_ids: List[str],
    ) -> Dict[str, ClientDeployOutcome]:
        """Mode 2: Push Model v(N) + Schema + Prototypes via Flower evaluate_round to target healthy clients."""
        outcomes: Dict[str, ClientDeployOutcome] = {}
        with self._lock:
            connected = self.get_connected_flower_clients()
            flower_targets = [cid for cid in target_client_ids if cid in connected]
            if not flower_targets:
                return outcomes

            model, ckpt_info = load_model_checkpoint(checkpoint_path, device="cpu")
            weights = model.get_numpy_weights()
            params = ndarrays_to_parameters(weights)
            class_names = list(ckpt_info["class_names"])
            prototypes = ckpt_info.get("prototypes")
            mit_fams = ckpt_info.get("mitigation_families", {})
            sha = str(ckpt_info.get("sha256", compute_weights_sha256(weights)))

            criterion = TargetClientCriterion(set(flower_targets), self._resolve_logical_id)
            eval_cfg: Dict[str, Any] = {
                "apply_update": True,
                "version": int(version),
                "class_names_json": json.dumps(class_names),
                "mitigation_families_json": json.dumps(mit_fams),
                "sha256": sha,
            }
            if prototypes:
                eval_cfg["prototypes_json"] = json.dumps(prototypes)

            strategy = DualModeStrategy(
                criterion=criterion,
                initial_parameters=params,
                eval_config=eval_cfg,
                min_clients=1,
            )
            fl_server = Server(client_manager=self.client_manager, strategy=strategy)
            fl_server.parameters = params

            eval_out = fl_server.evaluate_round(server_round=version, timeout=60.0)
            if eval_out is not None:
                _, _, (eval_results, _) = eval_out
                for proxy, eres in eval_results:
                    cid = str(eres.metrics.get("client_id") or self._resolve_logical_id(proxy) or "")
                    if not cid:
                        continue
                    domain = str(eres.metrics.get("domain", self.registry.get_client(cid)["domain"]))
                    acc = float(eres.metrics.get("accuracy", 0.0))
                    f1 = float(eres.metrics.get("macro_f1", 0.0))
                    self.registry.record_deploy_fedeval(
                        client_id=cid,
                        model_version=version,
                        class_names=class_names,
                        fedeval_metrics={
                            "accuracy": acc,
                            "macro_f1": f1,
                            "num_graphs": int(eres.num_examples),
                            "version": version,
                            "transport": "flower_grpc",
                        },
                    )
                    outcomes[cid] = ClientDeployOutcome(
                        client_id=cid,
                        domain=domain,
                        status="HEALTHY",
                        action="PUSH",
                        reason=f"Hot-reloaded v{version} + FedEval via Flower gRPC",
                        model_version=version,
                        fedeval_accuracy=acc,
                        fedeval_macro_f1=f1,
                        fedeval_num_graphs=int(eres.num_examples),
                        transport="flower_grpc",
                    )
        return outcomes
