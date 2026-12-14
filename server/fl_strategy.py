"""Dual-Mode Flower (flwr 1.40.0) Persistent gRPC Coordinator on :8080.

- Mode 1 (Normal FL): Runs FedAvg fit_round + evaluate_round across HEALTHY clients only.
- Mode 2 (Targeted Rollout): Pushes Model v(t+1) + Global Prototypes ONLY to HEALTHY clients
  via Flower evaluate_round (with automatic WS/HTTP sync backup if a client proxy is reconnecting),
  explicitly SKIPPING AFFECTED_ISOLATED clients.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import flwr as fl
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

from server.client_registry import ClientRegistry
from shared.config import FLOWER_HOST, FLOWER_PORT, MODELS_DIR
from shared.gat_model import compute_weights_sha256, load_model_checkpoint, save_model_checkpoint
from shared.schemas import ClientDeployOutcome, FLRoundRecord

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

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        clients = client_manager.sample(
            num_clients=max(1, client_manager.num_available()),
            min_num_clients=self.min_fit_clients,
            criterion=self._criterion,
        )
        cfg = dict(self._fit_config)
        cfg["server_round"] = server_round
        fit_ins = FitIns(parameters, cfg)
        return [(c, fit_ins) for c in clients]

    def configure_evaluate(self, server_round: int, parameters: Parameters, client_manager):
        clients = client_manager.sample(
            num_clients=max(1, client_manager.num_available()),
            min_num_clients=self.min_evaluate_clients,
            criterion=self._criterion,
        )
        cfg = dict(self._eval_config)
        cfg["server_round"] = server_round
        eval_ins = EvaluateIns(parameters, cfg)
        return [(c, eval_ins) for c in clients]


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
