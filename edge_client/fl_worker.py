"""Thread 2: Flower (flwr) gRPC Edge Client for Mode 1 (FedAvg when HEALTHY) & Mode 2 (FedEval Rollout)."""
from __future__ import annotations

import copy
import json
import logging
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch_geometric.loader import DataLoader

from edge_client.health_monitor import EdgeHealthMonitor
from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import LocalGraphStore
from shared.config import BASE_CLASS_NAMES, SEED
from shared.fcil_utils import build_stitched_class_graphs, exclude_holdout_graphs, strip_to_core_data
from shared.gat_model import BotnetGAT
from shared.schemas import GatewayTelemetry

logger = logging.getLogger("tnver5.fl_worker")

# Weight of the old-class penultimate-feature distillation term in FCIL retraining
FCIL_FEATURE_DISTILL_WEIGHT = 0.5


class EdgeFlowerClient(fl.client.NumPyClient):
    """Flower NumPyClient enforcing strict isolation: refuses fit() if AFFECTED_ISOLATED."""

    def __init__(
        self,
        client_id: str,
        domain: str,
        model_store: ThreadSafeModelStore,
        graph_store: LocalGraphStore,
        health_monitor: EdgeHealthMonitor,
        on_model_updated: Optional[Callable[[int, List[str], float], None]] = None,
        on_train_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        telemetry_getter: Optional[Callable[[], GatewayTelemetry]] = None,
    ) -> None:
        self.client_id = client_id
        self.domain = domain
        self.model_store = model_store
        self.graph_store = graph_store
        self.health_monitor = health_monitor
        self.on_model_updated = on_model_updated
        # Local convergence telemetry (loss / accuracy per local epoch) for the Edge UI table
        self.on_train_progress = on_train_progress
        # Live IoT Gateway telemetry: FCIL training is refused while the gateway is still under load
        self.telemetry_getter = telemetry_getter
        # Cached Round-1 pre-expansion teacher & weight anchor for Federated FCIL LwF
        self._fcil_anchor_key: Optional[Tuple[int, int]] = None
        self._fcil_teacher: Optional[BotnetGAT] = None
        self._fcil_anchor_state: Optional[Dict[str, torch.Tensor]] = None

    def _emit_progress(self, event: str, **data: Any) -> None:
        if self.on_train_progress is None:
            return
        try:
            self.on_train_progress({"event": event, "client_id": self.client_id, **data})
        except Exception:
            logger.debug("[%s] train progress callback failed", self.client_id, exc_info=True)

    @torch.no_grad()
    def _local_test_accuracy(self, model: BotnetGAT) -> Optional[float]:
        """Accuracy on this client's own held-out local test split (never leaves the Edge)."""
        test_graphs = [strip_to_core_data(g) for g in self.graph_store.test_graphs]
        if not test_graphs:
            return None
        was_training = model.training
        model.eval()
        correct = 0
        total = 0
        for batch in DataLoader(test_graphs, batch_size=64, shuffle=False):
            batch = batch.to(self.model_store.device)
            pred = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).argmax(dim=-1)
            correct += int((pred == batch.y).sum().item())
            total += int(batch.y.numel())
        if was_training:
            model.train()
        return round(100.0 * correct / max(1, total), 2)

    def gateway_pressure(self) -> Optional[str]:
        """Gateway-impact condition still active on this Edge right now, or None when calm."""
        if self.telemetry_getter is None:
            return None
        try:
            telemetry = self.telemetry_getter()
        except Exception:
            logger.warning("[%s] Gateway telemetry unavailable for the FCIL load check", self.client_id, exc_info=True)
            return None
        impact = self.health_monitor.detect_training_pressure(telemetry)
        return impact.value if impact is not None else None

    def get_properties(self, config: Dict[str, Any]) -> Dict[str, Any]:
        snap = self.model_store.get_snapshot()
        return {
            "client_id": self.client_id,
            "domain": self.domain,
            "status": self.health_monitor.status.value,
            "model_version": int(snap.version),
            "num_classes": len(snap.class_names),
            "local_graph_count": len(self.graph_store.graphs),
            # Lets the Cloud refuse to start FCIL while a victim is still under attack load
            "gateway_pressure": self.gateway_pressure() or "",
        }

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        snap = self.model_store.get_snapshot()
        return snap.model.get_numpy_weights()

    def fit(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """Mode 1 Normal FL (HEALTHY only) & Mode 2 Federated FCIL Retraining (Client-side LwF + Replay)."""
        mode = str(config.get("mode", "fedavg"))
        if mode == "fcil_retrain":
            return self._fit_fcil_retrain(parameters, config)

        if not self.health_monitor.is_healthy():
            raise RuntimeError(
                f"Client {self.client_id} is {self.health_monitor.status.value}; "
                "local FL training is strictly forbidden during incident isolation."
            )
        if not self.graph_store.has_data():
            raise RuntimeError(
                f"Client {self.client_id} has no provisioned local graphs. Run `socctl distribute-data`."
            )

        local_epochs = int(config.get("local_epochs", 2))
        lr = float(config.get("lr", 0.001))
        class_names = json.loads(config.get("class_names_json", json.dumps(self.model_store.class_names)))
        version = int(config.get("version", self.model_store.version))

        # Work on an isolated local copy so live inference thread is never affected mid-epoch
        train_model = BotnetGAT(num_classes=len(class_names)).to(self.model_store.device)
        train_model.set_numpy_weights(parameters)
        train_model.train()

        loader = self.graph_store.get_train_loader(batch_size=32, shuffle=True)
        optimizer = torch.optim.AdamW(train_model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        server_round = int(config.get("server_round", 1))
        self._emit_progress(
            "round_start",
            mode="fedavg",
            version_from=int(self.model_store.version),
            version_to=version,
            class_names=list(class_names),
            target_class=None,
            role="peer",
            server_round=server_round,
            total_rounds=int(config.get("total_rounds", 0) or 0),
            local_epochs=local_epochs,
        )
        total_loss = 0.0
        total_samples = 0
        for ep_i in range(local_epochs):
            epoch_loss = 0.0
            n_graphs = 0
            n_correct = 0
            for batch in loader:
                batch = batch.to(self.model_store.device)
                optimizer.zero_grad()
                out = train_model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                loss = criterion(out, batch.y)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * batch.num_graphs
                n_graphs += batch.num_graphs
                n_correct += int((out.detach().argmax(dim=-1) == batch.y).sum().item())
            total_loss = epoch_loss / max(1, n_graphs)
            total_samples = n_graphs
            self._emit_progress(
                "epoch",
                mode="fedavg",
                version_to=version,
                server_round=server_round,
                epoch=ep_i + 1,
                local_epochs=local_epochs,
                loss=round(float(total_loss), 4),
                train_acc=round(100.0 * n_correct / max(1, n_graphs), 2),
                test_acc=self._local_test_accuracy(train_model),
                new_cls_acc=None,
                samples=int(n_graphs),
            )
        self._emit_progress("round_done", mode="fedavg", version_to=version, server_round=server_round)

        updated_weights = train_model.get_numpy_weights()
        return (
            updated_weights,
            int(total_samples),
            {
                "client_id": self.client_id,
                "domain": self.domain,
                "train_loss": round(float(total_loss), 4),
                "model_version": version,
            },
        )

    def _fit_fcil_retrain(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """Mode 2 Pure Federated FCIL: Server sends expanded weights + assigned label; each client
        retrains strictly on its own local data (victim includes its local labeled OOD graphs;
        healthy peers preserve base 4-class knowledge with unseen-class logit masking + LwF).
        """
        victim_ids = set(json.loads(config.get("victim_client_ids_json", "[]")))
        if not self.health_monitor.is_healthy() and self.client_id not in victim_ids:
            raise RuntimeError(
                f"Client {self.client_id} is {self.health_monitor.status.value} and not authorized for FCIL retrain."
            )
        if not self.graph_store.has_data():
            raise RuntimeError(
                f"Client {self.client_id} has no provisioned local graphs. Run `socctl distribute-data`."
            )

        # Do not train while the gateway is still under attack load: the CPU is needed for live
        # defense. Returned, not raised: under grpc-bidi a raised exception drops the Flower
        # connection. The Cloud leaves refused results out of the aggregate and stops the FCIL
        # run if a victim refused.
        pressure = self.gateway_pressure()
        if pressure is not None:
            logger.warning(
                "[%s] FCIL round %s refused: gateway still under attack load (%s)",
                self.client_id,
                config.get("server_round", 1),
                pressure,
            )
            return (
                list(parameters),
                0,
                {"client_id": self.client_id, "refused": True, "refuse_reason": pressure},
            )

        device = self.model_store.device
        class_names = json.loads(config["class_names_json"])
        num_classes = len(class_names)
        version = int(config.get("version", self.model_store.version + 1))
        target_cls_id = int(config["target_cls_id"])
        old_num_classes = int(config.get("old_num_classes", len(BASE_CLASS_NAMES)))
        local_epochs = max(1, int(config.get("local_epochs", 3)))
        backbone_lr = float(config.get("backbone_lr", 3e-4))
        head_lr = float(config.get("head_lr", 3e-3))
        server_round = int(config.get("server_round", 1))
        total_rounds = max(1, int(config.get("total_rounds", 5)))
        seed_val = int(config.get("seed", SEED)) + version * 31 + server_round * 13

        torch.manual_seed(seed_val)
        rng = np.random.default_rng(seed_val)

        # Work on an isolated local copy (never interrupts live DefenseWorker inference!)
        train_model = BotnetGAT(num_classes=num_classes).to(device)
        train_model.set_numpy_weights(parameters)

        # Cache Round-1 pre-expansion teacher & anchor so all FL rounds distill from clean v(t)
        anchor_key = (version, target_cls_id)
        if server_round == 1 or self._fcil_anchor_key != anchor_key or self._fcil_teacher is None:
            teacher = copy.deepcopy(train_model).to(device)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            self._fcil_teacher = teacher
            self._fcil_anchor_state = {k: v.detach().clone() for k, v in train_model.state_dict().items()}
            self._fcil_anchor_key = anchor_key

        teacher_model = self._fcil_teacher
        anchor_state = self._fcil_anchor_state or {}

        # Assemble strictly local class-balanced base dataset for this domain (prevents Normal 110-vs-70 skew)
        raw_base_local = [strip_to_core_data(g) for g in self.graph_store.train_graphs]
        by_cls: Dict[int, List] = {}
        for g in raw_base_local:
            by_cls.setdefault(int(g.y.item()), []).append(g)
        min_base = min((len(v) for v in by_cls.values()), default=0)
        base_local = []
        for cls_k in sorted(by_cls.keys()):
            pool = list(by_cls[cls_k])
            random.Random(seed_val + cls_k).shuffle(pool)
            base_local.extend(pool[:min_base] if min_base > 0 else pool)

        prior_local = self.graph_store.load_fcil_replay_graphs(
            exclude_class_id=target_cls_id,
            max_class_id=num_classes,
        )

        new_local_graphs = []
        has_new_class = False
        n_holdout_excluded = 0
        if self.client_id in victim_ids:
            # Leave out the subgraphs the Cloud holds out for its Validation Gate (matched by content
            # fingerprint) so the gate's new-class accuracy is measured on attack subgraphs this
            # client never trained on.
            pending_all = self.graph_store.load_pending_ood_graphs()
            pending_ood, n_holdout_excluded = exclude_holdout_graphs(
                pending_all, json.loads(config.get("holdout_graph_fps_json", "[]"))
            )
            if n_holdout_excluded:
                logger.info(
                    "[%s] Excluded %d/%d local OOD subgraphs held out by the Cloud Validation Gate",
                    self.client_id,
                    n_holdout_excluded,
                    len(pending_all),
                )
            normal_bg = [g for g in base_local if int(g.y.item()) == 0]
            if pending_ood and normal_bg:
                new_local_graphs = build_stitched_class_graphs(
                    raw_subgraphs=pending_ood,
                    normal_bg_pool=normal_bg,
                    label_id=target_cls_id,
                    rng=rng,
                    n_stitched=56,
                    n_direct=12,
                    noise_std=0.07,
                )
                has_new_class = True
                if server_round == 1:
                    self.graph_store.save_fcil_class_replay(target_cls_id, new_local_graphs[:40])
            else:
                logger.warning(
                    "[%s] Victim client has no local OOD subgraphs to train target_cls=%d "
                    "(%d pending, %d held out by the Cloud Validation Gate)",
                    self.client_id,
                    target_cls_id,
                    len(pending_all),
                    n_holdout_excluded,
                )

        train_dataset = list(base_local) + list(prior_local) + list(new_local_graphs)
        random.Random(seed_val).shuffle(train_dataset)
        seen_classes = sorted({int(g.y.item()) for g in train_dataset})
        unseen_classes = [c for c in range(num_classes) if c not in seen_classes]

        loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        # Round-aware cosine LR decay + FedProx/LwF anti-drift rules (AGENTS.md §4):
        # shared projection (classifier.0/1) lower than classifier.4; peers stay active enough
        # to preserve/refine all 4 base classes and calibrate negative boundaries for unseen rows.
        cos_decay = 0.25 + 0.75 * 0.5 * (
            1.0 + float(np.cos(np.pi * float(server_round - 1) / float(max(1, total_rounds))))
        )
        lr_scale = (1.0 if has_new_class else 0.70) * cos_decay
        shared_proj_params = [
            p
            for n, p in train_model.named_parameters()
            if n.startswith("classifier.") and not n.startswith("classifier.4.")
        ]
        out_head_params = [
            p for n, p in train_model.named_parameters() if n.startswith("classifier.4.")
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": list(train_model.backbone_parameters()), "lr": backbone_lr * 0.12 * lr_scale},
                {"params": shared_proj_params, "lr": head_lr * 0.20 * lr_scale},
                {"params": out_head_params, "lr": head_lr * lr_scale},
            ],
            weight_decay=1e-4,
        )
        criterion = nn.CrossEntropyLoss()
        kd_temp = 2.0

        # Peers compute CE strictly over their seen classes (so they never indiscriminately crush
        # unseen FCIL rows), PLUS on Rounds >= 2 a Margin-Based False-Positive Suppression loss
        # relu(logit_unseen - logit_true + margin) that ONLY activates on peer base graphs that
        # dangerously fire on an unseen FCIL class!
        freeze_unseen = bool(unseen_classes) and (server_round == 1)

        target_name = class_names[target_cls_id] if 0 <= target_cls_id < len(class_names) else str(target_cls_id)
        self._emit_progress(
            "round_start",
            mode="fcil",
            version_from=int(self.model_store.version),
            version_to=version,
            class_names=list(class_names),
            target_class=target_name,
            role="victim" if has_new_class else "peer",
            server_round=server_round,
            total_rounds=total_rounds,
            local_epochs=local_epochs,
            incident_id=str(config.get("incident_id", "")),
        )

        total_loss = 0.0
        total_samples = 0
        train_model.train()
        for ep_i in range(local_epochs):
            epoch_loss = 0.0
            n_graphs = 0
            n_correct = 0
            n_new = 0
            n_new_correct = 0
            for batch in loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out, emb = train_model(
                    batch.x, batch.edge_index, batch.edge_attr, batch.batch, return_embedding=True
                )

                if unseen_classes:
                    out_ce = out.clone()
                    out_ce[:, unseen_classes] = -1e4
                    ce_loss = criterion(out_ce, batch.y)
                else:
                    ce_loss = criterion(out, batch.y)

                # True-False-Positive-Only Peer Margin Loss (Rounds >= 2):
                # Activates ONLY when unseen_logit > true_logit (actual misclassification on peer).
                if unseen_classes and not freeze_unseen:
                    true_logits = out.gather(1, batch.y.view(-1, 1))
                    unseen_logits = out[:, unseen_classes]
                    fp_margin_loss = torch.relu(unseen_logits - true_logits).mean()
                else:
                    fp_margin_loss = torch.tensor(0.0, device=device)

                # New-class logit suppression on OLD-class local samples (all clients, every round):
                # keep logit_new <= logit_true - margin so the freshly learned row cannot steal base
                # traffic (e.g. Reconnaissance -> BruteForce). Pure local loss, no Cloud calibration.
                old_rows_mask = batch.y < old_num_classes
                if num_classes > old_num_classes and old_rows_mask.any():
                    true_old = out[old_rows_mask].gather(1, batch.y[old_rows_mask].view(-1, 1))
                    new_logits = out[old_rows_mask, old_num_classes:]
                    new_sup_loss = torch.relu(new_logits - true_old + 1.0).mean()
                else:
                    new_sup_loss = torch.tensor(0.0, device=device)

                # LwF Knowledge Distillation on pre-existing classes (< old_num_classes)
                with torch.no_grad():
                    teacher_logits, t_emb = teacher_model(
                        batch.x, batch.edge_index, batch.edge_attr, batch.batch, return_embedding=True
                    )
                old_mask = batch.y < old_num_classes
                if old_mask.any():
                    student_log_p = torch.log_softmax(out[old_mask, :old_num_classes] / kd_temp, dim=-1)
                    teacher_p = torch.softmax(teacher_logits[old_mask, :old_num_classes] / kd_temp, dim=-1)
                    kd_loss = nn.functional.kl_div(student_log_p, teacher_p, reduction="batchmean") * (
                        kd_temp ** 2
                    )
                    # Feature distillation (LUCIR-style less-forget constraint): keep the penultimate
                    # features (classifier.0/1 + ELU) of old-class samples aligned with the frozen
                    # teacher, so the base 4-class decision boundaries drift less during expansion.
                    with torch.no_grad():
                        t_feat = teacher_model.classifier[:3](t_emb[old_mask])
                    s_feat = train_model.classifier[:3](emb[old_mask])
                    fd_loss = (1.0 - nn.functional.cosine_similarity(s_feat, t_feat, dim=-1)).mean()
                else:
                    kd_loss = torch.tensor(0.0, device=device)
                    fd_loss = torch.tensor(0.0, device=device)

                # FedProx weight anchor protecting backbone, shared projection & old class head rows
                # + mild L2 norm control on the new class row (prevents logit magnitude bias in FCIL)
                reg_loss = torch.tensor(0.0, device=device)
                for pname, param in train_model.named_parameters():
                    if pname in ("classifier.4.weight", "classifier.4.bias") and pname in anchor_state:
                        reg_loss = reg_loss + 4.0 * (
                            (param[:old_num_classes] - anchor_state[pname][:old_num_classes]) ** 2
                        ).mean()
                        if target_cls_id < param.shape[0]:
                            reg_loss = reg_loss + 0.05 * (param[target_cls_id] ** 2).mean()
                    elif pname.startswith("classifier.") and pname in anchor_state and param.shape == anchor_state[pname].shape:
                        reg_loss = reg_loss + 2.0 * ((param - anchor_state[pname]) ** 2).mean()
                    elif pname in anchor_state and param.shape == anchor_state[pname].shape:
                        reg_loss = reg_loss + 1.2 * ((param - anchor_state[pname]) ** 2).mean()

                loss = (
                    ce_loss
                    + 0.35 * fp_margin_loss
                    + 0.5 * new_sup_loss
                    + 2.0 * kd_loss
                    + FCIL_FEATURE_DISTILL_WEIGHT * fd_loss
                    + 0.5 * reg_loss
                )
                loss.backward()

                if freeze_unseen:
                    if train_model.classifier[4].weight.grad is not None:
                        train_model.classifier[4].weight.grad[unseen_classes] = 0.0
                    if train_model.classifier[4].bias.grad is not None:
                        train_model.classifier[4].bias.grad[unseen_classes] = 0.0

                torch.nn.utils.clip_grad_norm_(train_model.parameters(), max_norm=3.0)
                optimizer.step()
                epoch_loss += float(ce_loss.item()) * batch.num_graphs
                n_graphs += batch.num_graphs
                pred = out.detach().argmax(dim=-1)
                n_correct += int((pred == batch.y).sum().item())
                new_mask = batch.y == target_cls_id
                n_new += int(new_mask.sum().item())
                n_new_correct += int((pred[new_mask] == target_cls_id).sum().item())

            total_loss = epoch_loss / max(1, n_graphs)
            total_samples = n_graphs
            self._emit_progress(
                "epoch",
                mode="fcil",
                version_to=version,
                server_round=server_round,
                epoch=ep_i + 1,
                local_epochs=local_epochs,
                loss=round(float(total_loss), 4),
                train_acc=round(100.0 * n_correct / max(1, n_graphs), 2),
                test_acc=self._local_test_accuracy(train_model),
                new_cls_acc=(round(100.0 * n_new_correct / n_new, 2) if n_new > 0 else None),
                samples=int(n_graphs),
            )
        self._emit_progress(
            "round_done", mode="fcil", version_to=version, server_round=server_round, total_rounds=total_rounds
        )

        updated_weights = train_model.get_numpy_weights()
        return (
            updated_weights,
            int(total_samples),
            {
                "client_id": self.client_id,
                "domain": self.domain,
                "train_loss": round(float(total_loss), 4),
                "model_version": version,
                "has_new_class": bool(has_new_class),
                "seen_classes_json": json.dumps(seen_classes),
                "new_class_samples": int(len(new_local_graphs)),
                "holdout_excluded": int(n_holdout_excluded),
            },
        )

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[float, int, Dict[str, Any]]:
        """Mode 1 & Mode 2 Federated Evaluation: hot-reload model (<1ms) & evaluate strictly locally."""
        apply_update = bool(config.get("apply_update", False))
        version = int(config.get("version", self.model_store.version))
        class_names_raw = config.get("class_names_json")
        class_names = (
            json.loads(class_names_raw) if class_names_raw else list(self.model_store.class_names)
        )
        prototypes_raw = config.get("prototypes_json")
        prototypes = json.loads(prototypes_raw) if prototypes_raw else None
        mit_fam_raw = config.get("mitigation_families_json")
        mit_fams = json.loads(mit_fam_raw) if mit_fam_raw else None
        sha256 = str(config.get("sha256", "")) or None

        if apply_update:
            snap, swap_ms = self.model_store.hot_reload_weights(
                weights=parameters,
                version=version,
                class_names=class_names,
                prototypes=prototypes,
                mitigation_families=mit_fams,
                expected_sha256=sha256,
            )
            eval_model = snap.model
            if self.on_model_updated:
                try:
                    self.on_model_updated(version, class_names, swap_ms)
                except Exception:
                    pass
        else:
            eval_model = BotnetGAT(num_classes=len(class_names)).to(self.model_store.device)
            eval_model.set_numpy_weights(parameters)
            eval_model.eval()

        if not self.graph_store.has_data():
            return 0.0, 0, {"client_id": self.client_id, "accuracy": 0.0, "macro_f1": 0.0}

        loader = self.graph_store.get_test_loader(batch_size=32)
        criterion = nn.CrossEntropyLoss()
        preds: List[int] = []
        targets: List[int] = []
        total_loss = 0.0

        eval_model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.model_store.device)
                out = eval_model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                loss = criterion(out, batch.y)
                total_loss += float(loss.item()) * batch.num_graphs
                preds.extend(out.argmax(dim=-1).cpu().numpy().tolist())
                targets.extend(batch.y.cpu().numpy().tolist())

        n_eval = max(1, len(targets))
        avg_loss = total_loss / n_eval
        acc = float(accuracy_score(targets, preds) * 100.0)
        f1 = float(f1_score(targets, preds, average="macro", zero_division=0) * 100.0)

        return (
            round(float(avg_loss), 4),
            int(len(targets)),
            {
                "client_id": self.client_id,
                "domain": self.domain,
                "accuracy": round(acc, 2),
                "macro_f1": round(f1, 2),
                "model_version": version,
                "num_classes": len(class_names),
            },
        )


class FlowerClientWorker:
    """Background reconnect loop hosting EdgeFlowerClient against Server gRPC (:8080)."""

    def __init__(
        self,
        server_grpc_address: str,
        flower_client: EdgeFlowerClient,
    ) -> None:
        self.server_grpc_address = server_grpc_address
        self.flower_client = flower_client
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.connected: bool = False

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"flower-{self.flower_client.client_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.connected = False

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.connected = True
                fl.client.start_client(
                    server_address=self.server_grpc_address,
                    client=self.flower_client.to_client(),
                    max_retries=1,
                    max_wait_time=3.0,
                )
            except Exception as exc:
                self.connected = False
                logger.debug(
                    "[%s] Flower gRPC waiting for %s: %s",
                    self.flower_client.client_id,
                    self.server_grpc_address,
                    exc,
                )
            finally:
                self.connected = False
            self._stop_event.wait(2.5)
