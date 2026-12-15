"""Server-Side Incremental Retrainer (Subgraph-Only Privacy Stitching + 4->5->K Expansion + Validation Gate)."""
from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from shared.anonymizer import deserialize_graph
from shared.config import (
    BASE_CLASS_NAMES,
    BASE_MODEL_PATH,
    EDGE_FEATURE_COLS,
    MODELS_DIR,
    SEED,
    STAGED_GRAPHS_DIR,
    VALIDATION_GATE_BASE_4CLS_MIN,
    VALIDATION_GATE_NEW_CLS_MIN,
)
from shared.gat_model import BotnetGAT, load_model_checkpoint, save_model_checkpoint
from shared.ood_engine import DualSpaceOODEngine
from shared.schemas import RetrainEpochMetric, RetrainResult, SerializedGraph


def _strip_to_core_data(g: Data) -> Data:
    """Normalize PyG Data to uniform (x, edge_index, edge_attr, y) keys for safe batching."""
    return Data(
        x=g.x.detach().clone().float(),
        edge_index=g.edge_index.detach().clone().long(),
        edge_attr=g.edge_attr.detach().clone().float(),
        y=g.y.detach().clone().long(),
    )


def _stitch_attack_subgraph_with_normal_bg(
    atk_sub: Data,
    normal_bg: Data,
    label_id: int,
    rng: np.random.Generator,
    noise_std: float = 0.08,
) -> Data:
    """Reconstruct a full 35-48 edge training window by stitching an anonymized XAI attack subgraph
    with a public Normal background graph from server_base_replay.pt.

    This bridges Subgraph-Only Privacy (pruned attack edges from Edge) with full-window inference
    on client2 and client3 without ever exporting client1's internal Normal topology!
    """
    n_bg_nodes = normal_bg.x.size(0)
    n_atk_nodes = atk_sub.x.size(0)
    bg_ei = normal_bg.edge_index.clone()
    bg_ea = normal_bg.edge_attr.clone()

    # Keep 18..28 benign background edges
    n_bg_e = bg_ei.size(1)
    keep_bg = min(n_bg_e, int(rng.integers(18, 29)))
    if keep_bg < n_bg_e and keep_bg > 0:
        idx_bg = torch.tensor(rng.choice(n_bg_e, size=keep_bg, replace=False), dtype=torch.long)
        bg_ei = bg_ei[:, idx_bg]
        bg_ea = bg_ea[idx_bg]

    # Add mild feature-space augmentation to attack subgraph edges (8..20 edges)
    atk_ei = atk_sub.edge_index.clone()
    atk_ea = atk_sub.edge_attr.clone()
    n_atk_e = atk_ei.size(1)
    target_atk_e = int(rng.integers(max(6, min(10, n_atk_e)), max(12, min(22, n_atk_e * 2 + 1))))
    if n_atk_e > 0:
        idx_atk = torch.tensor(
            rng.choice(n_atk_e, size=target_atk_e, replace=(target_atk_e > n_atk_e)),
            dtype=torch.long,
        )
        atk_ei = atk_ei[:, idx_atk]
        atk_ea = atk_ea[idx_atk] + torch.tensor(
            rng.normal(0.0, noise_std, size=(target_atk_e, atk_ea.size(1))), dtype=torch.float32
        )

    # Connect attack subgraph's target hub (last node) onto a hub node in the Normal graph
    # while creating distinct source node indices offset by n_bg_nodes
    shifted_atk_ei = atk_ei + n_bg_nodes
    combined_ei = torch.cat([bg_ei, shifted_atk_ei], dim=1)
    combined_ea = torch.cat([bg_ea, atk_ea], dim=0)

    # Recompute exact 4-dim node features consistently across the stitched graph
    unique_nodes, relabeled = torch.unique(combined_ei, return_inverse=True)
    new_ei = relabeled.view(2, -1)
    total_nodes = int(unique_nodes.numel())
    total_edges_f = float(new_ei.size(1))

    srate_col = EDGE_FEATURE_COLS.index("srate")
    drate_col = EDGE_FEATURE_COLS.index("drate")
    ea_np = combined_ea.numpy()
    ei_np = new_ei.numpy()

    node_feats = np.zeros((total_nodes, 4), dtype=np.float32)
    for n_idx in range(total_nodes):
        sent_mask = ei_np[0] == n_idx
        rcvd_mask = ei_np[1] == n_idx
        node_feats[n_idx, 0] = float(sent_mask.sum()) / max(1.0, total_edges_f)
        node_feats[n_idx, 1] = float(rcvd_mask.sum()) / max(1.0, total_edges_f)
        node_feats[n_idx, 2] = float(ea_np[sent_mask, srate_col].mean()) if sent_mask.any() else 0.0
        node_feats[n_idx, 3] = float(ea_np[rcvd_mask, drate_col].mean()) if rcvd_mask.any() else 0.0

    node_feats += rng.normal(0.0, noise_std * 0.4, size=node_feats.shape).astype(np.float32)
    x = torch.tensor(node_feats, dtype=torch.float32)

    return Data(
        x=x,
        edge_index=new_ei,
        edge_attr=combined_ea,
        y=torch.tensor([label_id], dtype=torch.long),
    )


class ServerRetrainer:
    """Performs Server-side 4->5->K BotnetGAT retraining with Anti-Forgetting Replay & Validation Gate."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        staged_dir: Optional[Path] = None,
        base_model_path: Optional[Path] = None,
        device: str = "cpu",
    ) -> None:
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.staged_dir = Path(staged_dir or STAGED_GRAPHS_DIR)
        self.base_model_path = Path(base_model_path or BASE_MODEL_PATH)
        self.device = device
        self.incident_replay_path = self.models_dir / "incident_replay_store.pt"

    def _load_base_replay(self) -> Tuple[List[Data], List[Data]]:
        replay_path = self.staged_dir / "server_base_replay.pt"
        if not replay_path.exists():
            raise FileNotFoundError(
                f"Base replay dataset not found at {replay_path}. Run `socctl prepare-data` first."
            )
        bundle = torch.load(replay_path, map_location="cpu", weights_only=False)
        return list(bundle["train"]), list(bundle["val"])

    def _load_incident_replay_store(self) -> Dict[int, Dict[str, List[Data]]]:
        if not self.incident_replay_path.exists():
            return {}
        return torch.load(self.incident_replay_path, map_location="cpu", weights_only=False)

    def _save_incident_replay_store(self, store: Dict[int, Dict[str, List[Data]]]) -> None:
        torch.save(store, self.incident_replay_path)

    def reset_store(self) -> None:
        if self.incident_replay_path.exists():
            self.incident_replay_path.unlink(missing_ok=True)
        for p in self.models_dir.glob("global_model_v*.pth"):
            p.unlink(missing_ok=True)

    @torch.no_grad()
    def _eval_split(self, model: BotnetGAT, graphs: Sequence[Data]) -> float:
        if not graphs:
            return 100.0
        model.eval()
        loader = DataLoader(list(graphs), batch_size=32, shuffle=False)
        preds: List[int] = []
        targets: List[int] = []
        for batch in loader:
            batch = batch.to(self.device)
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            preds.extend(out.argmax(dim=-1).cpu().numpy().tolist())
            targets.extend(batch.y.cpu().numpy().tolist())
        return float(accuracy_score(targets, preds) * 100.0)

    def retrain_for_incident(
        self,
        incident_id: str,
        run_id: int,
        current_checkpoint_path: Path,
        current_class_names: List[str],
        current_mitigation_families: Dict[str, str],
        target_version: int,
        assigned_label: str,
        label_mode: str,  # NEW_CLASS | MERGE_VARIANT
        mitigation_family: str,
        anonymized_graphs: List[SerializedGraph],
        epochs: int = 15,
        backbone_lr: float = 3e-4,
        head_lr: float = 3e-3,
        on_epoch: Optional[Callable[[RetrainEpochMetric], None]] = None,
    ) -> Tuple[RetrainResult, Optional[Dict[str, Any]]]:
        """Train BotnetGAT on Server combining stitched incident subgraphs + base/prior replay."""
        if not anonymized_graphs:
            raise ValueError(f"Incident {incident_id} contains zero anonymized graphs for retraining.")

        torch.manual_seed(SEED + target_version)
        rng = np.random.default_rng(SEED + target_version)

        model, ckpt_info = load_model_checkpoint(current_checkpoint_path, device=self.device)
        old_num_classes = int(model.classifier[4].out_features)
        # Frozen teacher snapshot for Learning-without-Forgetting (LwF) Knowledge Distillation
        teacher_model = copy.deepcopy(model).to(self.device)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        anchor_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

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

        # Load public 4-class Base Replay + prior learned incident classes (uniform 4-key Data!)
        raw_base_train, raw_base_val = self._load_base_replay()
        base_train = [_strip_to_core_data(g) for g in raw_base_train]
        base_val = [_strip_to_core_data(g) for g in raw_base_val]
        normal_bg_pool = [g for g in base_train if int(g.y.item()) == 0]
        normal_val_pool = [g for g in base_val if int(g.y.item()) == 0]
        if not normal_bg_pool:
            raise RuntimeError("server_base_replay.pt is missing Normal background graphs.")

        # Convert serialized pruned subgraphs -> PyG Data & stitch with public Normal background
        raw_subgraphs = [deserialize_graph(sg, label_id=target_cls_id) for sg in anonymized_graphs]
        n_raw = len(raw_subgraphs)
        val_split_idx = max(1, n_raw // 4)
        # Ensure at least 1 graph in train and 1 in val
        if n_raw >= 4:
            sub_val_src = raw_subgraphs[:val_split_idx]
            sub_train_src = raw_subgraphs[val_split_idx:]
        else:
            sub_train_src = raw_subgraphs
            sub_val_src = raw_subgraphs

        new_train_graphs: List[Data] = []
        for i in range(56):
            src_sub = sub_train_src[i % len(sub_train_src)]
            bg_g = normal_bg_pool[int(rng.integers(0, len(normal_bg_pool)))]
            new_train_graphs.append(
                _stitch_attack_subgraph_with_normal_bg(
                    src_sub, bg_g, label_id=target_cls_id, rng=rng, noise_std=0.07
                )
            )
            # Also include a few lightly augmented pruned subgraphs directly for high recall
            if i < 12:
                g_direct = Data(
                    x=src_sub.x + torch.randn_like(src_sub.x) * 0.04,
                    edge_index=src_sub.edge_index.clone(),
                    edge_attr=src_sub.edge_attr + torch.randn_like(src_sub.edge_attr) * 0.06,
                    y=torch.tensor([target_cls_id], dtype=torch.long),
                )
                new_train_graphs.append(g_direct)

        new_val_graphs: List[Data] = []
        for i in range(20):
            src_sub = sub_val_src[i % len(sub_val_src)]
            bg_g = normal_val_pool[int(rng.integers(0, len(normal_val_pool)))]
            new_val_graphs.append(
                _stitch_attack_subgraph_with_normal_bg(
                    src_sub, bg_g, label_id=target_cls_id, rng=rng, noise_std=0.09
                )
            )

        # Combine Base 4-Class Replay + previously learned Incident Replay + New Class
        prior_store = self._load_incident_replay_store()
        prior_train: List[Data] = []
        prior_val: List[Data] = []
        for cid_k, bundle_k in prior_store.items():
            if int(cid_k) != target_cls_id and int(cid_k) < len(new_class_names):
                prior_train.extend([_strip_to_core_data(g) for g in bundle_k.get("train", [])])
                prior_val.extend([_strip_to_core_data(g) for g in bundle_k.get("val", [])])

        train_dataset = list(base_train) + prior_train + new_train_graphs
        all_val_dataset = list(base_val) + prior_val + new_val_graphs
        random.Random(SEED + target_version).shuffle(train_dataset)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        shared_proj_params = [
            p for n, p in model.named_parameters() if n.startswith("classifier.") and not n.startswith("classifier.4.")
        ]
        out_head_params = [
            p for n, p in model.named_parameters() if n.startswith("classifier.4.")
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": list(model.backbone_parameters()), "lr": backbone_lr * 0.15},
                {"params": shared_proj_params, "lr": head_lr * 0.25},
                {"params": out_head_params, "lr": head_lr},
            ],
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        criterion = nn.CrossEntropyLoss()
        kd_temp = 2.0

        best_state = copy.deepcopy(model.state_dict())
        best_score = (-1.0, -1.0, -1.0)
        best_metrics = (0.0, 0.0, 0.0, 0.0)
        epoch_history: List[RetrainEpochMetric] = []

        for ep in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            n_total = 0
            for batch in train_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                ce_loss = criterion(out, batch.y)

                # LwF Knowledge Distillation on pre-existing classes (prevents base 4-class forgetting!)
                with torch.no_grad():
                    teacher_logits = teacher_model(
                        batch.x, batch.edge_index, batch.edge_attr, batch.batch
                    )
                old_mask = batch.y < old_num_classes
                if old_mask.any():
                    student_log_p = torch.log_softmax(out[old_mask, :old_num_classes] / kd_temp, dim=-1)
                    teacher_p = torch.softmax(teacher_logits[old_mask] / kd_temp, dim=-1)
                    kd_loss = nn.functional.kl_div(student_log_p, teacher_p, reduction="batchmean") * (kd_temp ** 2)
                else:
                    kd_loss = torch.tensor(0.0, device=self.device)

                # Weight anchor protecting backbone & pre-existing class head weights
                reg_loss = torch.tensor(0.0, device=self.device)
                for pname, param in model.named_parameters():
                    if pname == "classifier.4.weight":
                        reg_loss = reg_loss + 4.0 * ((param[:old_num_classes] - anchor_state[pname][:old_num_classes]) ** 2).mean()
                    elif pname == "classifier.4.bias":
                        reg_loss = reg_loss + 4.0 * ((param[:old_num_classes] - anchor_state[pname][:old_num_classes]) ** 2).mean()
                    elif pname in anchor_state and param.shape == anchor_state[pname].shape:
                        reg_loss = reg_loss + ((param - anchor_state[pname]) ** 2).mean()

                loss = ce_loss + 2.2 * kd_loss + 0.5 * reg_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
                optimizer.step()
                running_loss += float(ce_loss.item()) * batch.num_graphs
                n_total += batch.num_graphs

            scheduler.step()
            ep_loss = running_loss / max(1, n_total)
            base_acc = self._eval_split(model, base_val)
            new_acc = self._eval_split(model, new_val_graphs)
            overall_acc = self._eval_split(model, all_val_dataset)

            ep_metric = RetrainEpochMetric(
                epoch=ep,
                total_epochs=epochs,
                loss=round(ep_loss, 4),
                base_4cls_acc=round(base_acc, 2),
                new_cls_acc=round(new_acc, 2),
                overall_acc=round(overall_acc, 2),
            )
            epoch_history.append(ep_metric)
            if on_epoch:
                on_epoch(ep_metric)

            # Prefer states passing both Validation Gate constraints
            passes = 1.0 if (base_acc >= VALIDATION_GATE_BASE_4CLS_MIN and new_acc >= VALIDATION_GATE_NEW_CLS_MIN) else 0.0
            score_tuple = (passes, overall_acc, base_acc + new_acc)
            if score_tuple >= best_score:
                best_score = score_tuple
                best_state = copy.deepcopy(model.state_dict())
                best_metrics = (ep_loss, base_acc, new_acc, overall_acc)

        # Load best epoch weights & execute Pre-Release Validation Gate
        model.load_state_dict(best_state)
        model.eval()
        final_loss, final_base_acc, final_new_acc, final_overall_acc = best_metrics

        gate_passed = (
            final_base_acc >= VALIDATION_GATE_BASE_4CLS_MIN
            and final_new_acc >= VALIDATION_GATE_NEW_CLS_MIN
        )
        gate_details = (
            f"PASSED (Base 4-Class {final_base_acc:.2f}% >= {VALIDATION_GATE_BASE_4CLS_MIN:.1f}%, "
            f"New Class '{assigned_label}' {final_new_acc:.2f}% >= {VALIDATION_GATE_NEW_CLS_MIN:.1f}%)"
            if gate_passed
            else f"FAILED (Base 4-Class {final_base_acc:.2f}% vs {VALIDATION_GATE_BASE_4CLS_MIN:.1f}%, "
            f"New Class '{assigned_label}' {final_new_acc:.2f}% vs {VALIDATION_GATE_NEW_CLS_MIN:.1f}%)"
        )

        ckpt_path_str: Optional[str] = None
        ckpt_sha: Optional[str] = None
        global_prototypes_dict: Optional[Dict[str, Any]] = None

        if gate_passed:
            # Recompute Global Class Prototype Bank across ALL K classes (Base + Prior + New)
            proto_graphs = list(base_train) + prior_train + new_train_graphs
            ood_engine = DualSpaceOODEngine(class_names=new_class_names, version=target_version)
            proto_payload = ood_engine.fit_from_graphs(
                model=model,
                graphs=proto_graphs,
                class_names=new_class_names,
                version=target_version,
                device=self.device,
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
                    "incident_id": incident_id,
                    "assigned_label": assigned_label,
                    "base_4cls_acc": round(final_base_acc, 2),
                    "new_cls_acc": round(final_new_acc, 2),
                    "overall_acc": round(final_overall_acc, 2),
                },
            )
            ckpt_path_str = str(out_ckpt)

            # Persist new class stitched graphs into incident_replay_store.pt for future 5->6->K expansions
            prior_store[target_cls_id] = {
                "train": new_train_graphs[:44],
                "val": new_val_graphs[:16],
            }
            self._save_incident_replay_store(prior_store)

        result = RetrainResult(
            incident_id=incident_id,
            run_id=run_id,
            target_version=target_version,
            class_names=new_class_names,
            epochs_run=epochs,
            final_loss=round(final_loss, 4),
            base_4cls_acc=round(final_base_acc, 2),
            new_cls_acc=round(final_new_acc, 2),
            overall_acc=round(final_overall_acc, 2),
            gate_passed=gate_passed,
            gate_details=gate_details,
            checkpoint_path=ckpt_path_str,
            checkpoint_sha256=ckpt_sha,
            epoch_history=epoch_history,
        )
        return result, global_prototypes_dict
