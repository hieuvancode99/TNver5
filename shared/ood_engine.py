"""Dual-Space Adaptive Prototype OOD Detection Engine (128-dim GAT + 10-dim Behavioral + Energy/Entropy)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from shared.config import BASE_CLASS_NAMES, EDGE_DIM, EMBEDDING_DIM
from shared.gat_model import BotnetGAT
from shared.schemas import OODContext, PrototypeBankPayload, PrototypeEntry


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return vec
    return vec / norm


def _graph_behavior_vector(edge_attr: torch.Tensor) -> np.ndarray:
    """Compute robust 10-dim behavioral signature of a graph from standardized edge features.

    Uses a blend of mean and extreme-deviation direction (preserving sign of the dominant outlier
    edges) so mixed windows (background + attack edges) remain cleanly distinguishable in 10-dim
    space without changing the 10-feature dimensionality.
    """
    if edge_attr is None or edge_attr.numel() == 0:
        return np.zeros(EDGE_DIM, dtype=np.float32)
    arr = edge_attr.detach().cpu().numpy().astype(np.float32)
    mean_v = arr.mean(axis=0)
    # Signed 90th-percentile-magnitude blend captures localized attack bursts in mixed windows
    abs_arr = np.abs(arr)
    top_k = max(1, int(np.ceil(len(arr) * 0.25)))
    # Top-k rows by L2 norm
    row_norms = np.linalg.norm(abs_arr, axis=1)
    top_idx = np.argsort(row_norms)[-top_k:]
    burst_v = arr[top_idx].mean(axis=0)
    return (0.4 * mean_v + 0.6 * burst_v).astype(np.float32)


class DualSpaceOODEngine:
    """Combines 128-dim GAT Cosine distance, 10-dim Behavioral L2 distance, Energy, and Entropy."""

    def __init__(
        self,
        class_names: Optional[List[str]] = None,
        version: int = 1,
        energy_threshold: float = -1.5,
        entropy_threshold: float = 0.85,
    ) -> None:
        self.version: int = version
        self.class_names: List[str] = list(class_names or BASE_CLASS_NAMES)
        self.prototypes: Dict[int, PrototypeEntry] = {}
        self.energy_threshold: float = energy_threshold
        self.entropy_threshold: float = entropy_threshold

    def is_calibrated(self) -> bool:
        return len(self.prototypes) > 0

    def to_payload(self) -> PrototypeBankPayload:
        entries = [self.prototypes[cid] for cid in sorted(self.prototypes.keys())]
        return PrototypeBankPayload(
            version=self.version,
            class_names=list(self.class_names),
            prototypes=entries,
            energy_threshold=self.energy_threshold,
            entropy_threshold=self.entropy_threshold,
        )

    def to_dict(self) -> Dict[str, Any]:
        return self.to_payload().model_dump()

    @classmethod
    def from_payload(cls, payload: PrototypeBankPayload | Dict[str, Any]) -> "DualSpaceOODEngine":
        if isinstance(payload, dict):
            payload = PrototypeBankPayload.model_validate(payload)
        engine = cls(
            class_names=payload.class_names,
            version=payload.version,
            energy_threshold=payload.energy_threshold,
            entropy_threshold=payload.entropy_threshold,
        )
        for entry in payload.prototypes:
            engine.prototypes[entry.class_id] = entry
        return engine

    @torch.no_grad()
    def fit_from_graphs(
        self,
        model: BotnetGAT,
        graphs: Sequence[Data],
        class_names: Sequence[str],
        version: int = 1,
        device: str | torch.device = "cpu",
        quantile: float = 0.97,
        cos_margin: float = 1.28,
        beh_margin: float = 1.32,
    ) -> PrototypeBankPayload:
        """Compute per-class Dual-Space prototypes directly from local/replay graphs."""
        model.eval()
        self.version = version
        self.class_names = list(class_names)
        self.prototypes = {}

        per_cls_embs: Dict[int, List[np.ndarray]] = {i: [] for i in range(len(self.class_names))}
        per_cls_behs: Dict[int, List[np.ndarray]] = {i: [] for i in range(len(self.class_names))}
        per_cls_energies: Dict[int, List[float]] = {i: [] for i in range(len(self.class_names))}
        all_energies: List[float] = []

        for g in graphs:
            if not hasattr(g, "y") or g.y is None:
                continue
            cid = int(g.y.item())
            if cid < 0 or cid >= len(self.class_names):
                continue

            x = g.x.to(device)
            ei = g.edge_index.to(device)
            ea = g.edge_attr.to(device) if g.edge_attr is not None else None
            batch = torch.zeros(x.size(0), dtype=torch.long, device=device)

            logits, emb = model(x, ei, edge_attr=ea, batch=batch, return_embedding=True)
            emb_np = _l2_normalize(emb[0].detach().cpu().numpy().astype(np.float32))
            beh_np = _graph_behavior_vector(g.edge_attr)
            energy = float(-torch.logsumexp(logits[0], dim=-1).item())

            per_cls_embs[cid].append(emb_np)
            per_cls_behs[cid].append(beh_np)
            per_cls_energies[cid].append(energy)
            all_energies.append(energy)

        for cid, cname in enumerate(self.class_names):
            embs = per_cls_embs.get(cid, [])
            behs = per_cls_behs.get(cid, [])
            if not embs:
                continue
            emb_mat = np.stack(embs, axis=0)
            beh_mat = np.stack(behs, axis=0)

            emb_center = _l2_normalize(emb_mat.mean(axis=0))
            beh_center = beh_mat.mean(axis=0)

            cos_dists = 1.0 - np.clip(emb_mat @ emb_center, -1.0, 1.0)
            beh_dists = np.linalg.norm(beh_mat - beh_center[None, :], axis=1)

            # Adaptive radius: quantile * margin with sensible floors for small incident clusters
            is_expanded_cls = cid >= len(BASE_CLASS_NAMES)
            min_cos_r = 0.30 if is_expanded_cls else 0.18
            min_beh_r = 2.80 if is_expanded_cls else 1.60
            # Keep base class behavioral radius bounded so high-state unknown attacks stay OOD
            max_beh_r = 4.50 if not is_expanded_cls else 6.50

            cos_q = float(np.quantile(cos_dists, quantile)) if len(cos_dists) > 1 else 0.15
            beh_q = float(np.quantile(beh_dists, quantile)) if len(beh_dists) > 1 else 1.5

            cos_radius = float(np.clip(cos_q * cos_margin, min_cos_r, 0.72))
            beh_radius = float(np.clip(beh_q * beh_margin, min_beh_r, max_beh_r))

            e_arr = np.array(per_cls_energies[cid], dtype=np.float32)
            self.prototypes[cid] = PrototypeEntry(
                class_id=cid,
                class_name=cname,
                embedding_centroid=emb_center.tolist(),
                cosine_radius=round(cos_radius, 5),
                behavior_centroid=beh_center.tolist(),
                behavior_radius=round(beh_radius, 5),
                sample_count=len(embs),
                energy_mean=float(e_arr.mean()),
                energy_std=float(e_arr.std() + 1e-6),
            )

        if all_energies:
            self.energy_threshold = float(np.quantile(all_energies, 0.98) + 1.5)

        return self.to_payload()

    @classmethod
    def merge_payloads(cls, payloads: Sequence[PrototypeBankPayload]) -> "DualSpaceOODEngine":
        """Weighted average of per-client prototypes at Server (0 bytes of raw graph data)."""
        valid = [p for p in payloads if p.prototypes]
        if not valid:
            return cls()

        latest = max(valid, key=lambda p: (p.version, len(p.class_names)))
        class_names = list(latest.class_names)
        engine = cls(class_names=class_names, version=latest.version)

        grouped: Dict[int, List[PrototypeEntry]] = {}
        for p in valid:
            for entry in p.prototypes:
                grouped.setdefault(entry.class_id, []).append(entry)

        for cid, entries in sorted(grouped.items()):
            total_n = sum(max(1, e.sample_count) for e in entries)
            weights = np.array([max(1, e.sample_count) / total_n for e in entries], dtype=np.float32)

            emb_stack = np.stack([np.array(e.embedding_centroid, dtype=np.float32) for e in entries])
            beh_stack = np.stack([np.array(e.behavior_centroid, dtype=np.float32) for e in entries])

            merged_emb = _l2_normalize((emb_stack * weights[:, None]).sum(axis=0))
            merged_beh = (beh_stack * weights[:, None]).sum(axis=0)

            # Account for cross-domain dispersion slightly when merging radii
            emb_spread = float(
                np.max([1.0 - float(np.dot(e, merged_emb)) for e in emb_stack])
            )
            beh_spread = float(
                np.max([float(np.linalg.norm(b - merged_beh)) for b in beh_stack])
            )

            cos_r = float(np.max([e.cosine_radius for e in entries]) + 0.35 * emb_spread)
            beh_r = float(np.max([e.behavior_radius for e in entries]) + 0.25 * beh_spread)

            is_base = cid < len(BASE_CLASS_NAMES)
            beh_r = min(beh_r, 4.6 if is_base else 6.8)
            cos_r = min(cos_r, 0.72)

            cname = class_names[cid] if cid < len(class_names) else entries[0].class_name
            engine.prototypes[cid] = PrototypeEntry(
                class_id=cid,
                class_name=cname,
                embedding_centroid=merged_emb.tolist(),
                cosine_radius=round(cos_r, 5),
                behavior_centroid=merged_beh.tolist(),
                behavior_radius=round(beh_r, 5),
                sample_count=int(total_n),
                energy_mean=float(np.average([e.energy_mean for e in entries], weights=weights)),
                energy_std=float(np.max([e.energy_std for e in entries])),
            )

        engine.energy_threshold = float(np.mean([p.energy_threshold for p in valid]))
        engine.entropy_threshold = float(np.mean([p.entropy_threshold for p in valid]))
        return engine

    @torch.no_grad()
    def score_graph(
        self,
        model: BotnetGAT,
        graph: Data,
        device: str | torch.device = "cpu",
    ) -> Tuple[int, str, float, OODContext]:
        """Classify a graph and evaluate Dual-Space OOD criteria."""
        model.eval()
        x = graph.x.to(device)
        ei = graph.edge_index.to(device)
        ea = graph.edge_attr.to(device) if graph.edge_attr is not None else None
        batch = torch.zeros(x.size(0), dtype=torch.long, device=device)

        logits, emb = model(x, ei, edge_attr=ea, batch=batch, return_embedding=True)
        probs = F.softmax(logits[0], dim=-1)
        pred_id = int(probs.argmax(dim=-1).item())
        confidence = float(probs[pred_id].item())
        pred_name = (
            self.class_names[pred_id]
            if pred_id < len(self.class_names)
            else f"Class_{pred_id}"
        )

        # Energy & normalized Shannon entropy
        energy = float(-torch.logsumexp(logits[0], dim=-1).item())
        num_c = max(2, logits.size(-1))
        entropy = float(
            -(probs * torch.log(probs.clamp(min=1e-9))).sum().item() / np.log(num_c)
        )

        emb_np = _l2_normalize(emb[0].detach().cpu().numpy().astype(np.float32))
        beh_np = _graph_behavior_vector(graph.edge_attr)

        if not self.prototypes:
            ctx = OODContext(
                is_ood=False,
                energy=round(energy, 4),
                entropy=round(entropy, 4),
                nearest_class_id=pred_id,
                nearest_class_name=pred_name,
                confidence=round(confidence, 4),
                ood_reason="uncalibrated_prototypes",
            )
            return pred_id, pred_name, confidence, ctx

        # Compute distances against predicted class and nearest prototype
        best_beh_cid = pred_id
        best_beh_dist = float("inf")
        best_cos_dist = float("inf")
        best_cos_cid = pred_id

        per_cls_metrics: Dict[int, Tuple[float, float, PrototypeEntry]] = {}
        for cid, proto in self.prototypes.items():
            mu_emb = _l2_normalize(np.array(proto.embedding_centroid, dtype=np.float32))
            mu_beh = np.array(proto.behavior_centroid, dtype=np.float32)
            d_cos = float(1.0 - np.clip(float(np.dot(emb_np, mu_emb)), -1.0, 1.0))
            d_beh = float(np.linalg.norm(beh_np - mu_beh))
            per_cls_metrics[cid] = (d_cos, d_beh, proto)
            if d_beh < best_beh_dist:
                best_beh_dist = d_beh
                best_beh_cid = cid
            if d_cos < best_cos_dist:
                best_cos_dist = d_cos
                best_cos_cid = cid

        # Check predicted class prototype first; also inspect nearest behavioral prototype
        if pred_id in per_cls_metrics:
            d_cos_pred, d_beh_pred, proto_pred = per_cls_metrics[pred_id]
        else:
            d_cos_pred, d_beh_pred, proto_pred = per_cls_metrics[best_beh_cid]

        _, _, proto_beh = per_cls_metrics[best_beh_cid]

        cos_exceeded = d_cos_pred > proto_pred.cosine_radius
        beh_exceeded = best_beh_dist > proto_beh.behavior_radius
        beh_severe = best_beh_dist > (proto_beh.behavior_radius * 1.18)
        high_uncertainty = (entropy > self.entropy_threshold) or (energy > self.energy_threshold)

        reasons: List[str] = []
        if beh_severe:
            reasons.append(
                f"behavioral_L2={best_beh_dist:.2f}>1.18*r({proto_beh.behavior_radius:.2f})"
            )
        if cos_exceeded and beh_exceeded:
            reasons.append(
                f"dual_space(cos={d_cos_pred:.3f}>{proto_pred.cosine_radius:.3f}, "
                f"beh={best_beh_dist:.2f}>{proto_beh.behavior_radius:.2f})"
            )
        if cos_exceeded and high_uncertainty:
            reasons.append(
                f"embedding+uncertainty(cos={d_cos_pred:.3f}, H={entropy:.2f}, E={energy:.2f})"
            )
        if beh_exceeded and high_uncertainty:
            reasons.append(
                f"behavior+uncertainty(beh={best_beh_dist:.2f}, H={entropy:.2f})"
            )

        is_ood = len(reasons) > 0
        # If the model confidently predicts a newly learned expanded class (>=4) and behavioral distance
        # is within that class's calibrated radius, trust In-Distribution!
        if pred_id >= len(BASE_CLASS_NAMES) and pred_id in per_cls_metrics:
            d_c_new, d_b_new, p_new = per_cls_metrics[pred_id]
            if d_b_new <= p_new.behavior_radius * 1.25 and confidence >= 0.55:
                is_ood = False
                reasons = []
                d_cos_pred = d_c_new
                best_beh_dist = d_b_new
                proto_beh = p_new

        nearest_name = (
            self.class_names[best_beh_cid]
            if best_beh_cid < len(self.class_names)
            else f"Class_{best_beh_cid}"
        )

        ctx = OODContext(
            is_ood=is_ood,
            cosine_distance=round(d_cos_pred, 4),
            cosine_threshold=round(proto_pred.cosine_radius, 4),
            behavior_distance=round(best_beh_dist, 4),
            behavior_threshold=round(proto_beh.behavior_radius, 4),
            energy=round(energy, 4),
            entropy=round(entropy, 4),
            nearest_class_id=best_beh_cid,
            nearest_class_name=nearest_name,
            confidence=round(confidence, 4),
            ood_reason="; ".join(reasons) if reasons else "in_distribution",
        )
        return pred_id, pred_name, confidence, ctx
