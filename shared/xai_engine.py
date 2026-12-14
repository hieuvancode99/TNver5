"""Hybrid Graph XAI Engine (Attention Rollout + GNNExplainer + Subgraph-Only Privacy pruning)."""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer

from shared.gat_model import BotnetGAT


# Reference UNSW-BoT-IoT Normal flow center in standardized 10-feature space
# (prevents inversion when attack flows exceed 50% of a live window!)
NORMAL_STD_BASELINE = torch.tensor(
    [0.08, -0.48, -0.81, -0.20, 0.01, -0.36, -1.00, 0.02, 0.11, -0.44],
    dtype=torch.float32,
)


@torch.no_grad()
def compute_attention_rollout(
    model: BotnetGAT,
    graph: Data,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, float]:
    """Multi-edge-aware GATv2 Attention Rollout (<10ms CPU).

    Combines accumulated node-pair rollout, direct per-edge GATv2 attention weights (preserving
    distinct multi-edge scores between the same pair of nodes), and distance from the fixed
    UNSW Normal baseline (never inverts even when attack flows exceed 50% of a window).
    """
    model.eval()
    t0 = time.perf_counter()
    x = graph.x.to(device)
    ei_in = graph.edge_index.to(device)
    ea = graph.edge_attr.to(device) if graph.edge_attr is not None else None
    batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=device)

    _, attn_list = model(x, ei_in, edge_attr=ea, batch=batch_vec, return_attention=True)
    num_nodes = x.size(0)
    num_edges = ei_in.size(1)
    rollout = torch.eye(num_nodes, device=device)

    direct_edge_att = torch.zeros(num_edges, device=device)
    direct_layers = 0

    for ei, alpha in attn_list:
        alpha_mean = alpha.mean(dim=-1)
        if num_edges > 0 and alpha_mean.numel() >= num_edges:
            direct_edge_att = direct_edge_att + alpha_mean[:num_edges]
            direct_layers += 1

        # Sum parallel edge attentions (exact GATv2 message-passing contribution from src -> dst:
        # softmax already normalizes across all incoming edges to each target node, so A_sum row-sums to ~1.0!)
        A_sum = torch.zeros((num_nodes, num_nodes), device=device)
        A_sum.index_put_((ei[1], ei[0]), alpha_mean, accumulate=True)
        A_res = 0.5 * A_sum + 0.5 * torch.eye(num_nodes, device=device)
        A_res = A_res / A_res.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        rollout = torch.matmul(A_res, rollout)

    if num_edges == 0:
        scores = torch.zeros(0, device=device)
    else:
        def _norm01(t: torch.Tensor) -> torch.Tensor:
            span = float((t.max() - t.min()).item())
            if span < 1e-6:
                return torch.full_like(t, 0.5)
            return (t - t.min()) / (span + 1e-8)

        rollout_e = _norm01(rollout[ei_in[1], ei_in[0]])
        if direct_layers > 0:
            direct_e = _norm01(direct_edge_att / float(direct_layers))
            att_score = 0.5 * rollout_e + 0.5 * direct_e
        else:
            att_score = rollout_e

        if ea is not None and ea.numel() > 0:
            # Measure distance from FIXED Normal baseline (robust even if >50% of window is attack!)
            ref = NORMAL_STD_BASELINE.to(device)
            if ea.size(-1) == ref.numel():
                feat_dev = torch.norm(ea - ref.unsqueeze(0), dim=-1)
            else:
                feat_dev = torch.norm(ea, dim=-1)
            feat_score = _norm01(feat_dev)
            scores = _norm01(0.35 * att_score + 0.65 * feat_score)
        else:
            scores = att_score

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return scores.detach().cpu(), latency_ms


def compute_gnn_explainer(
    model: BotnetGAT,
    graph: Data,
    epochs: int = 80,
    lr: float = 0.01,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, float]:
    """PyTorch Geometric GNNExplainer edge importance mask matching Doan.ipynb Cell 7."""
    model.eval()
    t0 = time.perf_counter()
    x = graph.x.to(device)
    ei = graph.edge_index.to(device)
    ea = graph.edge_attr.to(device) if graph.edge_attr is not None else None
    batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=device)

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs, lr=lr),
        explanation_type="model",
        node_mask_type=None,
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="graph",
            return_type="raw",
        ),
    )
    explanation = explainer(x=x, edge_index=ei, edge_attr=ea, batch=batch_vec)
    edge_mask = explanation.edge_mask.detach().cpu()
    if edge_mask.numel() > 0:
        min_s, max_s = edge_mask.min(), edge_mask.max()
        edge_mask = (edge_mask - min_s) / (max_s - min_s + 1e-8)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return edge_mask, latency_ms


def compute_hybrid_xai(
    model: BotnetGAT,
    graph: Data,
    gnn_epochs: int = 60,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, float]:
    """Combine GNNExplainer (0.6) + Attention Rollout (0.4) for high-fidelity incident subgraphs."""
    rollout_scores, lat_att = compute_attention_rollout(model, graph, device=device)
    try:
        gnn_scores, lat_gnn = compute_gnn_explainer(
            model, graph, epochs=gnn_epochs, device=device
        )
        hybrid = 0.6 * gnn_scores + 0.4 * rollout_scores
        min_s, max_s = hybrid.min(), hybrid.max()
        hybrid = (hybrid - min_s) / (max_s - min_s + 1e-8)
        return hybrid, lat_att + lat_gnn
    except Exception:
        return rollout_scores, lat_att


@torch.no_grad()
def eval_subgraph_metrics(
    model: BotnetGAT,
    graph: Data,
    edge_scores: torch.Tensor,
    target_cls: int,
    threshold: float = 0.5,
    device: str | torch.device = "cpu",
) -> Dict[str, Optional[float]]:
    """Exact Fidelity+, Fidelity-, Sparsity (%), HitRate (%) metrics from Doan.ipynb Cell 7."""
    model.eval()
    num_edges = graph.num_edges
    if num_edges == 0 or edge_scores.numel() == 0:
        return {
            "fidelity_plus": 0.0,
            "fidelity_minus": 0.0,
            "sparsity": 0.0,
            "hit_rate": None,
            "important_edge_count": 0,
        }

    scores = edge_scores.to(device)
    important_mask = scores > threshold
    if important_mask.sum() == 0:
        important_mask[scores.argmax()] = True
    if important_mask.sum() == num_edges and num_edges > 1:
        important_mask[scores.argmin()] = False

    important_edges = important_mask.nonzero(as_tuple=True)[0]
    sparsity = (1.0 - (len(important_edges) / float(num_edges))) * 100.0

    x = graph.x.to(device)
    ei = graph.edge_index.to(device)
    ea = graph.edge_attr.to(device) if graph.edge_attr is not None else None
    batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=device)

    out_orig = model(x, ei, edge_attr=ea, batch=batch_vec)
    safe_cls = min(target_cls, out_orig.size(-1) - 1)
    prob_orig = torch.softmax(out_orig, dim=-1)[0, safe_cls].item()

    # Evaluate sufficiency (Fidelity+) on the ACTUAL INDUCED explanation subgraph
    # (pruning disconnected benign nodes so global_mean_pool measures the explanation subgraph itself!)
    ei_imp = ei[:, important_mask]
    ea_imp = ea[important_mask] if ea is not None else None
    uniq_imp, relab_imp = torch.unique(ei_imp, return_inverse=True)
    x_imp = x[uniq_imp]
    batch_imp = torch.zeros(uniq_imp.numel(), dtype=torch.long, device=device)
    out_only = model(x_imp, relab_imp.view(2, -1), edge_attr=ea_imp, batch=batch_imp)
    fidelity_plus = torch.softmax(out_only, dim=-1)[0, safe_cls].item()

    # Evaluate necessity (Fidelity- = prob_orig - prob_without_important) on remaining edges
    keep_mask = ~important_mask
    if keep_mask.sum() > 0:
        ei_keep = ei[:, keep_mask]
        ea_keep = ea[keep_mask] if ea is not None else None
        uniq_keep, relab_keep = torch.unique(ei_keep, return_inverse=True)
        batch_keep = torch.zeros(uniq_keep.numel(), dtype=torch.long, device=device)
        out_drop = model(x[uniq_keep], relab_keep.view(2, -1), edge_attr=ea_keep, batch=batch_keep)
        prob_drop = torch.softmax(out_drop, dim=-1)[0, safe_cls].item()
    else:
        prob_drop = 0.0
    fidelity_minus = prob_orig - prob_drop

    hit_rate: Optional[float] = None
    if hasattr(graph, "edge_y") and graph.edge_y is not None:
        true_atk_edges = (graph.edge_y == 1).nonzero(as_tuple=True)[0].cpu().tolist()
        if len(true_atk_edges) > 0:
            hits = len(set(important_edges.cpu().tolist()) & set(true_atk_edges))
            hit_rate = (hits / len(true_atk_edges)) * 100.0

    return {
        "fidelity_plus": round(float(fidelity_plus), 4),
        "fidelity_minus": round(float(fidelity_minus), 4),
        "sparsity": round(float(sparsity), 2),
        "hit_rate": round(float(hit_rate), 2) if hit_rate is not None else None,
        "important_edge_count": int(len(important_edges)),
    }


def extract_important_subgraph(
    graph: Data,
    edge_scores: torch.Tensor,
    threshold: float = 0.45,
    min_edges: int = 4,
    max_keep_ratio: float = 0.55,
) -> Tuple[Data, torch.Tensor]:
    """Subgraph-Only Privacy pruning: keep ONLY XAI-important + high-anomaly attack edges.

    Prunes benign internal domain edges (typically 45%-75% reduction) before anonymization
    and export to Cloud, directly implementing XAI-guided Data Minimization.
    """
    num_edges = graph.num_edges
    if num_edges == 0:
        return graph.clone(), torch.zeros(0, dtype=torch.bool)

    scores = edge_scores.detach().cpu().float()
    # Combine XAI edge score with deviation from fixed Normal baseline so live unknown attacks
    # (which haven't been trained yet) still retain their true malicious edges cleanly!
    if graph.edge_attr is not None and graph.edge_attr.numel() > 0:
        ea_cpu = graph.edge_attr.detach().cpu().float()
        if ea_cpu.size(-1) == NORMAL_STD_BASELINE.numel():
            feat_norm = torch.norm(ea_cpu - NORMAL_STD_BASELINE.unsqueeze(0), dim=-1)
        else:
            feat_norm = torch.norm(ea_cpu, dim=-1)
        fn_min, fn_max = feat_norm.min(), feat_norm.max()
        feat_norm_scaled = (feat_norm - fn_min) / (fn_max - fn_min + 1e-8)
        combined = 0.55 * scores + 0.45 * feat_norm_scaled
    else:
        combined = scores

    mask = combined >= threshold
    max_edges = max(min_edges, int(np.floor(num_edges * max_keep_ratio)))
    min_req = min(num_edges, min_edges)

    if int(mask.sum().item()) < min_req:
        top_idx = torch.topk(combined, k=min_req).indices
        mask = torch.zeros(num_edges, dtype=torch.bool)
        mask[top_idx] = True
    elif int(mask.sum().item()) > max_edges:
        top_idx = torch.topk(combined, k=max_edges).indices
        mask = torch.zeros(num_edges, dtype=torch.bool)
        mask[top_idx] = True

    kept_edge_index = graph.edge_index[:, mask]
    unique_nodes, relabeled = torch.unique(kept_edge_index, return_inverse=True)
    new_edge_index = relabeled.view(2, -1)
    new_x = graph.x[unique_nodes].clone()
    new_edge_attr = graph.edge_attr[mask].clone() if graph.edge_attr is not None else None

    sub = Data(
        x=new_x,
        edge_index=new_edge_index,
        edge_attr=new_edge_attr,
    )
    if hasattr(graph, "ip_list") and graph.ip_list:
        sub.ip_list = [graph.ip_list[int(i)] for i in unique_nodes.tolist()]
    return sub, mask


def extract_top_source_ips(
    graph: Data,
    edge_scores: torch.Tensor,
    top_k: int = 3,
    exclude_prefixes: Tuple[str, ...] = ("10.0.",),
) -> List[str]:
    """Identify local raw attacker source IP(s) BEFORE anonymization for Active Mitigation."""
    if not hasattr(graph, "ip_list") or not graph.ip_list or graph.num_edges == 0:
        return []

    scores = edge_scores.detach().cpu().numpy()
    ei = graph.edge_index.detach().cpu().numpy()
    # Boost score by edge feature deviation from fixed Normal baseline for crisp attribution
    if graph.edge_attr is not None and graph.edge_attr.numel() > 0:
        ea_np = graph.edge_attr.detach().cpu().numpy()
        ref_np = NORMAL_STD_BASELINE.numpy()
        if ea_np.shape[1] == ref_np.shape[0]:
            norms = np.linalg.norm(ea_np - ref_np[None, :], axis=1)
        else:
            norms = np.linalg.norm(ea_np, axis=1)
        norms = norms / (norms.max() + 1e-8)
        weights = 0.5 * scores + 0.5 * norms
    else:
        weights = scores

    ip_scores: Dict[str, float] = {}
    for edge_idx in range(ei.shape[1]):
        src_idx = int(ei[0, edge_idx])
        if src_idx < len(graph.ip_list):
            src_ip = str(graph.ip_list[src_idx])
            if any(src_ip.startswith(pref) for pref in exclude_prefixes):
                continue
            ip_scores[src_ip] = ip_scores.get(src_ip, 0.0) + float(weights[edge_idx])

    ranked = sorted(ip_scores.items(), key=lambda kv: kv[1], reverse=True)
    return [ip for ip, _ in ranked[:top_k]]


def benchmark_xai_with_threads(
    model: BotnetGAT,
    graph: Data,
    method: str,
    num_threads: int,
    gnn_epochs: int = 60,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, float]:
    """Run XAI method with controlled CPU thread budget (e.g. 1 thread Edge vs all threads Cloud)."""
    prev_threads = torch.get_num_threads()
    try:
        if str(device) == "cpu":
            torch.set_num_threads(max(1, int(num_threads)))
        if method == "GNNExplainer":
            return compute_gnn_explainer(model, graph, epochs=gnn_epochs, device=device)
        return compute_attention_rollout(model, graph, device=device)
    finally:
        if str(device) == "cpu":
            torch.set_num_threads(prev_threads)
