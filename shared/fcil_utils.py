"""Shared FCIL graph normalization and local stitching utilities for Edge Clients and Cloud Server."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
from torch_geometric.data import Data

from shared.config import EDGE_FEATURE_COLS


def strip_to_core_data(g: Data, label_id: int | None = None) -> Data:
    """Normalize PyG Data to uniform (x, edge_index, edge_attr, y) keys for safe batching."""
    y_val = (
        torch.tensor([int(label_id)], dtype=torch.long)
        if label_id is not None
        else g.y.detach().clone().long()
    )
    return Data(
        x=g.x.detach().clone().float(),
        edge_index=g.edge_index.detach().clone().long(),
        edge_attr=g.edge_attr.detach().clone().float(),
        y=y_val,
    )


def stitch_attack_subgraph_with_normal_bg(
    atk_sub: Data,
    normal_bg: Data,
    label_id: int,
    rng: np.random.Generator,
    noise_std: float = 0.08,
) -> Data:
    """Reconstruct a full 35-48 edge training window by stitching an attack subgraph
    with a Normal background graph (on Edge: client's own Normal graphs; on Server: replay Normal pool).
    """
    n_bg_nodes = normal_bg.x.size(0)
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

    shifted_atk_ei = atk_ei + n_bg_nodes
    combined_ei = torch.cat([bg_ei, shifted_atk_ei], dim=1)
    combined_ea = torch.cat([bg_ea, atk_ea], dim=0)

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
        y=torch.tensor([int(label_id)], dtype=torch.long),
    )


def build_stitched_class_graphs(
    raw_subgraphs: Sequence[Data],
    normal_bg_pool: Sequence[Data],
    label_id: int,
    rng: np.random.Generator,
    n_stitched: int = 56,
    n_direct: int = 12,
    noise_std: float = 0.07,
) -> List[Data]:
    """Generate balanced stitched + lightly augmented direct graphs for a new attack class."""
    out: List[Data] = []
    if not raw_subgraphs or not normal_bg_pool:
        return out
    for i in range(n_stitched):
        src_sub = raw_subgraphs[i % len(raw_subgraphs)]
        bg_g = normal_bg_pool[int(rng.integers(0, len(normal_bg_pool)))]
        out.append(
            stitch_attack_subgraph_with_normal_bg(
                src_sub, bg_g, label_id=label_id, rng=rng, noise_std=noise_std
            )
        )
        if i < n_direct:
            out.append(
                Data(
                    x=src_sub.x + torch.randn_like(src_sub.x) * 0.04,
                    edge_index=src_sub.edge_index.clone(),
                    edge_attr=src_sub.edge_attr + torch.randn_like(src_sub.edge_attr) * 0.06,
                    y=torch.tensor([int(label_id)], dtype=torch.long),
                )
            )
    return out
