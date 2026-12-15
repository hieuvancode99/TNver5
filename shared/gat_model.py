"""BotnetGAT architecture matching fed_gat_global_model_4cls.pth 100% + dynamic 4->5->K expansion."""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool

from shared.config import (
    BASE_CLASS_NAMES,
    EDGE_DIM,
    GAT_HEADS,
    HIDDEN_DIM,
    NODE_DIM,
)


class BotnetGAT(nn.Module):
    """Exact BotnetGAT architecture trained in Doan.ipynb (28 tensors in state_dict)."""

    def __init__(
        self,
        node_dim: int = NODE_DIM,
        edge_dim: int = EDGE_DIM,
        hidden_dim: int = HIDDEN_DIM,
        heads: int = GAT_HEADS,
        num_classes: int = len(BASE_CLASS_NAMES),
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.num_classes = num_classes

        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)

        self.gat1 = GATv2Conv(
            hidden_dim * 2,
            hidden_dim,
            heads=heads,
            edge_dim=edge_dim,
            dropout=0.15,
        )
        self.norm1 = nn.LayerNorm(hidden_dim * heads)

        self.gat2 = GATv2Conv(
            hidden_dim * heads,
            hidden_dim,
            heads=1,
            concat=False,
            edge_dim=edge_dim,
            dropout=0.15,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Dual pooling: global_mean_pool || global_max_pool -> hidden_dim * 2 = 128
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, num_classes),
        )

    def encode_graph(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]]:
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Resolve optional differentiable edge mask: either explicit `edge_weight`
        # (from Dual-Objective GNNExplainer) or PyG's attached `gat1._edge_mask`.
        eff_weight: Optional[torch.Tensor] = None
        if edge_weight is not None and edge_index.numel() > 0:
            eff_weight = edge_weight.to(device=x.device, dtype=x.dtype).view(-1)
        elif (
            getattr(self.gat1, "_explain", False)
            and getattr(self.gat1, "_edge_mask", None) is not None
            and edge_index.numel() > 0
        ):
            raw_m = self.gat1._edge_mask[: edge_index.size(1)]
            eff_weight = raw_m.sigmoid() if getattr(self.gat1, "_apply_sigmoid", True) else raw_m

        node_emb = F.elu(self.node_encoder(x))
        active_node_deg: Optional[torch.Tensor] = None

        if edge_attr is not None and edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            edge_emb = F.elu(self.edge_encoder(edge_attr))

            node_edge_sum = torch.zeros(
                x.size(0), edge_emb.size(1), device=x.device, dtype=edge_emb.dtype
            )
            deg = torch.zeros(x.size(0), 1, device=x.device, dtype=edge_emb.dtype)

            if eff_weight is not None:
                w = eff_weight.unsqueeze(-1)
                node_edge_sum.index_add_(0, src, edge_emb * w)
                node_edge_sum.index_add_(0, dst, edge_emb * w)
                deg.index_add_(0, src, w)
                deg.index_add_(0, dst, w)
                node_edge_mean = node_edge_sum / deg.clamp(min=1e-6)
                active_node_deg = deg
            else:
                ones = torch.ones(edge_emb.size(0), 1, device=x.device, dtype=edge_emb.dtype)
                node_edge_sum.index_add_(0, src, edge_emb)
                node_edge_sum.index_add_(0, dst, edge_emb)
                deg.index_add_(0, src, ones)
                deg.index_add_(0, dst, ones)
                node_edge_mean = node_edge_sum / deg.clamp(min=1.0)
        else:
            node_edge_mean = torch.zeros_like(node_emb)

        h = torch.cat([node_emb, node_edge_mean], dim=-1)
        h = F.dropout(h, p=0.1, training=self.training)
        ea_eff = (
            edge_attr * eff_weight.unsqueeze(-1)
            if (eff_weight is not None and edge_attr is not None and edge_index.numel() > 0)
            else edge_attr
        )

        def _pool_graph(node_h: torch.Tensor) -> torch.Tensor:
            if (
                edge_weight is not None
                and active_node_deg is not None
                and int(batch.max().item()) == 0
            ):
                node_w = active_node_deg.clamp(min=0.0, max=1.0)
                mean_p = (node_h * node_w).sum(dim=0, keepdim=True) / node_w.sum().clamp(min=1e-6)
                max_p = (node_h * node_w + (1.0 - node_w) * (-1e4)).max(dim=0, keepdim=True).values
                return torch.cat([mean_p, max_p], dim=-1)
            return torch.cat([global_mean_pool(node_h, batch), global_max_pool(node_h, batch)], dim=-1)

        if return_attention:
            h, (ei1, alpha1) = self.gat1(
                h, edge_index, edge_attr=ea_eff, return_attention_weights=True
            )
            h = F.elu(self.norm1(h))
            h, (ei2, alpha2) = self.gat2(
                h, edge_index, edge_attr=ea_eff, return_attention_weights=True
            )
            h = F.elu(self.norm2(h))
            graph_emb = _pool_graph(h)
            return graph_emb, [(ei1, alpha1), (ei2, alpha2)]

        h = F.elu(self.norm1(self.gat1(h, edge_index, edge_attr=ea_eff)))
        h = F.elu(self.norm2(self.gat2(h, edge_index, edge_attr=ea_eff)))
        graph_emb = _pool_graph(h)
        return graph_emb

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        return_embedding: bool = False,
        edge_weight: Optional[torch.Tensor] = None,
    ):
        if return_attention:
            graph_emb, attn_list = self.encode_graph(
                x,
                edge_index,
                edge_attr=edge_attr,
                batch=batch,
                return_attention=True,
                edge_weight=edge_weight,
            )
            out = self.classifier(graph_emb)
            if return_embedding:
                return out, attn_list, graph_emb
            return out, attn_list

        graph_emb = self.encode_graph(
            x,
            edge_index,
            edge_attr=edge_attr,
            batch=batch,
            return_attention=False,
            edge_weight=edge_weight,
        )
        out = self.classifier(graph_emb)
        if return_embedding:
            return out, graph_emb
        return out

    def expand_classes(self, new_num_classes: int) -> None:
        """Dynamically expand classifier.4 from K -> new_num_classes preserving old weights verbatim."""
        old_head: nn.Linear = self.classifier[4]  # type: ignore[assignment]
        old_k = old_head.out_features
        if new_num_classes <= old_k:
            return

        device = old_head.weight.device
        dtype = old_head.weight.dtype
        new_head = nn.Linear(old_head.in_features, new_num_classes, device=device, dtype=dtype)
        with torch.no_grad():
            # Preserve existing class rows identically
            new_head.weight[:old_k].copy_(old_head.weight)
            new_head.bias[:old_k].copy_(old_head.bias)
            # Small balanced init for new classes to avoid disrupting base 4-class logits
            nn.init.xavier_uniform_(new_head.weight[old_k:], gain=0.5)
            new_head.bias[old_k:].zero_()

        self.classifier[4] = new_head
        self.num_classes = new_num_classes

    def backbone_parameters(self):
        for name, param in self.named_parameters():
            if not name.startswith("classifier."):
                yield param

    def head_parameters(self):
        for name, param in self.named_parameters():
            if name.startswith("classifier."):
                yield param

    def get_numpy_weights(self) -> List[np.ndarray]:
        return [val.detach().cpu().numpy().copy() for _, val in self.state_dict().items()]

    def set_numpy_weights(self, weights: List[np.ndarray]) -> None:
        keys = list(self.state_dict().keys())
        if len(weights) != len(keys):
            raise ValueError(
                f"Expected {len(keys)} weight tensors for BotnetGAT, got {len(weights)}"
            )
        # Auto-expand classifier.4 if incoming weights have more classes
        head_weight_idx = keys.index("classifier.4.weight")
        incoming_classes = int(weights[head_weight_idx].shape[0])
        if incoming_classes > self.num_classes:
            self.expand_classes(incoming_classes)
        elif incoming_classes < self.num_classes:
            self.classifier[4] = nn.Linear(self.hidden_dim, incoming_classes)
            self.num_classes = incoming_classes

        state_dict = OrderedDict(
            (k, torch.tensor(v, dtype=torch.float32)) for k, v in zip(keys, weights)
        )
        self.load_state_dict(state_dict, strict=True)


def compute_file_sha256(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_weights_sha256(weights: List[np.ndarray]) -> str:
    h = hashlib.sha256()
    for arr in weights:
        h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    return h.hexdigest()


def save_model_checkpoint(
    model: BotnetGAT,
    path: Union[str, Path],
    version: int,
    class_names: List[str],
    prototypes: Optional[Dict[str, Any]] = None,
    mitigation_families: Optional[Dict[str, str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "version": int(version),
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "prototypes": prototypes,
        "mitigation_families": mitigation_families or {},
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return compute_file_sha256(out_path)


def load_model_checkpoint(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[BotnetGAT, Dict[str, Any]]:
    """Load either raw OrderedDict (fed_gat_global_model_4cls.pth) or enriched checkpoint."""
    ckpt_path = Path(path)
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(raw, dict) and "state_dict" in raw:
        state_dict = raw["state_dict"]
        class_names = list(raw.get("class_names", BASE_CLASS_NAMES))
        version = int(raw.get("version", 1))
        prototypes = raw.get("prototypes")
        mitigation_families = dict(raw.get("mitigation_families", {}))
        metadata = dict(raw.get("metadata", {}))
    else:
        state_dict = raw
        num_cls = int(state_dict["classifier.4.weight"].shape[0])
        class_names = (
            list(BASE_CLASS_NAMES)
            if num_cls == len(BASE_CLASS_NAMES)
            else [f"Class_{i}" for i in range(num_cls)]
        )
        version = 1
        prototypes = None
        mitigation_families = {}
        metadata = {"source": "raw_state_dict"}

    num_classes = int(state_dict["classifier.4.weight"].shape[0])
    model = BotnetGAT(
        node_dim=NODE_DIM,
        edge_dim=EDGE_DIM,
        hidden_dim=HIDDEN_DIM,
        heads=GAT_HEADS,
        num_classes=num_classes,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    info = {
        "version": version,
        "class_names": class_names,
        "prototypes": prototypes,
        "mitigation_families": mitigation_families,
        "metadata": metadata,
        "sha256": compute_file_sha256(ckpt_path),
    }
    return model, info
