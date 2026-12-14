"""Local Graph Storage & Replay Buffer for each Edge Client (edge_storage/<client_id>/)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from shared.config import BASE_CLASS_NAMES, EDGE_STORAGE_DIR
from shared.gat_model import BotnetGAT, compute_file_sha256
from shared.ood_engine import DualSpaceOODEngine
from shared.schemas import PrototypeBankPayload


class LocalGraphStore:
    """Manages local_graphs.pt and scaler_meta.json strictly on the Edge Client."""

    def __init__(self, client_id: str, storage_root: Optional[Path] = None) -> None:
        self.client_id = client_id
        self.root = (storage_root or EDGE_STORAGE_DIR) / client_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.graphs_path = self.root / "local_graphs.pt"
        self.meta_path = self.root / "scaler_meta.json"

        self.graphs: List[Data] = []
        self.train_graphs: List[Data] = []
        self.test_graphs: List[Data] = []
        self.scaler_meta: Dict[str, Any] = {}
        self.file_sha256: str = ""

        # Auto-load if already provisioned on disk
        if self.graphs_path.exists():
            self.load_from_disk()

    def save_provisioned_bytes(
        self,
        raw_bytes: bytes,
        expected_sha256: Optional[str] = None,
        scaler_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.graphs_path.write_bytes(raw_bytes)
        actual_sha = compute_file_sha256(self.graphs_path)
        if expected_sha256 and actual_sha != expected_sha256:
            self.graphs_path.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for {self.client_id} graphs: expected {expected_sha256}, got {actual_sha}"
            )
        if scaler_meta:
            self.meta_path.write_text(json.dumps(scaler_meta, indent=2), encoding="utf-8")
        return self.load_from_disk()

    def load_from_disk(self) -> Dict[str, Any]:
        if not self.graphs_path.exists():
            return {"loaded": False, "total": 0, "train": 0, "test": 0}

        loaded = torch.load(self.graphs_path, map_location="cpu", weights_only=False)
        self.graphs = list(loaded)
        self.train_graphs = [g for g in self.graphs if getattr(g, "split", "train") == "train"]
        self.test_graphs = [g for g in self.graphs if getattr(g, "split", "test") == "test"]
        if not self.test_graphs and len(self.graphs) > 10:
            cut = int(len(self.graphs) * 0.8)
            self.train_graphs = self.graphs[:cut]
            self.test_graphs = self.graphs[cut:]

        self.file_sha256 = compute_file_sha256(self.graphs_path)
        if self.meta_path.exists():
            self.scaler_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

        return {
            "loaded": True,
            "total": len(self.graphs),
            "train": len(self.train_graphs),
            "test": len(self.test_graphs),
            "sha256": self.file_sha256,
        }

    def has_data(self) -> bool:
        return len(self.graphs) > 0

    def get_train_loader(self, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
        return DataLoader(self.train_graphs, batch_size=batch_size, shuffle=shuffle)

    def get_test_loader(self, batch_size: int = 32) -> DataLoader:
        return DataLoader(self.test_graphs, batch_size=batch_size, shuffle=False)

    def compute_local_prototypes(
        self,
        model: BotnetGAT,
        class_names: Optional[List[str]] = None,
        version: int = 1,
        device: str = "cpu",
    ) -> PrototypeBankPayload:
        """Compute 128-dim GAT + 10-dim behavioral prototypes strictly on Edge (0 B data exported)."""
        source = self.train_graphs if self.train_graphs else self.graphs
        ood = DualSpaceOODEngine(class_names=list(class_names or BASE_CLASS_NAMES), version=version)
        return ood.fit_from_graphs(
            model=model,
            graphs=source,
            class_names=list(class_names or BASE_CLASS_NAMES),
            version=version,
            device=device,
        )

    def sample_known_attack_test_graphs(
        self,
        model: BotnetGAT,
        max_samples: int = 15,
        device: str = "cpu",
    ) -> List[Tuple[int, str, Data]]:
        """Sample correctly predicted known attack graphs (DDoS/DoS/Recon) with edge_y ground truth."""
        source = self.test_graphs if self.test_graphs else self.graphs
        per_cls_limit = max(1, max_samples // 3)
        counts: Dict[int, int] = {1: 0, 2: 0, 3: 0}
        selected: List[Tuple[int, str, Data]] = []

        model.eval()
        with torch.no_grad():
            for g in source:
                true_cls = int(g.y.item())
                if true_cls not in (1, 2, 3):
                    continue
                if counts[true_cls] >= per_cls_limit:
                    continue
                b_vec = torch.zeros(g.num_nodes, dtype=torch.long, device=device)
                pred = (
                    model(g.x.to(device), g.edge_index.to(device), edge_attr=g.edge_attr.to(device), batch=b_vec)
                    .argmax(dim=-1)
                    .item()
                )
                if int(pred) == true_cls:
                    cname = BASE_CLASS_NAMES[true_cls]
                    selected.append((true_cls, cname, g))
                    counts[true_cls] += 1
                if len(selected) >= max_samples:
                    break
        return selected
