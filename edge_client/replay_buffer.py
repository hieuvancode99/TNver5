"""Local Graph Storage & Replay Buffer for each Edge Client (edge_storage/<client_id>/)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from shared.config import BASE_CLASS_NAMES, EDGE_STORAGE_DIR
from shared.fcil_utils import strip_to_core_data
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
        self.pending_ood_path = self.root / "pending_ood_graphs.pt"
        self.fcil_replay_path = self.root / "fcil_replay_graphs.pt"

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

    # --- Local FCIL Incident & Anti-Forgetting Replay Buffers (strictly on Edge) ---

    def save_pending_ood_graphs(self, graphs: Sequence[Data], trigger_type: str = "") -> int:
        """Persist local pruned OOD graphs on Edge for upcoming Federated Client Retraining."""
        cleaned = [strip_to_core_data(g, label_id=-1) for g in graphs if g.num_edges > 0][:16]
        if not cleaned:
            return 0
        payload = {"trigger_type": trigger_type, "graphs": cleaned}
        torch.save(payload, self.pending_ood_path)
        return len(cleaned)

    def load_pending_ood_graphs(self) -> List[Data]:
        if not self.pending_ood_path.exists():
            return []
        raw = torch.load(self.pending_ood_path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            return list(raw.get("graphs", []))
        return list(raw)

    def save_fcil_class_replay(self, class_id: int, graphs: Sequence[Data]) -> None:
        """Persist learned FCIL class graphs locally so future K -> K+1 rounds never forget."""
        store: Dict[int, List[Data]] = {}
        if self.fcil_replay_path.exists():
            raw = torch.load(self.fcil_replay_path, map_location="cpu", weights_only=False)
            if isinstance(raw, dict):
                store = {int(k): list(v) for k, v in raw.items()}
        store[int(class_id)] = [strip_to_core_data(g, label_id=class_id) for g in graphs][:44]
        torch.save(store, self.fcil_replay_path)

    def load_fcil_replay_graphs(
        self,
        exclude_class_id: Optional[int] = None,
        max_class_id: Optional[int] = None,
    ) -> List[Data]:
        if not self.fcil_replay_path.exists():
            return []
        raw = torch.load(self.fcil_replay_path, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict):
            return []
        out: List[Data] = []
        for cid_k, g_list in raw.items():
            cid_i = int(cid_k)
            if exclude_class_id is not None and cid_i == int(exclude_class_id):
                continue
            if max_class_id is not None and cid_i >= int(max_class_id):
                continue
            out.extend([strip_to_core_data(g, label_id=cid_i) for g in g_list])
        return out

    def clear_fcil_stores(self) -> None:
        self.pending_ood_path.unlink(missing_ok=True)
        self.fcil_replay_path.unlink(missing_ok=True)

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
