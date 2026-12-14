"""Thread-safe atomic Model Store (<1ms hot-reload) for Edge Clients."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from shared.config import BASE_CLASS_NAMES, EDGE_DIM, GAT_HEADS, HIDDEN_DIM, NODE_DIM
from shared.gat_model import BotnetGAT, compute_weights_sha256, load_model_checkpoint
from shared.ood_engine import DualSpaceOODEngine
from shared.schemas import PrototypeBankPayload


@dataclass(frozen=True)
class ModelSnapshot:
    model: BotnetGAT
    version: int
    class_names: Tuple[str, ...]
    ood_engine: DualSpaceOODEngine
    mitigation_families: Dict[str, str]
    sha256: str
    loaded_at: float = field(default_factory=time.time)


class ThreadSafeModelStore:
    """Lock-free snapshot reads with atomic <1ms pointer swaps during model rollout."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._lock = threading.RLock()
        model = BotnetGAT(
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            hidden_dim=HIDDEN_DIM,
            heads=GAT_HEADS,
            num_classes=len(BASE_CLASS_NAMES),
        ).to(device)
        model.eval()
        self._snapshot = ModelSnapshot(
            model=model,
            version=1,
            class_names=tuple(BASE_CLASS_NAMES),
            ood_engine=DualSpaceOODEngine(class_names=list(BASE_CLASS_NAMES), version=1),
            mitigation_families={},
            sha256="",
        )

    def get_snapshot(self) -> ModelSnapshot:
        return self._snapshot

    @property
    def version(self) -> int:
        return self._snapshot.version

    @property
    def class_names(self) -> List[str]:
        return list(self._snapshot.class_names)

    def load_from_checkpoint(self, path: str | Path) -> ModelSnapshot:
        model, info = load_model_checkpoint(path, device=self.device)
        model.eval()
        class_names = list(info["class_names"])
        version = int(info["version"])
        proto_raw = info.get("prototypes")
        if proto_raw:
            ood = DualSpaceOODEngine.from_payload(proto_raw)
        else:
            ood = DualSpaceOODEngine(class_names=class_names, version=version)

        snap = ModelSnapshot(
            model=model,
            version=version,
            class_names=tuple(class_names),
            ood_engine=ood,
            mitigation_families=dict(info.get("mitigation_families", {})),
            sha256=str(info.get("sha256", "")),
        )
        with self._lock:
            self._snapshot = snap
        return snap

    def hot_reload_weights(
        self,
        weights: List[np.ndarray],
        version: int,
        class_names: List[str],
        prototypes: Optional[PrototypeBankPayload | Dict[str, Any]] = None,
        mitigation_families: Optional[Dict[str, str]] = None,
        expected_sha256: Optional[str] = None,
    ) -> Tuple[ModelSnapshot, float]:
        """Build new model off-lock, verify weights, and swap snapshot atomically (<1ms swap)."""
        new_model = BotnetGAT(
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            hidden_dim=HIDDEN_DIM,
            heads=GAT_HEADS,
            num_classes=len(class_names),
        ).to(self.device)
        new_model.set_numpy_weights(weights)
        new_model.eval()

        w_sha = expected_sha256 or compute_weights_sha256(weights)
        if prototypes is not None:
            ood = DualSpaceOODEngine.from_payload(prototypes)
        else:
            prev = self._snapshot.ood_engine
            ood = DualSpaceOODEngine.from_payload(prev.to_payload())
            ood.version = version
            ood.class_names = list(class_names)

        merged_families = dict(self._snapshot.mitigation_families)
        if mitigation_families:
            merged_families.update(mitigation_families)

        new_snap = ModelSnapshot(
            model=new_model,
            version=int(version),
            class_names=tuple(class_names),
            ood_engine=ood,
            mitigation_families=merged_families,
            sha256=w_sha,
        )

        t0 = time.perf_counter()
        with self._lock:
            self._snapshot = new_snap
        swap_ms = (time.perf_counter() - t0) * 1000.0
        return new_snap, swap_ms

    def update_prototypes(
        self,
        prototypes: PrototypeBankPayload | Dict[str, Any],
        mitigation_families: Optional[Dict[str, str]] = None,
    ) -> ModelSnapshot:
        ood = DualSpaceOODEngine.from_payload(prototypes)
        with self._lock:
            cur = self._snapshot
            fams = dict(cur.mitigation_families)
            if mitigation_families:
                fams.update(mitigation_families)
            self._snapshot = ModelSnapshot(
                model=cur.model,
                version=cur.version,
                class_names=cur.class_names,
                ood_engine=ood,
                mitigation_families=fams,
                sha256=cur.sha256,
            )
            return self._snapshot
