"""Server-side FCIL data helper (NO training happens on the Cloud).

Since TNver5 moved 100% of model training to the Edge Clients (Flower Federated FCIL), this module
only provides the read-only data the Cloud needs to *validate* the aggregated global model:
- the public 4-class Base Replay split (`server_base_replay.pt`) used by the Validation Gate,
- the anonymized incident replay store (stitched subgraphs of previously learned classes) so
  later 5 -> 6 -> K expansions keep validating the older classes,
- cleanup of exported `global_model_v*.pth` checkpoints on `socctl reset`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch_geometric.data import Data

from shared.config import BASE_MODEL_PATH, MODELS_DIR, STAGED_GRAPHS_DIR


class ServerRetrainer:
    """Validation-Gate data provider for Federated FCIL (kept name for backward compatibility)."""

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
