"""Thread 2: Flower (flwr) gRPC Edge Client for Mode 1 (FedAvg when HEALTHY) & Mode 2 (FedEval Rollout)."""
from __future__ import annotations

import copy
import json
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from edge_client.health_monitor import EdgeHealthMonitor
from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import LocalGraphStore
from shared.config import BASE_CLASS_NAMES
from shared.gat_model import BotnetGAT

logger = logging.getLogger("tnver5.fl_worker")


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
    ) -> None:
        self.client_id = client_id
        self.domain = domain
        self.model_store = model_store
        self.graph_store = graph_store
        self.health_monitor = health_monitor
        self.on_model_updated = on_model_updated

    def get_properties(self, config: Dict[str, Any]) -> Dict[str, Any]:
        snap = self.model_store.get_snapshot()
        return {
            "client_id": self.client_id,
            "domain": self.domain,
            "status": self.health_monitor.status.value,
            "model_version": int(snap.version),
            "num_classes": len(snap.class_names),
            "local_graph_count": len(self.graph_store.graphs),
        }

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        snap = self.model_store.get_snapshot()
        return snap.model.get_numpy_weights()

    def fit(
        self, parameters: List[np.ndarray], config: Dict[str, Any]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """Mode 1 Normal FL: ONLY permitted when client is HEALTHY (0 bytes raw traffic exported)."""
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

        total_loss = 0.0
        total_samples = 0
        for _ in range(local_epochs):
            epoch_loss = 0.0
            n_graphs = 0
            for batch in loader:
                batch = batch.to(self.model_store.device)
                optimizer.zero_grad()
                out = train_model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                loss = criterion(out, batch.y)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * batch.num_graphs
                n_graphs += batch.num_graphs
            total_loss = epoch_loss / max(1, n_graphs)
            total_samples = n_graphs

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
