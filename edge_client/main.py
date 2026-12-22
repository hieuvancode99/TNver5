"""Edge Client FastAPI Application (Read-Only UI :8001/:8002/:8003 + IoT Gateway :9001/:9002/:9003
+ Defense Worker + Flower gRPC Client + Server Provisioning/Management Sync)."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx
import numpy as np
import torch
import uvicorn
import websockets
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from torch_geometric.data import Data

from edge_client.defense_worker import DefenseWorker
from edge_client.fl_worker import EdgeFlowerClient, FlowerClientWorker
from edge_client.health_monitor import EdgeHealthMonitor
from edge_client.iot_gateway import IoTGateway
from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import LocalGraphStore
from edge_client.scapy_sniffer import OptionalScapySniffer
from shared.anonymizer import SubgraphAnonymizer
from shared.config import (
    BASE_CLASS_NAMES,
    BASE_MODEL_PATH,
    CLIENT_CONFIGS,
    EDGE_STORAGE_DIR,
    ENABLE_SCAPY_SNIFFER,
    FLOWER_PORT,
    MITIGATION_MODE,
    SERVER_PORT,
)
from shared.flow_extractor import LiveFlowGraphExtractor
from shared.schemas import (
    ClientHeartbeatPayload,
    ClientRegistrationPayload,
    ClientStatus,
    utc_now_iso,
)
from shared.xai_engine import benchmark_xai_with_threads, eval_subgraph_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("tnver5.edge")

EDGE_STATIC_DIR = Path(__file__).resolve().parent / "static"


class EdgeBenchmarkRequest(BaseModel):
    samples: int = 12
    edge_threads: int = 1
    gnn_epochs: int = 120


class UnblockMitigationRequest(BaseModel):
    target: Optional[str] = None  # masked IP (e.g. '172.16.***.13'), raw IP, or None/'all'


class EdgeClientRuntime:
    """Bundles all runtime services for one IoT Edge domain client."""

    def __init__(
        self,
        client_id: str,
        server_host: str = "127.0.0.1",
        server_port: int = SERVER_PORT,
        flower_port: int = FLOWER_PORT,
        ui_port: Optional[int] = None,
        gateway_port: Optional[int] = None,
        storage_root: Optional[Path] = None,
        base_model_path: Optional[Path] = None,
        mitigation_mode: str = MITIGATION_MODE,
        enable_flower: bool = True,
        enable_scapy: bool = ENABLE_SCAPY_SNIFFER,
        scapy_iface: Optional[str] = None,
    ) -> None:
        cfg = CLIENT_CONFIGS.get(client_id, CLIENT_CONFIGS["client1"])
        self.client_id = client_id
        self.domain = str(cfg["domain"])
        self.display_name = str(cfg["display_name"])
        self.subnet_prefix = str(cfg["subnet_prefix"])
        self.ui_port = int(ui_port if ui_port is not None else cfg["ui_port"])
        self.gateway_port = int(gateway_port if gateway_port is not None else cfg["gateway_port"])

        self.server_http_url = f"http://{server_host}:{server_port}"
        self.server_ws_url = f"ws://{server_host}:{server_port}/ws/client/{client_id}"
        self.server_grpc_addr = f"{server_host}:{flower_port}"
        self.base_model_path = Path(base_model_path or BASE_MODEL_PATH)
        self.enable_flower = enable_flower
        self.enable_scapy = enable_scapy
        self.scapy_iface = scapy_iface
        self.scapy_sniffer: Optional[OptionalScapySniffer] = None

        self.storage_root = Path(storage_root or EDGE_STORAGE_DIR)
        self.model_store = ThreadSafeModelStore(device="cpu")
        if self.base_model_path.exists():
            self.model_store.load_from_checkpoint(self.base_model_path)

        self.graph_store = LocalGraphStore(client_id, storage_root=self.storage_root)
        self.health_monitor = EdgeHealthMonitor(client_id)
        self.flow_extractor = LiveFlowGraphExtractor()
        self.anonymizer = SubgraphAnonymizer(
            client_id, storage_root=self.storage_root / client_id
        )

        # Apply local scaler metadata if graphs were already provisioned
        if self.graph_store.scaler_meta:
            self._apply_scaler_meta(self.graph_store.scaler_meta)
        if self.graph_store.has_data():
            snap = self.model_store.get_snapshot()
            local_proto = self.graph_store.compute_local_prototypes(
                snap.model, class_names=list(snap.class_names), version=snap.version
            )
            self.model_store.update_prototypes(local_proto)

        self.gateway = IoTGateway(
            client_id=self.client_id,
            domain=self.domain,
            subnet_prefix=self.subnet_prefix,
            host="0.0.0.0",
            port=self.gateway_port,
            mitigation_mode=mitigation_mode,
            flow_callback=self.flow_extractor.add_flow,
            model_version_getter=lambda: self.model_store.version,
        )

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ui_sockets: Set[WebSocket] = set()
        self._bg_tasks: List[asyncio.Task] = []

        # Local training telemetry (convergence table on the Edge UI) + model update log
        self._train_lock = threading.Lock()
        self._train_sessions: List[Dict[str, Any]] = []  # newest first, capped
        self._model_updates: List[Dict[str, Any]] = []  # newest first, capped
        self._model_sync_lock: Optional[asyncio.Lock] = None
        self._last_auto_sync_attempt: float = 0.0

        self.defense_worker = DefenseWorker(
            client_id=self.client_id,
            domain=self.domain,
            server_http_url=self.server_http_url,
            gateway=self.gateway,
            model_store=self.model_store,
            health_monitor=self.health_monitor,
            flow_extractor=self.flow_extractor,
            anonymizer=self.anonymizer,
            graph_store=self.graph_store,
            on_local_event=self._broadcast_from_thread,
        )

        self.flower_client = EdgeFlowerClient(
            client_id=self.client_id,
            domain=self.domain,
            model_store=self.model_store,
            graph_store=self.graph_store,
            health_monitor=self.health_monitor,
            on_model_updated=self._on_flower_model_updated,
            on_train_progress=self._on_train_progress,
            telemetry_getter=lambda: self.gateway.get_telemetry(self.health_monitor.status.value),
        )
        self.flower_worker = FlowerClientWorker(
            server_grpc_address=self.server_grpc_addr,
            flower_client=self.flower_client,
        )

    def _apply_scaler_meta(self, meta: Dict[str, Any]) -> None:
        mean = meta.get("scaler_mean") or meta.get("mean")
        scale = meta.get("scaler_scale") or meta.get("scale")
        proto_map = meta.get("proto_mapping")
        if mean and scale:
            self.flow_extractor.update_scaler(mean, scale, proto_map=proto_map)

    def _on_flower_model_updated(
        self, version: int, class_names: List[str], swap_ms: float, source: str = "flower_rollout"
    ) -> None:
        logger.info(
            "[%s] Atomic Hot-Reload completed -> Model v%d (%d classes) in %.3f ms (%s)",
            self.client_id,
            version,
            len(class_names),
            swap_ms,
            source,
        )
        with self._train_lock:
            self._model_updates.insert(
                0,
                {
                    "version": int(version),
                    "class_names": list(class_names),
                    "swap_ms": round(float(swap_ms), 3),
                    "source": source,
                    "timestamp": utc_now_iso(),
                },
            )
            del self._model_updates[10:]
            for sess in self._train_sessions:
                if sess.get("version_to") == int(version) and sess.get("status") != "UPDATED":
                    sess["status"] = "UPDATED"
                    sess["updated_at"] = utc_now_iso()
        self._broadcast_from_thread(
            {
                "type": "model_reloaded",
                "version": version,
                "class_names": class_names,
                "swap_ms": round(swap_ms, 3),
                "timestamp": utc_now_iso(),
            }
        )

    def _on_train_progress(self, evt: Dict[str, Any]) -> None:
        """Collect per-epoch local training metrics emitted by the Flower client thread."""
        ev = evt.get("event")
        mode = str(evt.get("mode") or "fcil")
        version_to = int(evt.get("version_to") or 0)
        with self._train_lock:
            sess = self._train_sessions[0] if self._train_sessions else None
            same = (
                sess is not None
                and sess.get("mode") == mode
                and sess.get("version_to") == version_to
                and sess.get("status") in ("TRAINING", "WAITING_SERVER")
            )
            if ev == "round_start":
                if not same or int(evt.get("server_round") or 0) <= 1:
                    # A previous session still waiting for the Cloud never got published
                    if sess is not None and sess.get("status") in ("TRAINING", "WAITING_SERVER"):
                        sess["status"] = "NOT_PUBLISHED"
                    sess = {
                        "mode": mode,
                        "version_from": int(evt.get("version_from") or 0),
                        "version_to": version_to,
                        "target_class": evt.get("target_class"),
                        "incident_id": evt.get("incident_id") or None,
                        "class_names": list(evt.get("class_names") or []),
                        "role": evt.get("role") or "peer",
                        "total_rounds": int(evt.get("total_rounds") or 0),
                        "local_epochs": int(evt.get("local_epochs") or 0),
                        "status": "TRAINING",
                        "started_at": utc_now_iso(),
                        "updated_at": None,
                        "rows": [],
                    }
                    self._train_sessions.insert(0, sess)
                    del self._train_sessions[5:]
                else:
                    sess["status"] = "TRAINING"
                    if evt.get("role") == "victim":
                        sess["role"] = "victim"
                sess["current_round"] = int(evt.get("server_round") or 0)
            elif ev == "epoch" and same:
                rows = sess["rows"]
                rows.append(
                    {
                        "step": len(rows) + 1,
                        "round": int(evt.get("server_round") or 0),
                        "epoch": int(evt.get("epoch") or 0),
                        "loss": evt.get("loss"),
                        "train_acc": evt.get("train_acc"),
                        "test_acc": evt.get("test_acc"),
                        "new_cls_acc": evt.get("new_cls_acc"),
                        "samples": evt.get("samples"),
                        "timestamp": utc_now_iso(),
                    }
                )
            elif ev == "round_done" and same:
                total = int(sess.get("total_rounds") or 0)
                if total and int(evt.get("server_round") or 0) >= total:
                    # Local work finished; waiting for Cloud FedAvg + Validation Gate + rollout
                    sess["status"] = "WAITING_SERVER"
            payload_sess = dict(sess) if sess else None
        if payload_sess is not None:
            self._broadcast_from_thread({"type": "train_progress", "session": payload_sess})

    def get_local_training_snapshot(self) -> Dict[str, Any]:
        with self._train_lock:
            sessions = [dict(s, rows=list(s.get("rows") or [])) for s in self._train_sessions[:3]]
            updates = [dict(u) for u in self._model_updates[:6]]
        return {
            "active": bool(sessions and sessions[0].get("status") == "TRAINING"),
            "sessions": sessions,
            "model_updates": updates,
        }

    def _broadcast_from_thread(self, payload: Dict[str, Any]) -> None:
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast_ui(payload), self._loop)

    async def broadcast_ui(self, payload: Dict[str, Any]) -> None:
        dead: List[WebSocket] = []
        txt = json.dumps(payload)
        for ws in list(self._ui_sockets):
            try:
                await ws.send_text(txt)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ui_sockets.discard(ws)

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        bound = await self.gateway.start()
        self.gateway_port = bound
        if self.enable_scapy:
            self.scapy_sniffer = OptionalScapySniffer(
                client_id=self.client_id,
                gateway_ip=self.gateway.gateway_ip,
                gateway_port=self.gateway_port,
                flow_callback=self.flow_extractor.add_flow,
                iface=self.scapy_iface,
            )
            self.scapy_sniffer.start()
        self.defense_worker.start()
        if self.enable_flower:
            self.flower_worker.start()

        self._bg_tasks = [
            asyncio.create_task(self._register_and_heartbeat_loop()),
            asyncio.create_task(self._server_management_ws_loop()),
            asyncio.create_task(self._ui_telemetry_push_loop()),
        ]
        logger.info(
            "[%s] Edge Client started (%s) | UI :%d | IoT Gateway :%d",
            self.client_id,
            self.domain,
            self.ui_port,
            self.gateway_port,
        )

    async def stop(self) -> None:
        for t in self._bg_tasks:
            t.cancel()
        self._bg_tasks.clear()
        self.defense_worker.stop()
        self.flower_worker.stop()
        if self.scapy_sniffer is not None:
            self.scapy_sniffer.stop()
        await self.gateway.stop()

    def get_state_snapshot(self) -> Dict[str, Any]:
        snap = self.model_store.get_snapshot()
        return {
            "client_id": self.client_id,
            "domain": self.domain,
            "display_name": self.display_name,
            "status": self.health_monitor.status.value,
            "ui_port": self.ui_port,
            "gateway_port": self.gateway_port,
            "model_version": snap.version,
            "class_names": list(snap.class_names),
            "model_sha256": snap.sha256[:16],
            "local_graph_count": len(self.graph_store.graphs),
            "local_train_count": len(self.graph_store.train_graphs),
            "local_test_count": len(self.graph_store.test_graphs),
            "local_storage_path": str(self.graph_store.graphs_path),
            "flower_connected": self.flower_worker.connected,
            "scapy_sniffer_active": bool(self.scapy_sniffer and self.scapy_sniffer.active),
            "scapy_status": self.scapy_sniffer.status_message if self.scapy_sniffer else "disabled",
            "mitigation_mode": self.gateway.mitigation_mode,
            "telemetry": self.gateway.get_telemetry(
                client_status=self.health_monitor.status.value
            ).model_dump(),
            "recent_detections": self.defense_worker.get_recent_detections()[:30],
            "latest_subgraph": self.defense_worker.get_latest_subgraph(),
            "local_training": self.get_local_training_snapshot(),
            "timestamp": utc_now_iso(),
        }

    # --- Provisioning & Management Commands ---

    async def load_provisioned_graphs_from_server(self) -> Dict[str, Any]:
        """Download assigned graph bundle from Server, verify SHA-256, store locally, and register prototypes."""
        async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
            manifest_resp = await client.get(f"{self.server_http_url}/api/provisioning/manifest")
            manifest_resp.raise_for_status()
            manifest = manifest_resp.json()

            client_meta = manifest.get("clients", {}).get(self.client_id)
            if not client_meta:
                raise RuntimeError(f"Manifest has no graph bundle for {self.client_id}")

            bundle_resp = await client.get(
                f"{self.server_http_url}/api/provisioning/graphs/{self.client_id}"
            )
            bundle_resp.raise_for_status()

            scaler_meta = {
                "scaler_mean": client_meta.get("scaler_mean"),
                "scaler_scale": client_meta.get("scaler_scale"),
                "proto_mapping": manifest.get("proto_mapping"),
                "reference_scaler": manifest.get("reference_scaler"),
            }
            info = self.graph_store.save_provisioned_bytes(
                raw_bytes=bundle_resp.content,
                expected_sha256=client_meta.get("sha256"),
                scaler_meta=scaler_meta,
            )
            self._apply_scaler_meta(scaler_meta)

            # Compute Local Base Prototypes (128-dim GAT + 10-dim behavioral) & register with Server
            snap = self.model_store.get_snapshot()
            local_proto = await asyncio.to_thread(
                self.graph_store.compute_local_prototypes,
                snap.model,
                list(snap.class_names),
                snap.version,
                self.model_store.device,
            )
            self.model_store.update_prototypes(local_proto)

            reg_resp = await client.post(
                f"{self.server_http_url}/api/clients/{self.client_id}/prototypes",
                json=local_proto.model_dump(),
            )
            if reg_resp.status_code == 200:
                merged = reg_resp.json().get("global_prototypes")
                if merged:
                    self.model_store.update_prototypes(merged)

            await self.broadcast_ui({"type": "graphs_provisioned", "info": info})
            return info

    def _get_sync_lock(self) -> asyncio.Lock:
        if self._model_sync_lock is None:
            self._model_sync_lock = asyncio.Lock()
        return self._model_sync_lock

    async def apply_http_model_sync(self, version: int, source: str = "ws_http_sync") -> Dict[str, Any]:
        """Download versioned model checkpoint from Server, hot-reload <1ms, and run local FedEval."""
        async with self._get_sync_lock():
            async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
                resp = await client.get(f"{self.server_http_url}/api/models/{version}/download")
                resp.raise_for_status()
                tmp_path = self.graph_store.root / f"model_v{version}.pth"
                tmp_path.write_bytes(resp.content)

            t0 = time.perf_counter()
            snap = self.model_store.load_from_checkpoint(tmp_path)
            swap_ms = (time.perf_counter() - t0) * 1000.0
        self._on_flower_model_updated(snap.version, list(snap.class_names), swap_ms, source=source)

        # Evaluate strictly locally on edge test graphs (0 B raw traffic exported!)
        fedeval = await asyncio.to_thread(self._local_evaluate_current_model)
        return {
            "client_id": self.client_id,
            "domain": self.domain,
            "version": snap.version,
            "class_names": list(snap.class_names),
            "swap_ms": round(swap_ms, 3),
            "fedeval": fedeval,
        }

    def _local_evaluate_current_model(self) -> Dict[str, Any]:
        if not self.graph_store.has_data():
            return {"accuracy": 0.0, "macro_f1": 0.0, "num_graphs": 0}
        snap = self.model_store.get_snapshot()
        weights = snap.model.get_numpy_weights()
        loss, n_eval, metrics = self.flower_client.evaluate(
            weights,
            {
                "apply_update": False,
                "version": snap.version,
                "class_names_json": json.dumps(list(snap.class_names)),
            },
        )
        return {
            "loss": loss,
            "accuracy": metrics.get("accuracy", 0.0),
            "macro_f1": metrics.get("macro_f1", 0.0),
            "num_graphs": n_eval,
        }

    @staticmethod
    def _class_probability(model: torch.nn.Module, g: Data, cls_id: int) -> float:
        """Softmax probability the model assigns to `cls_id` for a single graph."""
        model.eval()
        with torch.no_grad():
            b_vec = torch.zeros(g.num_nodes, dtype=torch.long, device=g.x.device)
            logits = model(g.x, g.edge_index, edge_attr=g.edge_attr, batch=b_vec)
            return float(torch.softmax(logits, dim=-1)[0, cls_id].item())

    def run_edge_xai_benchmark(
        self, samples: int = 12, edge_threads: int = 1, gnn_epochs: int = 120
    ) -> Dict[str, Any]:
        """Execute M10 XAI evaluation of the 2 method families on local UNSW Test graphs:
        - GNNExplainer (Dual-Objective Sufficiency+Necessity with full BotnetGAT edge masking)
        - Pure_Attention_Rollout (100% GATv2 attention rollout ablation baseline)
        - Hybrid_Rollout (35% GATv2 attention + 65% UNSW Normal baseline distance) = live Edge explainer
        """
        if not self.graph_store.has_data():
            raise RuntimeError(f"Client {self.client_id} has no local graphs provisioned.")

        snap = self.model_store.get_snapshot()
        selected = self.graph_store.sample_known_attack_test_graphs(
            snap.model, max_samples=samples, device="cpu"
        )
        if not selected:
            raise RuntimeError(f"No known attack test graphs available on {self.client_id}")

        methods_order = (
            "GNNExplainer",
            "Pure_Attention_Rollout",
            "Hybrid_Rollout",
        )
        results: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods_order}
        best_by_cls: Dict[int, Tuple[float, Dict[str, Any]]] = {}
        cls_order: List[int] = []
        serialized_for_cloud: List[Dict[str, Any]] = []

        for idx, (true_cls, cname, g) in enumerate(selected):
            method_outputs: Dict[str, Tuple[torch.Tensor, float, Dict[str, Any]]] = {}
            for m_name in methods_order:
                scores, lat_ms = benchmark_xai_with_threads(
                    snap.model,
                    g,
                    method=m_name,
                    num_threads=edge_threads,
                    gnn_epochs=gnn_epochs,
                    target_cls=true_cls,
                )
                m_metrics = eval_subgraph_metrics(snap.model, g, scores, target_cls=true_cls)
                results[m_name].append(
                    {
                        "fidelity_plus": float(m_metrics["fidelity_plus"] or 0.0),
                        "fidelity_minus": float(m_metrics["fidelity_minus"] or 0.0),
                        "sparsity": float(m_metrics["sparsity"] or 0.0),
                        "hit_rate": float(m_metrics["hit_rate"] or 0.0),
                        "latency_ms": float(lat_ms),
                    }
                )
                method_outputs[m_name] = (scores, lat_ms, m_metrics)

            # Capture the highest-fidelity anonymized representative subgraph for EACH attack class (1 per class)
            rep_scores, rep_lat, rep_metrics = method_outputs["Hybrid_Rollout"]
            rep_quality = float(rep_metrics["fidelity_plus"] or 0.0) - abs(
                float(rep_metrics["fidelity_minus"] or 0.0)
            )
            if true_cls not in best_by_cls:
                cls_order.append(true_cls)
            if true_cls not in best_by_cls or rep_quality > best_by_cls[true_cls][0]:
                rep_conf = self._class_probability(snap.model, g, true_cls)
                anon_sub = self.anonymizer.anonymize_subgraph_view(
                    g,
                    rep_scores,
                    rep_metrics,
                    method="Hybrid_Rollout",
                    latency_ms=rep_lat,
                    predicted_class=cname,
                    confidence=rep_conf,
                    domain=self.domain,
                    include_local_masked_ip=False,
                    scaler_mean=self.flow_extractor.scaler_mean,
                    scaler_scale=self.flow_extractor.scaler_scale,
                )
                best_by_cls[true_cls] = (
                    rep_quality,
                    {
                        "category": cname,
                        "class_id": true_cls,
                        "confidence": round(rep_conf, 4),
                        "subgraph": anon_sub.model_dump(),
                    },
                )

            # Strictly anonymized numeric tensor (no raw IPs!) of the SAME graph, uploaded to the
            # Cloud so Edge and Cloud latencies are averaged over identical inputs.
            ser = self.anonymizer.serialize_pruned_graph(
                g, original_edge_count=g.num_edges, add_dp_noise=False
            )
            serialized_for_cloud.append(
                {"class_id": true_cls, "category": cname, "graph": ser.model_dump()}
            )

        representative_subgraphs: List[Dict[str, Any]] = [
            best_by_cls[c][1] for c in cls_order
        ]

        summary: Dict[str, Dict[str, float]] = {}
        for method_name, rows in results.items():
            summary[method_name] = {
                "samples": len(rows),
                "fidelity_plus": round(float(np.mean([r["fidelity_plus"] for r in rows])), 4),
                "fidelity_minus": round(float(np.mean([r["fidelity_minus"] for r in rows])), 4),
                "sparsity": round(float(np.mean([r["sparsity"] for r in rows])), 2),
                "hit_rate": round(float(np.mean([r["hit_rate"] for r in rows])), 2),
                "edge_latency_ms": round(float(np.mean([r["latency_ms"] for r in rows])), 2),
            }

        # Benchmark samples are stored UNSW test graphs, not live traffic: they must never appear in
        # the live Edge XAI panel (which only shows DefenseWorker detections). The Cloud keeps them
        # tagged source_kind="BENCHMARK" on its /xai page.

        result: Dict[str, Any] = {
            "client_id": self.client_id,
            "domain": self.domain,
            "edge_threads": edge_threads,
            "summary": summary,
            "representative_subgraphs": representative_subgraphs,
        }
        try:
            result["cloud_measurements"] = self._measure_cloud_round_trips(
                serialized_for_cloud, methods_order, gnn_epochs
            )
        except Exception as exc:
            logger.warning("Edge -> Cloud round-trip measurement failed on %s: %s", self.client_id, exc)
            result["cloud_measurements"] = {}
            result["cloud_measurement_error"] = str(exc)
        return result

    def _measure_cloud_round_trips(
        self,
        cloud_samples: List[Dict[str, Any]],
        methods: Tuple[str, ...],
        gnn_epochs: int,
    ) -> Dict[str, Dict[str, float]]:
        """Measure the real Edge -> Cloud explanation round trip for every graph and method.

        For each request the Edge times the full HTTP round trip (JSON serialization, upload over
        the actual network to the Cloud server, Cloud deserialization + XAI compute, reply).
        The Cloud reports its own compute time, so:
            network_overhead_ms = cloud_e2e_ms - cloud_compute_ms
        covers serialization + transport + HTTP stack, all measured rather than modeled.
        Running the Edge on a different machine than the Cloud therefore yields real LAN/WAN cost.
        """
        url = f"{self.server_http_url}/api/benchmark/cloud-explain"
        per_method: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
        if not cloud_samples:
            return {}

        with httpx.Client(timeout=300.0, trust_env=False) as client:
            # Untimed warm-up: opens the keep-alive TCP connection and lets the Cloud load the
            # current global model once, matching a long-running Edge with a persistent uplink.
            warm = client.post(
                url,
                json={
                    "graph": cloud_samples[0]["graph"],
                    "method": "Hybrid_Rollout",
                    "target_cls": cloud_samples[0]["class_id"],
                    "gnn_epochs": gnn_epochs,
                },
            )
            warm.raise_for_status()

            for item in cloud_samples:
                for m_name in methods:
                    body = {
                        "graph": item["graph"],
                        "method": m_name,
                        "target_cls": item["class_id"],
                        "gnn_epochs": gnn_epochs,
                    }
                    t0 = time.perf_counter()
                    resp = client.post(url, json=body)
                    e2e_ms = (time.perf_counter() - t0) * 1000.0
                    resp.raise_for_status()
                    data = resp.json()
                    compute_ms = float(data["cloud_compute_ms"])
                    per_method[m_name].append(
                        {
                            "e2e_ms": e2e_ms,
                            "compute_ms": compute_ms,
                            "server_ms": float(data.get("server_processing_ms", compute_ms)),
                            "upload_bytes": float(len(resp.request.content)),
                        }
                    )

        out: Dict[str, Dict[str, float]] = {}
        for m_name, rows in per_method.items():
            if not rows:
                continue
            out[m_name] = {
                "samples": len(rows),
                "cloud_compute_ms": round(float(np.mean([r["compute_ms"] for r in rows])), 3),
                "cloud_e2e_ms": round(float(np.mean([r["e2e_ms"] for r in rows])), 3),
                "network_overhead_ms": round(
                    float(np.mean([max(0.0, r["e2e_ms"] - r["compute_ms"]) for r in rows])), 3
                ),
                "server_processing_ms": round(float(np.mean([r["server_ms"] for r in rows])), 3),
                "upload_bytes": round(float(np.mean([r["upload_bytes"] for r in rows])), 1),
            }
        return out

    async def unblock_mitigations(self, target: Optional[str] = None) -> Dict[str, Any]:
        """Unblock one IP (raw or masked) or clear entire local Active Mitigation Blocklist."""
        res = self.gateway.remove_mitigation(target)
        # Flush buffered flows so residual packets do not immediately re-trigger block after unblock
        self.flow_extractor.clear()
        snap = self.get_state_snapshot()
        await self.broadcast_ui({"type": "state", "data": snap})
        return {**res, "telemetry": snap["telemetry"]}

    async def recover_client(self, target_version: Optional[int] = None) -> Dict[str, Any]:
        """Cleanly restore gateway service, return to HEALTHY, and sync to latest global model."""
        self.health_monitor.set_status(ClientStatus.RECOVERING)
        self.gateway.reset_service_health(keep_mitigations=False)
        self.flow_extractor.clear()
        self.defense_worker.clear_ood_buffer()

        sync_info: Dict[str, Any] = {}
        if target_version and target_version >= 1:
            try:
                sync_info = await self.apply_http_model_sync(target_version, source="recover_sync")
            except Exception as exc:
                logger.warning("[%s] Recover sync warning: %s", self.client_id, exc)

        self.health_monitor.set_status(ClientStatus.HEALTHY)
        await self.broadcast_ui({"type": "recovered", "version": self.model_store.version})
        return {
            "client_id": self.client_id,
            "status": self.health_monitor.status.value,
            "model_version": self.model_store.version,
            "sync": sync_info,
        }

    async def reset_to_base(self) -> Dict[str, Any]:
        """Reset client back to Base 4-Class v1 and HEALTHY state."""
        self.gateway.reset_service_health(keep_mitigations=False)
        self.flow_extractor.clear()
        self.defense_worker.clear_ood_buffer()
        self.graph_store.clear_fcil_stores()
        self.health_monitor.set_status(ClientStatus.HEALTHY)
        if self.base_model_path.exists():
            self.model_store.load_from_checkpoint(self.base_model_path)
            if self.graph_store.has_data():
                snap = self.model_store.get_snapshot()
                proto = await asyncio.to_thread(
                    self.graph_store.compute_local_prototypes,
                    snap.model,
                    list(BASE_CLASS_NAMES),
                    1,
                    self.model_store.device,
                )
                self.model_store.update_prototypes(proto)
        await self.broadcast_ui({"type": "reset", "version": 1})
        return {"client_id": self.client_id, "status": "HEALTHY", "model_version": 1}

    # --- Server Background Communication Loops ---

    async def _register_and_heartbeat_loop(self) -> None:
        registered = False
        while True:
            try:
                async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
                    if not registered:
                        reg = ClientRegistrationPayload(
                            client_id=self.client_id,
                            domain=self.domain,
                            display_name=self.display_name,
                            ui_port=self.ui_port,
                            gateway_port=self.gateway_port,
                            model_version=self.model_store.version,
                            class_names=self.model_store.class_names,
                            local_graph_count=len(self.graph_store.graphs),
                            status=self.health_monitor.status,
                        )
                        r = await client.post(
                            f"{self.server_http_url}/api/clients/register",
                            json=reg.model_dump(),
                        )
                        if r.status_code == 200:
                            registered = True
                            # Sync latest global prototypes if Server already has them
                            g_proto = r.json().get("global_prototypes")
                            if g_proto:
                                self.model_store.update_prototypes(g_proto)

                    hb = ClientHeartbeatPayload(
                        client_id=self.client_id,
                        status=self.health_monitor.status,
                        model_version=self.model_store.version,
                        class_names=self.model_store.class_names,
                        local_graph_count=len(self.graph_store.graphs),
                        flower_connected=self.flower_worker.connected,
                        telemetry=self.gateway.get_telemetry(
                            client_status=self.health_monitor.status.value
                        ),
                    )
                    hb_resp = await client.post(
                        f"{self.server_http_url}/api/clients/{self.client_id}/heartbeat",
                        json=hb.model_dump(),
                    )
                    if hb_resp.status_code == 200:
                        self._maybe_auto_sync(hb_resp.json())
            except Exception:
                registered = False
            await asyncio.sleep(1.0)

    def _maybe_auto_sync(self, hb_reply: Dict[str, Any]) -> None:
        """A HEALTHY client that is behind the newest published global version pulls it by itself.

        Isolated / recovering clients never auto-update (they wait for `socctl recover`), and the
        client waits while the Cloud is still running a training/rollout session.
        """
        try:
            latest = int(hb_reply.get("latest_model_version") or 0)
        except (TypeError, ValueError):
            return
        if latest <= int(self.model_store.version) or not hb_reply.get("sync_allowed", True):
            return
        if not self.health_monitor.is_healthy() or self._get_sync_lock().locked():
            return
        now = time.time()
        if now - self._last_auto_sync_attempt < 5.0:
            return
        self._last_auto_sync_attempt = now

        async def _run() -> None:
            try:
                info = await self.apply_http_model_sync(latest, source="auto_sync")
                logger.info("[%s] Auto-synced to newest global Model v%d", self.client_id, latest)
                await self.broadcast_ui({"type": "auto_synced", "data": info})
            except Exception as exc:
                logger.warning("[%s] Auto-sync to v%d failed: %s", self.client_id, latest, exc)

        self._bg_tasks = [t for t in self._bg_tasks if not t.done()]
        self._bg_tasks.append(asyncio.create_task(_run()))

    async def _server_management_ws_loop(self) -> None:
        """Listen to Cloud Server control channel for provisioning, prototypes, sync, recover, reset."""
        while True:
            try:
                async with websockets.connect(self.server_ws_url, ping_interval=20, proxy=None) as ws:
                    logger.info("[%s] Connected to Server management WS", self.client_id)
                    async for raw_msg in ws:
                        msg = json.loads(raw_msg)
                        cmd = msg.get("command")
                        req_id = msg.get("req_id")
                        reply: Dict[str, Any] = {"req_id": req_id, "client_id": self.client_id, "ok": True}
                        try:
                            if cmd == "load_provisioned_graphs":
                                reply["data"] = await self.load_provisioned_graphs_from_server()
                            elif cmd == "sync_prototypes":
                                proto = msg.get("prototypes")
                                fams = msg.get("mitigation_families")
                                if proto:
                                    self.model_store.update_prototypes(proto, mitigation_families=fams)
                                reply["data"] = {"synced": True}
                            elif cmd == "apply_model_update":
                                ver = int(msg.get("version", 1))
                                reply["data"] = await self.apply_http_model_sync(ver)
                            elif cmd == "recover":
                                ver = msg.get("target_version")
                                reply["data"] = await self.recover_client(
                                    int(ver) if ver is not None else None
                                )
                            elif cmd == "unblock_mitigation":
                                reply["data"] = await self.unblock_mitigations(msg.get("target"))
                            elif cmd == "reset":
                                reply["data"] = await self.reset_to_base()
                            elif cmd == "benchmark_xai":
                                samples = int(msg.get("samples", 12))
                                threads = int(msg.get("edge_threads", 1))
                                gnn_epochs = int(msg.get("gnn_epochs", 120))
                                reply["data"] = await asyncio.to_thread(
                                    self.run_edge_xai_benchmark, samples, threads, gnn_epochs
                                )
                            else:
                                reply["ok"] = False
                                reply["error"] = f"Unknown command: {cmd}"
                        except Exception as exc:
                            reply["ok"] = False
                            reply["error"] = str(exc)
                        await ws.send(json.dumps(reply))
            except Exception:
                await asyncio.sleep(2.0)

    async def _ui_telemetry_push_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            if self._ui_sockets:
                await self.broadcast_ui({"type": "state", "data": self.get_state_snapshot()})


def create_edge_app(runtime: EdgeClientRuntime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    app = FastAPI(
        title=f"TNver5 Edge Client ({runtime.client_id} - {runtime.domain})",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    @app.middleware("http")
    async def disable_edge_static_cache(request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

    if EDGE_STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(EDGE_STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        html_path = EDGE_STATIC_DIR / "index.html"
        if html_path.exists():
            return FileResponse(str(html_path))
        return {"service": "TNver5 Edge Client Read-Only UI", "client_id": runtime.client_id}

    @app.get("/api/state")
    async def api_state():
        return runtime.get_state_snapshot()

    @app.post("/api/mitigation/unblock")
    async def api_unblock_mitigation(req: UnblockMitigationRequest):
        return await runtime.unblock_mitigations(req.target)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        runtime._ui_sockets.add(ws)
        try:
            await ws.send_text(json.dumps({"type": "state", "data": runtime.get_state_snapshot()}))
            while True:
                # Read-only UI WebSocket: ignore incoming commands
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            runtime._ui_sockets.discard(ws)

    # Internal management HTTP endpoints (called by Cloud Server if WS unavailable)
    @app.post("/api/internal/benchmark-xai")
    async def internal_benchmark(req: EdgeBenchmarkRequest):
        try:
            return await asyncio.to_thread(
                runtime.run_edge_xai_benchmark, req.samples, req.edge_threads, req.gnn_epochs
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="TNver5 Edge Client Node")
    parser.add_argument("--client-id", default="client1", choices=list(CLIENT_CONFIGS.keys()))
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=SERVER_PORT)
    parser.add_argument("--flower-port", type=int, default=FLOWER_PORT)
    parser.add_argument("--ui-port", type=int, default=None)
    parser.add_argument("--gateway-port", type=int, default=None)
    parser.add_argument("--mitigation-mode", default=MITIGATION_MODE, choices=["surgical", "strict_ip_drop"])
    parser.add_argument(
        "--enable-scapy",
        action="store_true",
        default=ENABLE_SCAPY_SNIFFER,
        help="Enable optional Scapy L3/L4 SYN sniffer (requires Admin + Npcap on Windows)",
    )
    parser.add_argument("--scapy-iface", default=None, help="Optional network interface for Scapy sniffer")
    args = parser.parse_args()

    runtime = EdgeClientRuntime(
        client_id=args.client_id,
        server_host=args.server_host,
        server_port=args.server_port,
        flower_port=args.flower_port,
        ui_port=args.ui_port,
        gateway_port=args.gateway_port,
        mitigation_mode=args.mitigation_mode,
        enable_scapy=args.enable_scapy,
        scapy_iface=args.scapy_iface,
    )
    app = create_edge_app(runtime)
    uvicorn.run(app, host="0.0.0.0", port=runtime.ui_port, log_level="info")


if __name__ == "__main__":
    main()
