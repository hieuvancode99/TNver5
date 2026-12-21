"""3-Client State Machine (HEALTHY / AFFECTED_ISOLATED / RECOVERING) synced with PostgreSQL."""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import desc, select

from server.database import DatabaseManager
from server.db_models import ClientRecord, PrivacyAuditRecord, XAISubgraphRecord
from shared.config import BASE_CLASS_NAMES, CLIENT_CONFIGS
from shared.ood_engine import DualSpaceOODEngine
from shared.schemas import (
    ClientHeartbeatPayload,
    ClientRegistrationPayload,
    ClientStatus,
    GatewayTelemetry,
    PrototypeBankPayload,
    utc_now_iso,
)


class ClientRegistry:
    """Tracks client1 (smart_home), client2 (smart_factory), client3 (smart_hospital)."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self._lock = threading.RLock()
        self._clients: Dict[str, Dict[str, Any]] = {}
        self._client_prototypes: Dict[str, PrototypeBankPayload] = {}
        self._global_prototypes: Optional[PrototypeBankPayload] = None
        self._latest_domain_subgraphs: Dict[str, Dict[str, Any]] = {}
        self._seed_default_clients()
        self._hydrate_latest_domain_subgraphs()

    def _hydrate_latest_domain_subgraphs(self) -> None:
        """Restore latest per-domain XAI subgraphs from DB so /xai survives Server restarts."""
        with self.db.session() as s:
            rows = s.scalars(
                select(XAISubgraphRecord).order_by(desc(XAISubgraphRecord.id)).limit(120)
            ).all()
        latest_any: Dict[str, Dict[str, Any]] = {}
        latest_live: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            entry = {
                "client_id": r.client_id,
                "domain": r.domain,
                "source_kind": r.source_kind,
                "predicted_class": r.predicted_class,
                "subgraph": r.subgraph_json,
                "timestamp": r.created_at.isoformat() if r.created_at else utc_now_iso(),
            }
            if r.client_id not in latest_any:
                latest_any[r.client_id] = entry
            if r.source_kind in ("INCIDENT", "LIVE") and r.client_id not in latest_live:
                latest_live[r.client_id] = entry
        with self._lock:
            for cid in latest_any:
                self._latest_domain_subgraphs[cid] = latest_live.get(cid) or latest_any[cid]

    def _seed_default_clients(self) -> None:
        with self.db.session() as s:
            for cid, cfg in CLIENT_CONFIGS.items():
                rec = s.get(ClientRecord, cid)
                if rec is None:
                    rec = ClientRecord(
                        client_id=cid,
                        domain=str(cfg["domain"]),
                        display_name=str(cfg["display_name"]),
                        ui_port=int(cfg["ui_port"]),
                        gateway_port=int(cfg["gateway_port"]),
                        status=ClientStatus.HEALTHY.value,
                        model_version=1,
                        class_names=list(BASE_CLASS_NAMES),
                        local_graph_count=0,
                        flower_connected=False,
                        latest_telemetry=GatewayTelemetry().model_dump(),
                        fedeval_metrics={},
                    )
                    s.add(rec)
                self._clients[cid] = self._record_to_dict(rec)

    @staticmethod
    def _record_to_dict(rec: ClientRecord) -> Dict[str, Any]:
        return {
            "client_id": rec.client_id,
            "domain": rec.domain,
            "display_name": rec.display_name,
            "ui_port": rec.ui_port,
            "gateway_port": rec.gateway_port,
            "status": rec.status,
            "model_version": rec.model_version,
            "class_names": list(rec.class_names or BASE_CLASS_NAMES),
            "local_graph_count": rec.local_graph_count,
            "flower_connected": rec.flower_connected,
            "telemetry": dict(rec.latest_telemetry or GatewayTelemetry().model_dump()),
            "fedeval_metrics": dict(rec.fedeval_metrics or {}),
            "last_seen_at": rec.last_seen_at.isoformat() if rec.last_seen_at else utc_now_iso(),
        }

    def register_client(self, payload: ClientRegistrationPayload) -> Dict[str, Any]:
        with self._lock, self.db.session() as s:
            rec = s.get(ClientRecord, payload.client_id)
            if rec is None:
                rec = ClientRecord(
                    client_id=payload.client_id,
                    domain=payload.domain,
                    display_name=payload.display_name,
                    ui_port=payload.ui_port,
                    gateway_port=payload.gateway_port,
                )
                s.add(rec)
            rec.domain = payload.domain
            rec.display_name = payload.display_name
            rec.ui_port = payload.ui_port
            rec.gateway_port = payload.gateway_port
            rec.status = payload.status.value
            rec.model_version = payload.model_version
            rec.class_names = list(payload.class_names or BASE_CLASS_NAMES)
            rec.local_graph_count = payload.local_graph_count
            rec.last_seen_at = datetime.now(timezone.utc)
            s.flush()
            self._clients[payload.client_id] = self._record_to_dict(rec)
            return self._clients[payload.client_id]

    def update_heartbeat(self, payload: ClientHeartbeatPayload) -> Dict[str, Any]:
        with self._lock, self.db.session() as s:
            rec = s.get(ClientRecord, payload.client_id)
            if rec is None:
                cfg = CLIENT_CONFIGS.get(payload.client_id, CLIENT_CONFIGS["client1"])
                rec = ClientRecord(
                    client_id=payload.client_id,
                    domain=str(cfg["domain"]),
                    display_name=str(cfg["display_name"]),
                    ui_port=int(cfg["ui_port"]),
                    gateway_port=int(cfg["gateway_port"]),
                )
                s.add(rec)
            # Preserve Server-side AFFECTED_ISOLATED lock unless client explicitly recovered
            if rec.status == ClientStatus.AFFECTED_ISOLATED.value and payload.status == ClientStatus.HEALTHY:
                pass
            else:
                rec.status = payload.status.value
            rec.model_version = payload.model_version
            rec.class_names = list(payload.class_names or BASE_CLASS_NAMES)
            rec.local_graph_count = payload.local_graph_count
            rec.flower_connected = payload.flower_connected
            rec.latest_telemetry = payload.telemetry.model_dump()
            rec.last_seen_at = datetime.now(timezone.utc)
            s.flush()
            self._clients[payload.client_id] = self._record_to_dict(rec)
            return self._clients[payload.client_id]

    def set_status(self, client_id: str, status: ClientStatus) -> Dict[str, Any]:
        with self._lock, self.db.session() as s:
            rec = s.get(ClientRecord, client_id)
            if rec is None:
                raise KeyError(f"Unknown client_id: {client_id}")
            rec.status = status.value
            rec.last_seen_at = datetime.now(timezone.utc)
            s.flush()
            self._clients[client_id] = self._record_to_dict(rec)
            return self._clients[client_id]

    def record_deploy_fedeval(
        self,
        client_id: str,
        model_version: int,
        class_names: List[str],
        fedeval_metrics: Dict[str, Any],
    ) -> Dict[str, Any]:
        with self._lock, self.db.session() as s:
            rec = s.get(ClientRecord, client_id)
            if rec is None:
                raise KeyError(f"Unknown client_id: {client_id}")
            rec.model_version = model_version
            rec.class_names = list(class_names)
            rec.fedeval_metrics = dict(fedeval_metrics)
            rec.last_seen_at = datetime.now(timezone.utc)
            s.flush()
            self._clients[client_id] = self._record_to_dict(rec)
            return self._clients[client_id]

    def register_client_prototypes(
        self, client_id: str, payload: PrototypeBankPayload
    ) -> PrototypeBankPayload:
        """Aggregate 128-dim + 10-dim class prototypes from Edge Clients (0 B raw data)."""
        with self._lock:
            self._client_prototypes[client_id] = payload
            merged = DualSpaceOODEngine.merge_payloads(list(self._client_prototypes.values()))
            self._global_prototypes = merged.to_payload()

        # Log 0-byte raw-data privacy audit entry for prototype registration
        domain = self.get_client(client_id).get("domain", "unknown")
        with self.db.session() as s:
            s.add(
                PrivacyAuditRecord(
                    client_id=client_id,
                    domain=domain,
                    transfer_type="PROTOTYPE_REGISTRATION",
                    edges_original=0,
                    edges_exported=0,
                    edges_pruned_pct=100.0,
                    dp_sigma=0.0,
                    raw_ips_leaked=0,
                    payload_bytes_leaked=0,
                    notes=f"Registered {len(payload.prototypes)} 128-dim class prototypes (0 B raw traffic)",
                )
            )
        return self._global_prototypes

    def set_global_prototypes(self, payload: PrototypeBankPayload) -> None:
        with self._lock:
            self._global_prototypes = payload

    def get_global_prototypes(self) -> Optional[PrototypeBankPayload]:
        with self._lock:
            return self._global_prototypes

    def record_domain_subgraph(
        self,
        client_id: str,
        domain: str,
        source_kind: str,
        predicted_class: str,
        subgraph_dict: Dict[str, Any],
    ) -> Dict[str, Any]:
        entry = {
            "client_id": client_id,
            "domain": domain,
            "source_kind": source_kind,
            "predicted_class": predicted_class,
            "subgraph": subgraph_dict,
            "timestamp": utc_now_iso(),
        }
        with self._lock:
            existing = self._latest_domain_subgraphs.get(client_id)
            if not (
                source_kind == "BENCHMARK"
                and existing is not None
                and existing.get("source_kind") in ("LIVE", "INCIDENT")
            ):
                self._latest_domain_subgraphs[client_id] = entry

        with self.db.session() as s:
            s.add(
                XAISubgraphRecord(
                    client_id=client_id,
                    domain=domain,
                    source_kind=source_kind,
                    predicted_class=predicted_class,
                    method=str(subgraph_dict.get("method", "Attention_Rollout")),
                    fidelity_plus=float(subgraph_dict.get("fidelity_plus", 0.0)),
                    fidelity_minus=float(subgraph_dict.get("fidelity_minus", 0.0)),
                    sparsity=float(subgraph_dict.get("sparsity", 0.0)),
                    hit_rate=subgraph_dict.get("hit_rate"),
                    latency_ms=float(subgraph_dict.get("latency_ms", 0.0)),
                    subgraph_json=subgraph_dict,
                )
            )
        return entry

    def get_latest_domain_subgraphs(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return dict(self._latest_domain_subgraphs)

    def get_client(self, client_id: str) -> Dict[str, Any]:
        with self._lock:
            if client_id not in self._clients:
                raise KeyError(f"Unknown client_id: {client_id}")
            return dict(self._clients[client_id])

    def list_clients(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(self._clients[k]) for k in sorted(self._clients.keys())]

    def get_healthy_client_ids(self) -> List[str]:
        with self._lock:
            return [
                cid
                for cid in sorted(self._clients.keys())
                if self._clients[cid]["status"] == ClientStatus.HEALTHY.value
            ]

    def get_isolated_client_ids(self) -> List[str]:
        with self._lock:
            return [
                cid
                for cid in sorted(self._clients.keys())
                if self._clients[cid]["status"] == ClientStatus.AFFECTED_ISOLATED.value
            ]

    def reset_all(self) -> None:
        with self._lock:
            self._client_prototypes.clear()
            self._global_prototypes = None
            self._latest_domain_subgraphs.clear()
            self._clients.clear()
        self._seed_default_clients()
