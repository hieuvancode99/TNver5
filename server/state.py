"""Central Cloud Monitoring Server State & Service Orchestrator.

The Cloud investigates incidents and assigns labels only. Model training runs 100% on the Edge
Clients (Flower Federated FCIL); the Cloud aggregates, validates and rolls out the new version.
"""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from sqlalchemy import desc, select

from data_pipeline.csv_to_graphs import load_dataset_manifest, prepare_data_pipeline
from server.client_registry import ClientRegistry
from server.database import DatabaseManager
from server.db_models import (
    AlertEventRecord,
    ClientRecord,
    FLRoundRecordModel,
    IncidentRecord,
    ModelVersionRecord,
    PrivacyAuditRecord,
    RetrainEpochRecord,
    RetrainRunRecord,
    XAIBenchmarkRecord,
    XAISubgraphRecord,
)
from server.fl_strategy import PersistentFlowerCoordinator
from server.incident_analyzer import IncidentAnalyzer
from server.retrainer import ServerRetrainer
from server.ws_manager import WebSocketManager
from shared.anonymizer import count_raw_ip_leaks, deserialize_graph
from shared.config import (
    BASE_CLASS_NAMES,
    BASE_MODEL_PATH,
    CLIENT_CONFIGS,
    FLOWER_HOST,
    FLOWER_PORT,
    MODELS_DIR,
    REPORTS_DIR,
    STAGED_GRAPHS_DIR,
)
from shared.gat_model import compute_file_sha256, load_model_checkpoint
from shared.schemas import (
    AlertTelemetryEvent,
    ClientDeployOutcome,
    ClientHeartbeatPayload,
    ClientStatus,
    DeployResult,
    FLRoundRecord,
    GatewayTelemetry,
    IncidentReportPayload,
    IncidentStatus,
    LabelIncidentRequest,
    PrototypeBankPayload,
    RCAReport,
    RetrainEpochMetric,
    RetrainRequest,
    RetrainResult,
    SerializedGraph,
    XAIBenchmarkRow,
    XAIBenchmarkSummary,
    utc_now_iso,
)
from shared.xai_engine import benchmark_xai_with_threads

logger = logging.getLogger("tnver5.server_state")


class ServerState:
    """Shared service layer backing all 9 modular routers, Web Console (/retrain), and SOC CLI."""

    def __init__(
        self,
        database_url: Optional[str] = None,
        models_dir: Optional[Path] = None,
        staged_dir: Optional[Path] = None,
        base_model_path: Optional[Path] = None,
        flower_host: str = FLOWER_HOST,
        flower_port: int = FLOWER_PORT,
        enable_flower: bool = True,
        allow_sqlite_fallback: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.staged_dir = Path(staged_dir or STAGED_GRAPHS_DIR)
        self.staged_dir.mkdir(parents=True, exist_ok=True)
        self.base_model_path = Path(base_model_path or BASE_MODEL_PATH)

        self.db = DatabaseManager(
            database_url=database_url, allow_sqlite_fallback=allow_sqlite_fallback
        )
        self.ws = WebSocketManager()
        self.registry = ClientRegistry(self.db)
        self.analyzer = IncidentAnalyzer(manifest=load_dataset_manifest(self.staged_dir))
        self.retrainer = ServerRetrainer(
            models_dir=self.models_dir,
            staged_dir=self.staged_dir,
            base_model_path=self.base_model_path,
        )
        self.enable_flower = enable_flower
        self.flower = PersistentFlowerCoordinator(
            registry=self.registry,
            host=flower_host,
            port=flower_port,
            models_dir=self.models_dir,
        )

        self._lock = threading.RLock()
        # Cloud-side XAI benchmark worker (serves real Edge -> Cloud HTTP explain requests).
        # torch.set_num_threads() is process-global, so cloud explain calls are serialized.
        self._cloud_bench_lock = threading.Lock()
        self._cloud_bench_model: Optional[Any] = None
        self._cloud_bench_key: Optional[tuple] = None
        self._active_mode: str = "MODE_1_NORMAL_FL"
        self._retrain_in_progress: bool = False
        self._live_retrain_progress: Optional[Dict[str, Any]] = None
        # Automatic pipeline triggered by labeling: Label (Cloud) -> Edge Clients train locally
        # (Flower FCIL) -> Validation Gate -> automatic rollout of the newest version.
        self._auto_train_job: Optional[Dict[str, Any]] = None

        self._ensure_base_model_version()

    def _ensure_base_model_version(self) -> None:
        with self.db.session() as s:
            v1 = s.get(ModelVersionRecord, 1)
            if v1 is None:
                sha = (
                    compute_file_sha256(self.base_model_path)
                    if self.base_model_path.exists()
                    else ""
                )
                s.add(
                    ModelVersionRecord(
                        version=1,
                        class_names=list(BASE_CLASS_NAMES),
                        checkpoint_path=str(self.base_model_path),
                        sha256=sha,
                        origin_source="BASE_4CLS_PRETRAINED",
                        mitigation_families={},
                        fedeval_results={},
                    )
                )

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self.ws.bind_loop(loop)
        if self.enable_flower:
            self.flower.start()

    def stop(self) -> None:
        if self.enable_flower:
            self.flower.stop()
        self.db.close()

    # --- Model Version Helpers ---

    def get_latest_model_version(self) -> ModelVersionRecord:
        with self.db.session() as s:
            rec = s.scalars(
                select(ModelVersionRecord).order_by(desc(ModelVersionRecord.version))
            ).first()
            if rec is None:
                self._ensure_base_model_version()
                rec = s.get(ModelVersionRecord, 1)
            assert rec is not None
            return rec

    def get_model_version(self, version: int) -> Optional[ModelVersionRecord]:
        with self.db.session() as s:
            return s.get(ModelVersionRecord, version)

    def list_model_versions(self) -> List[Dict[str, Any]]:
        with self.db.session() as s:
            rows = s.scalars(
                select(ModelVersionRecord).order_by(ModelVersionRecord.version)
            ).all()
            return [
                {
                    "version": r.version,
                    "class_names": list(r.class_names or []),
                    "checkpoint_path": r.checkpoint_path,
                    "sha256": r.sha256,
                    "origin_source": r.origin_source,
                    "mitigation_families": dict(r.mitigation_families or {}),
                    "fedeval_results": dict(r.fedeval_results or {}),
                    "created_at": r.created_at.isoformat() if r.created_at else "",
                }
                for r in rows
            ]

    # --- Dashboard Global Header & Overview Snapshot ---

    def get_overview_state(self) -> Dict[str, Any]:
        latest_mv = self.get_latest_model_version()
        clients = self.registry.list_clients()
        with self.db.session() as s:
            inc_count = len(s.scalars(select(IncidentRecord.incident_id)).all())
            open_inc = len(
                s.scalars(
                    select(IncidentRecord.incident_id).where(
                        IncidentRecord.status.in_(["OPEN", "ANALYZED", "LABELED"])
                    )
                ).all()
            )
            audit_rows = s.scalars(select(PrivacyAuditRecord)).all()
            total_raw_ip_leaks = sum(int(a.raw_ips_leaked) for a in audit_rows)
            total_payload_leaks = sum(int(a.payload_bytes_leaked) for a in audit_rows)
            pruned_vals = [
                float(a.edges_pruned_pct)
                for a in audit_rows
                if a.transfer_type == "SUBGRAPH_ONLY_INCIDENT"
            ]
            avg_pruned = round(float(np.mean(pruned_vals)), 2) if pruned_vals else 0.0

        manifest = load_dataset_manifest(self.staged_dir)
        return {
            "active_mode": self._active_mode,
            "db_backend": self.db.backend_name,
            "flower_running": self.flower.running,
            "flower_port": self.flower.port,
            "global_model_version": latest_mv.version,
            "global_class_names": list(latest_mv.class_names or BASE_CLASS_NAMES),
            "global_model_sha256": latest_mv.sha256[:16] if latest_mv.sha256 else "",
            "clients": clients,
            "connected_ws_clients": sorted(self.ws.edge_sockets.keys()),
            "total_incidents": inc_count,
            "open_incidents": open_inc,
            "retrain_in_progress": self._retrain_in_progress,
            "live_retrain_progress": self._live_retrain_progress,
            "auto_train_job": self._auto_train_job,
            "privacy_summary": {
                "total_transfers_audited": len(audit_rows),
                "total_raw_ips_leaked": total_raw_ip_leaks,
                "total_payload_bytes_leaked": total_payload_leaks,
                "avg_subgraph_pruned_pct": avg_pruned,
            },
            "data_prepared": manifest is not None,
            "timestamp": utc_now_iso(),
        }

    # --- Data Pipeline & Provisioning ---

    def run_prepare_data(
        self, csv_path: Optional[str] = None, num_clients: int = 3
    ) -> Dict[str, Any]:
        manifest = prepare_data_pipeline(
            csv_path=csv_path,
            num_clients=num_clients,
            output_dir=self.staged_dir,
            base_model_path=self.base_model_path,
        )
        self.analyzer.reload_manifest(manifest)
        self.ws.broadcast_from_thread("data_prepared", {"manifest": manifest})
        return manifest

    async def distribute_data_to_clients(self) -> Dict[str, Any]:
        manifest = load_dataset_manifest(self.staged_dir)
        if not manifest:
            raise RuntimeError("No staged graphs found. Run `socctl prepare-data` first.")

        results: Dict[str, Any] = {}
        for cid in sorted(CLIENT_CONFIGS.keys()):
            if not self.ws.is_edge_connected(cid):
                results[cid] = {"ok": False, "error": "Client not connected to Server WS"}
                continue
            try:
                res = await self.ws.send_edge_command(
                    cid, "load_provisioned_graphs", timeout=45.0
                )
                results[cid] = {"ok": True, **res}
                with self.db.session() as s:
                    rec = s.get(ClientRecord, cid)
                    if rec:
                        rec.local_graph_count = int(res.get("total", 0))
            except Exception as exc:
                results[cid] = {"ok": False, "error": str(exc)}

        # Broadcast aggregated Global Prototypes back to every connected Edge Client
        g_proto = self.registry.get_global_prototypes()
        if g_proto:
            proto_dict = g_proto.model_dump()
            for cid in sorted(self.ws.edge_sockets.keys()):
                try:
                    await self.ws.send_edge_command(
                        cid, "sync_prototypes", {"prototypes": proto_dict}, timeout=15.0
                    )
                except Exception:
                    pass

        await self.ws.broadcast_dashboard("data_distributed", {"results": results})
        return {
            "clients": results,
            "global_prototypes_ready": g_proto is not None,
            "prototype_classes": g_proto.class_names if g_proto else [],
        }

    # --- Live Alert Telemetry Ingestion ---

    def ingest_alert_event(self, event: AlertTelemetryEvent) -> Dict[str, Any]:
        with self.db.session() as s:
            rec = AlertEventRecord(
                client_id=event.client_id,
                domain=event.domain,
                event_type=event.event_type,
                predicted_class=event.predicted_class,
                is_ood=event.is_ood,
                mitigated=event.mitigated,
                confidence=event.confidence,
                details=event.details,
            )
            s.add(rec)
            s.flush()
            alert_id = rec.id

        if event.subgraph is not None:
            self.registry.record_domain_subgraph(
                client_id=event.client_id,
                domain=event.domain,
                source_kind="LIVE",
                predicted_class=event.predicted_class,
                subgraph_dict=event.subgraph.model_dump(),
            )

        out = {
            "id": alert_id,
            **event.model_dump(),
        }
        self.ws.broadcast_from_thread("alert_event", out)
        return out

    # --- Mode 2: Incident Ingestion, RCA, Labeling, Retraining, Targeted Rollout ---

    def ingest_incident_report(self, payload: IncidentReportPayload) -> Dict[str, Any]:
        # Strictly audit incoming JSON for 0 raw IP leakage!
        raw_json = payload.model_dump_json()
        leaked_ips = count_raw_ip_leaks(raw_json)
        payload.privacy_audit.raw_ips_leaked = len(leaked_ips)

        with self._lock:
            self._active_mode = "MODE_2_INCIDENT_DEFENSE"
            with self.db.session() as s:
                existing_count = len(s.scalars(select(IncidentRecord.incident_id)).all())
                incident_id = f"INC-{existing_count + 1:03d}"

                # Isolate victim client immediately in registry & DB
                self.registry.set_status(payload.client_id, ClientStatus.AFFECTED_ISOLATED)

                # Run Server-Side RCA + MITRE ATT&CK Threat Intelligence Matching
                rca: RCAReport = self.analyzer.analyze(incident_id, payload)

                rec = IncidentRecord(
                    incident_id=incident_id,
                    client_id=payload.client_id,
                    domain=payload.domain,
                    status=IncidentStatus.ANALYZED.value,
                    trigger_type=payload.trigger_type.value,
                    mitigation_family=rca.recommended_mitigation_family,
                    impact_telemetry=payload.impact_telemetry.model_dump(),
                    ood_context=payload.ood_context.model_dump(),
                    anonymized_xai_subgraph=payload.anonymized_xai_subgraph.model_dump(),
                    anonymized_graphs=[g.model_dump() for g in payload.anonymized_graphs],
                    privacy_audit=payload.privacy_audit.model_dump(),
                    rca_report=rca.model_dump(),
                    mitre_matches=[m.model_dump() for m in rca.mitre_matches],
                )
                s.add(rec)

                # Log Subgraph-Only Privacy Audit record
                s.add(
                    PrivacyAuditRecord(
                        client_id=payload.client_id,
                        domain=payload.domain,
                        transfer_type=payload.privacy_audit.transfer_type,
                        edges_original=payload.privacy_audit.edges_original,
                        edges_exported=payload.privacy_audit.edges_exported,
                        edges_pruned_pct=payload.privacy_audit.edges_pruned_pct,
                        dp_sigma=payload.privacy_audit.dp_sigma,
                        raw_ips_leaked=len(leaked_ips),
                        payload_bytes_leaked=0,
                        notes=f"Incident {incident_id} ({payload.trigger_type.value}) — {len(payload.anonymized_graphs)} XAI-pruned subgraphs",
                    )
                )

                # Log Alert Event
                s.add(
                    AlertEventRecord(
                        client_id=payload.client_id,
                        domain=payload.domain,
                        event_type="INCIDENT_TRIGGERED",
                        predicted_class=f"Unknown_OOD ({rca.recommended_class_name}?)",
                        is_ood=True,
                        mitigated=False,
                        confidence=payload.ood_context.confidence,
                        details={
                            "incident_id": incident_id,
                            "trigger_type": payload.trigger_type.value,
                            "top_mitre": rca.mitre_matches[0].mitre_id if rca.mitre_matches else "",
                        },
                    )
                )

        # Record anonymized XAI subgraph in domain monitor
        self.registry.record_domain_subgraph(
            client_id=payload.client_id,
            domain=payload.domain,
            source_kind="INCIDENT",
            predicted_class=f"INCIDENT:{incident_id}",
            subgraph_dict=payload.anonymized_xai_subgraph.model_dump(),
        )

        result = {
            "incident_id": incident_id,
            "client_id": payload.client_id,
            "status": IncidentStatus.ANALYZED.value,
            "client_status": ClientStatus.AFFECTED_ISOLATED.value,
            "rca": rca.model_dump(),
        }
        self.ws.broadcast_from_thread("incident_received", result)
        return result

    def list_incidents(self) -> List[Dict[str, Any]]:
        with self.db.session() as s:
            rows = s.scalars(
                select(IncidentRecord).order_by(desc(IncidentRecord.created_at))
            ).all()
            return [self._incident_to_dict(r, include_graphs=False) for r in rows]

    def get_incident(self, incident_id: Optional[str] = None, include_graphs: bool = False) -> Dict[str, Any]:
        with self.db.session() as s:
            if incident_id:
                rec = s.get(IncidentRecord, incident_id)
            else:
                rec = s.scalars(
                    select(IncidentRecord).order_by(desc(IncidentRecord.created_at))
                ).first()
            if rec is None:
                raise KeyError(f"Incident not found: {incident_id or 'latest'}")
            return self._incident_to_dict(rec, include_graphs=include_graphs)

    @staticmethod
    def _incident_to_dict(r: IncidentRecord, include_graphs: bool = False) -> Dict[str, Any]:
        d = {
            "incident_id": r.incident_id,
            "client_id": r.client_id,
            "domain": r.domain,
            "status": r.status,
            "trigger_type": r.trigger_type,
            "assigned_label": r.assigned_label,
            "label_mode": r.label_mode,
            "mitigation_family": r.mitigation_family,
            "impact_telemetry": r.impact_telemetry,
            "ood_context": r.ood_context,
            "anonymized_xai_subgraph": r.anonymized_xai_subgraph,
            "privacy_audit": r.privacy_audit,
            "rca_report": r.rca_report,
            "mitre_matches": r.mitre_matches,
            "num_anonymized_graphs": len(r.anonymized_graphs or []),
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
        if include_graphs:
            d["anonymized_graphs"] = r.anonymized_graphs
        return d

    def label_incident(self, incident_id: Optional[str], req: LabelIncidentRequest) -> Dict[str, Any]:
        with self.db.session() as s:
            rec = (
                s.get(IncidentRecord, incident_id)
                if incident_id
                else s.scalars(select(IncidentRecord).order_by(desc(IncidentRecord.created_at))).first()
            )
            if rec is None:
                raise KeyError(f"Incident not found: {incident_id or 'latest'}")

            latest_mv = self.get_latest_model_version()
            cur_classes = list(latest_mv.class_names or BASE_CLASS_NAMES)

            if req.existing_class:
                if req.existing_class not in cur_classes:
                    raise ValueError(
                        f"Class '{req.existing_class}' does not exist in Global Schema {cur_classes}"
                    )
                rec.assigned_label = req.existing_class
                rec.label_mode = "MERGE_VARIANT"
            else:
                name = (req.class_name or "").strip()
                if not name:
                    rca = rec.rca_report or {}
                    name = str(rca.get("recommended_class_name") or f"ZeroDay_{rec.incident_id}")
                rec.assigned_label = name
                rec.label_mode = "MERGE_VARIANT" if name in cur_classes else "NEW_CLASS"

            if req.mitigation_family:
                rec.mitigation_family = req.mitigation_family
            rec.status = IncidentStatus.LABELED.value
            s.flush()
            out = self._incident_to_dict(rec)

        self.ws.broadcast_from_thread("incident_labeled", out)
        return out

    def _find_matching_open_incidents(self, primary_inc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Find other open incidents matching the same MITRE attack family/label for cross-domain aggregation."""
        primary_id = str(primary_inc["incident_id"])
        primary_fam = str(primary_inc.get("mitigation_family") or "generic").lower()
        primary_lbl = str(primary_inc.get("assigned_label") or "").strip().lower()
        primary_top = (primary_inc.get("mitre_matches") or [{}])[0]
        primary_mitre_id = (
            str(primary_top.get("mitre_id") or "")
            if float(primary_top.get("match_score") or 0.0) >= 0.55
            else ""
        )

        matched: List[Dict[str, Any]] = []
        with self.db.session() as s:
            candidates = s.scalars(
                select(IncidentRecord)
                .where(
                    IncidentRecord.incident_id != primary_id,
                    IncidentRecord.status.in_(
                        [
                            IncidentStatus.OPEN.value,
                            IncidentStatus.ANALYZED.value,
                            IncidentStatus.LABELED.value,
                        ]
                    ),
                )
                .order_by(IncidentRecord.created_at)
            ).all()
            for cand in candidates:
                c_fam = str(cand.mitigation_family or "generic").lower()
                c_lbl = str(cand.assigned_label or "").strip().lower()
                c_top = (cand.mitre_matches or [{}])[0]
                c_mitre_id = (
                    str(c_top.get("mitre_id") or "")
                    if float(c_top.get("match_score") or 0.0) >= 0.55
                    else ""
                )
                same_fam = primary_fam != "generic" and c_fam == primary_fam
                same_mitre = bool(primary_mitre_id and c_mitre_id == primary_mitre_id)
                same_lbl = bool(primary_lbl and c_lbl and c_lbl == primary_lbl)
                if same_fam or same_mitre or same_lbl:
                    matched.append(self._incident_to_dict(cand, include_graphs=True))
        return matched

    def retrain_incident(
        self,
        incident_id: Optional[str],
        req: RetrainRequest,
        on_epoch_cb: Optional[Callable[[RetrainEpochMetric], None]] = None,
    ) -> RetrainResult:
        with self._lock:
            if self._retrain_in_progress:
                raise RuntimeError("Các Edge Client đang tự train cho một nhãn khác, hãy chờ phiên đó hoàn tất.")
            self._retrain_in_progress = True

        run_id: Optional[int] = None
        try:
            # Training runs ONLY on the Edge Clients: no Flower gRPC -> nobody can train.
            if not (self.enable_flower and self.flower.running):
                raise RuntimeError(
                    "Huấn luyện chỉ chạy trên Edge Client qua Flower gRPC, nhưng Flower chưa chạy "
                    "trên Server (Cloud không tự train)."
                )
            inc = self.get_incident(incident_id, include_graphs=True)
            resolved_inc_id = inc["incident_id"]
            if not inc.get("assigned_label"):
                # Auto-label from RCA recommendation if operator jumped directly to retrain
                rca = inc.get("rca_report") or {}
                auto_name = str(rca.get("recommended_class_name") or f"ZeroDay_{resolved_inc_id}")
                inc = self.label_incident(
                    resolved_inc_id, LabelIncidentRequest(class_name=auto_name)
                )
                inc = self.get_incident(resolved_inc_id, include_graphs=True)

            latest_mv = self.get_latest_model_version()
            target_version = latest_mv.version + 1
            cur_classes = list(latest_mv.class_names or BASE_CLASS_NAMES)
            cur_mit_fams = dict(latest_mv.mitigation_families or {})

            # Create RetrainRunRecord in PostgreSQL
            with self.db.session() as s:
                run_rec = RetrainRunRecord(
                    incident_id=resolved_inc_id,
                    target_version=target_version,
                    class_names=cur_classes,
                    status="RUNNING",
                    epochs_planned=req.epochs,
                    backbone_lr=req.backbone_lr,
                    head_lr=req.head_lr,
                )
                s.add(run_rec)
                s.flush()
                run_id = run_rec.id

            sibling_incs = self._find_matching_open_incidents(inc)
            merged_inc_ids = [resolved_inc_id] + [s_inc["incident_id"] for s_inc in sibling_incs]
            merged_domains = [inc["domain"]] + [s_inc["domain"] for s_inc in sibling_incs]

            self._live_retrain_progress = {
                "run_id": run_id,
                "incident_id": resolved_inc_id,
                "merged_incident_ids": merged_inc_ids,
                "merged_domains": merged_domains,
                "target_version": target_version,
                "assigned_label": inc["assigned_label"],
                "status": "RUNNING",
                "epochs_planned": req.epochs,
                "epochs": [],
            }
            self.ws.broadcast_from_thread("retrain_started", self._live_retrain_progress)

            def _handle_epoch(metric: RetrainEpochMetric) -> None:
                with self.db.session() as s:
                    s.add(
                        RetrainEpochRecord(
                            run_id=run_id,
                            epoch=metric.epoch,
                            loss=metric.loss,
                            base_4cls_acc=metric.base_4cls_acc,
                            new_cls_acc=metric.new_cls_acc,
                            overall_acc=metric.overall_acc,
                        )
                    )
                if self._live_retrain_progress is not None:
                    self._live_retrain_progress["epochs"].append(metric.model_dump())
                self.ws.broadcast_from_thread(
                    "retrain_epoch",
                    {
                        "run_id": run_id,
                        "incident_id": resolved_inc_id,
                        "target_version": target_version,
                        **metric.model_dump(),
                    },
                )
                if on_epoch_cb:
                    on_epoch_cb(metric)

            # Aggregate anonymized pruned subgraphs round-robin across primary + sibling incidents (multi-domain!)
            sources = [list(inc.get("anonymized_graphs", []))] + [
                list(sib.get("anonymized_graphs", [])) for sib in sibling_incs
            ]
            raw_graph_dicts: List[Dict[str, Any]] = []
            subgraph_groups: List[str] = []  # "<incident>:<OOD window>" -> Validation Gate holds out whole windows
            max_len = max((len(src) for src in sources), default=0)
            for idx_g in range(max_len):
                for src_idx, src in enumerate(sources):
                    if idx_g < len(src):
                        raw_graph_dicts.append(src[idx_g])
                        subgraph_groups.append(f"{src_idx}:{int(src[idx_g].get('window_id', 0))}")
            serialized_graphs = [SerializedGraph.model_validate(g) for g in raw_graph_dicts]

            victim_client_ids = sorted(
                {str(inc["client_id"])} | {str(s_inc["client_id"]) for s_inc in sibling_incs}
            )

            # Pure Federated FCIL: Edge Clients train locally, Cloud only aggregates + validates.
            base_train, base_val = self.retrainer._load_base_replay()
            prior_store = self.retrainer._load_incident_replay_store()
            result, global_proto_dict, fl_records, updated_prior_store = (
                self.flower.run_fcil_retrain_rounds(
                    incident_id=resolved_inc_id,
                    run_id=run_id,
                    current_checkpoint_path=Path(latest_mv.checkpoint_path),
                    current_class_names=cur_classes,
                    current_mitigation_families=cur_mit_fams,
                    target_version=target_version,
                    assigned_label=str(inc["assigned_label"]),
                    label_mode=str(inc.get("label_mode") or "NEW_CLASS"),
                    mitigation_family=str(inc.get("mitigation_family") or "generic"),
                    victim_client_ids=victim_client_ids,
                    anonymized_graphs=serialized_graphs,
                    subgraph_groups=subgraph_groups,
                    base_train=base_train,
                    base_val=base_val,
                    prior_store=prior_store,
                    fl_rounds=req.fl_rounds,
                    epochs=req.epochs,
                    backbone_lr=req.backbone_lr,
                    head_lr=req.head_lr,
                    on_epoch=_handle_epoch,
                )
            )
            if result.gate_passed:
                self.retrainer._save_incident_replay_store(updated_prior_store)
            result.merged_incident_ids = merged_inc_ids
            if len(merged_inc_ids) > 1:
                result.gate_details = (
                    f"{result.gate_details} | Multi-domain merged: {', '.join(merged_inc_ids)} "
                    f"({len(serialized_graphs)} anonymized subgraphs)"
                )

            # Persist completion into PostgreSQL
            with self.db.session() as s:
                run_rec = s.get(RetrainRunRecord, run_id)
                if run_rec:
                    run_rec.class_names = result.class_names
                    run_rec.status = "PASSED" if result.gate_passed else "FAILED"
                    run_rec.final_loss = result.final_loss
                    run_rec.base_4cls_acc = result.base_4cls_acc
                    run_rec.new_cls_acc = result.new_cls_acc
                    run_rec.overall_acc = result.overall_acc
                    run_rec.gate_passed = result.gate_passed
                    run_rec.gate_details = result.gate_details
                    run_rec.checkpoint_path = result.checkpoint_path
                    run_rec.checkpoint_sha256 = result.checkpoint_sha256
                    run_rec.finished_at = datetime.now(timezone.utc)

                if result.gate_passed and result.checkpoint_path:
                    new_mit_fams = dict(cur_mit_fams)
                    new_mit_fams[str(inc["assigned_label"])] = str(
                        inc.get("mitigation_family") or "generic"
                    )
                    origin_tag = f"FEDERATED_FCIL:{','.join(merged_inc_ids)}"[:64]
                    s.add(
                        ModelVersionRecord(
                            version=target_version,
                            class_names=result.class_names,
                            checkpoint_path=result.checkpoint_path,
                            sha256=result.checkpoint_sha256 or "",
                            origin_source=origin_tag,
                            mitigation_families=new_mit_fams,
                            fedeval_results={},
                        )
                    )
                    s.flush()
                    for fl_r in fl_records:
                        s.add(
                            FLRoundRecordModel(
                                round_number=fl_r.round_number,
                                model_version=target_version,
                                participating_clients=fl_r.participating_clients,
                                skipped_clients=fl_r.skipped_clients,
                                avg_loss=fl_r.avg_loss,
                                global_acc=fl_r.global_acc,
                                macro_f1=fl_r.macro_f1,
                            )
                        )
                    for mid in merged_inc_ids:
                        inc_rec = s.get(IncidentRecord, mid)
                        if inc_rec:
                            inc_rec.status = IncidentStatus.RETRAINED.value
                            if not inc_rec.assigned_label:
                                inc_rec.assigned_label = str(inc["assigned_label"])
                            if not inc_rec.label_mode:
                                inc_rec.label_mode = str(inc.get("label_mode") or "NEW_CLASS")
                            inc_rec.mitigation_family = str(
                                inc.get("mitigation_family") or inc_rec.mitigation_family or "generic"
                            )

            if result.gate_passed and global_proto_dict:
                self.registry.set_global_prototypes(
                    PrototypeBankPayload.model_validate(global_proto_dict)
                )

            self._live_retrain_progress = {
                "run_id": run_id,
                "incident_id": resolved_inc_id,
                "merged_incident_ids": merged_inc_ids,
                "target_version": target_version,
                "assigned_label": inc["assigned_label"],
                "status": "PASSED" if result.gate_passed else "FAILED",
                "result": result.model_dump(),
                "epochs": [e.model_dump() for e in result.epoch_history],
            }
            self.ws.broadcast_from_thread("retrain_complete", result.model_dump())
            return result
        except Exception as exc:
            # e.g. a victim still under attack load refused to train: do not leave the run RUNNING
            if run_id is not None:
                with self.db.session() as s:
                    run_rec = s.get(RetrainRunRecord, run_id)
                    if run_rec and run_rec.status == "RUNNING":
                        run_rec.status = "ABORTED"
                        run_rec.gate_details = str(exc)
                        run_rec.finished_at = datetime.now(timezone.utc)
                if (self._live_retrain_progress or {}).get("run_id") == run_id:
                    self._live_retrain_progress = {
                        **self._live_retrain_progress,
                        "status": "ABORTED",
                        "error": str(exc),
                    }
            raise
        finally:
            self._retrain_in_progress = False

    def list_retrain_runs(self) -> List[Dict[str, Any]]:
        with self.db.session() as s:
            runs = s.scalars(
                select(RetrainRunRecord).order_by(desc(RetrainRunRecord.id))
            ).all()
            out: List[Dict[str, Any]] = []
            for r in runs:
                eps = s.scalars(
                    select(RetrainEpochRecord)
                    .where(RetrainEpochRecord.run_id == r.id)
                    .order_by(RetrainEpochRecord.epoch)
                ).all()
                out.append(
                    {
                        "id": r.id,
                        "incident_id": r.incident_id,
                        "target_version": r.target_version,
                        "class_names": list(r.class_names or []),
                        "status": r.status,
                        "epochs_planned": r.epochs_planned,
                        "backbone_lr": r.backbone_lr,
                        "head_lr": r.head_lr,
                        "final_loss": r.final_loss,
                        "base_4cls_acc": r.base_4cls_acc,
                        "new_cls_acc": r.new_cls_acc,
                        "overall_acc": r.overall_acc,
                        "gate_passed": r.gate_passed,
                        "gate_details": r.gate_details,
                        "checkpoint_path": r.checkpoint_path,
                        "checkpoint_sha256": r.checkpoint_sha256,
                        "started_at": r.started_at.isoformat() if r.started_at else "",
                        "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                        "epochs": [
                            {
                                "epoch": e.epoch,
                                "loss": e.loss,
                                "base_4cls_acc": e.base_4cls_acc,
                                "new_cls_acc": e.new_cls_acc,
                                "overall_acc": e.overall_acc,
                            }
                            for e in eps
                        ],
                    }
                )
            return out

    # --- Automatic pipeline: Label (Cloud) -> Edge Clients self-train -> auto rollout ---

    def is_auto_train_running(self) -> bool:
        job = self._auto_train_job or {}
        return bool(self._retrain_in_progress or job.get("status") in ("CLIENT_TRAINING", "ROLLOUT"))

    def _update_auto_job(self, **fields: Any) -> Dict[str, Any]:
        job = dict(self._auto_train_job or {})
        job.update(fields)
        self._auto_train_job = job
        self.ws.broadcast_from_thread("auto_train_update", job)
        return job

    async def run_auto_train_pipeline(
        self,
        incident_id: str,
        train_req: Optional[RetrainRequest] = None,
        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """After an incident is labeled: push the new (expanded) weights to the Edge Clients,
        let them train locally (Flower FCIL), validate the aggregate on the Cloud (read-only) and
        automatically roll the newest version out to every HEALTHY client.
        """
        req = train_req or RetrainRequest()

        def _emit(event: str, data: Dict[str, Any]) -> None:
            if on_event:
                try:
                    on_event(event, data)
                except Exception:
                    pass

        inc = self.get_incident(incident_id)
        self._update_auto_job(
            incident_id=inc["incident_id"],
            assigned_label=inc.get("assigned_label"),
            status="CLIENT_TRAINING",
            target_version=self.get_latest_model_version().version + 1,
            rounds=[],
            result=None,
            deploy=None,
            error=None,
            started_at=utc_now_iso(),
            finished_at=None,
        )
        _emit("client_training", dict(self._auto_train_job or {}))

        def _on_round(metric: RetrainEpochMetric) -> None:
            job = self._auto_train_job or {}
            rounds = list(job.get("rounds") or []) + [metric.model_dump()]
            self._update_auto_job(rounds=rounds)
            _emit("round", metric.model_dump())

        try:
            result = await asyncio.to_thread(self.retrain_incident, incident_id, req, _on_round)
        except Exception as exc:
            self._update_auto_job(status="FAILED", error=str(exc), finished_at=utc_now_iso())
            raise

        self._update_auto_job(result=result.model_dump())
        deploy_res: Optional[DeployResult] = None
        if result.gate_passed:
            self._update_auto_job(status="ROLLOUT")
            _emit("rollout", {"version": result.target_version})
            try:
                deploy_res = await self.deploy_model(result.target_version, only_healthy=True)
            except Exception as exc:
                self._update_auto_job(status="FAILED", error=str(exc), finished_at=utc_now_iso())
                raise
            self._update_auto_job(
                status="DONE", deploy=deploy_res.model_dump(), finished_at=utc_now_iso()
            )
        else:
            self._update_auto_job(status="GATE_FAILED", finished_at=utc_now_iso())

        return {
            "incident_id": inc["incident_id"],
            "train": result.model_dump(),
            "deploy": deploy_res.model_dump() if deploy_res else None,
            "status": (self._auto_train_job or {}).get("status"),
        }

    async def deploy_model(self, version: int, only_healthy: bool = True) -> DeployResult:
        mv = self.get_model_version(version)
        if mv is None:
            raise KeyError(f"Model version v{version} not found.")
        ckpt_path = Path(mv.checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint file missing: {ckpt_path}")

        all_clients = self.registry.list_clients()
        outcomes_by_cid: Dict[str, ClientDeployOutcome] = {}
        target_healthy: List[str] = []

        for c in all_clients:
            cid = c["client_id"]
            if only_healthy and c["status"] != ClientStatus.HEALTHY.value:
                outcomes_by_cid[cid] = ClientDeployOutcome(
                    client_id=cid,
                    domain=c["domain"],
                    status=c["status"],
                    action="SKIP",
                    reason=f"Isolated ({c['status']}) — skipped by --only-healthy targeted rollout",
                    model_version=c["model_version"],
                    transport="skipped",
                )
            else:
                target_healthy.append(cid)

        # Primary rollout transport: Flower gRPC evaluate_round (push + local FedEval)
        if self.enable_flower and self.flower.running and target_healthy:
            flower_outcomes = await asyncio.to_thread(
                self.flower.push_rollout_via_flower,
                ckpt_path,
                version,
                target_healthy,
            )
            outcomes_by_cid.update(flower_outcomes)

        # Automatic WS/HTTP fallback for any target healthy client not reached over Flower gRPC
        remaining = [cid for cid in target_healthy if cid not in outcomes_by_cid]
        for cid in remaining:
            c = self.registry.get_client(cid)
            if not self.ws.is_edge_connected(cid):
                outcomes_by_cid[cid] = ClientDeployOutcome(
                    client_id=cid,
                    domain=c["domain"],
                    status=c["status"],
                    action="FAILED",
                    reason="Client offline (neither Flower gRPC nor WS connected)",
                    model_version=c["model_version"],
                    transport="offline",
                )
                continue
            try:
                res = await self.ws.send_edge_command(
                    cid, "apply_model_update", {"version": version}, timeout=35.0
                )
                fe = res.get("fedeval", {})
                self.registry.record_deploy_fedeval(
                    client_id=cid,
                    model_version=version,
                    class_names=list(mv.class_names),
                    fedeval_metrics={
                        "accuracy": fe.get("accuracy", 0.0),
                        "macro_f1": fe.get("macro_f1", 0.0),
                        "num_graphs": fe.get("num_graphs", 0),
                        "version": version,
                        "transport": "ws_http_sync",
                    },
                )
                outcomes_by_cid[cid] = ClientDeployOutcome(
                    client_id=cid,
                    domain=c["domain"],
                    status="HEALTHY",
                    action="PUSH",
                    reason=f"Hot-reloaded v{version} ({res.get('swap_ms', 0)}ms) + Local FedEval",
                    model_version=version,
                    fedeval_accuracy=fe.get("accuracy"),
                    fedeval_macro_f1=fe.get("macro_f1"),
                    fedeval_num_graphs=fe.get("num_graphs"),
                    transport="ws_http_sync",
                )
            except Exception as exc:
                outcomes_by_cid[cid] = ClientDeployOutcome(
                    client_id=cid,
                    domain=c["domain"],
                    status=c["status"],
                    action="FAILED",
                    reason=str(exc),
                    model_version=c["model_version"],
                    transport="error",
                )

        ordered_outcomes = [outcomes_by_cid[c["client_id"]] for c in all_clients]

        # Persist FedEval results on ModelVersionRecord & close ALL merged/covered incidents as DEPLOYED
        closed_incident_ids: List[str] = []
        with self.db.session() as s:
            mv_rec = s.get(ModelVersionRecord, version)
            if mv_rec:
                fedeval_map = dict(mv_rec.fedeval_results or {})
                for o in ordered_outcomes:
                    if o.action == "PUSH":
                        fedeval_map[o.client_id] = {
                            "domain": o.domain,
                            "accuracy": o.fedeval_accuracy,
                            "macro_f1": o.fedeval_macro_f1,
                            "num_graphs": o.fedeval_num_graphs,
                            "transport": o.transport,
                        }
                mv_rec.fedeval_results = fedeval_map

                covered_fams = set()
                covered_labels = set()
                if mv_rec.origin_source.startswith(("SERVER_RETRAIN:", "FEDERATED_FCIL:")):
                    raw_ids = mv_rec.origin_source.split(":", 1)[1]
                    for inc_id in [x.strip() for x in raw_ids.split(",") if x.strip()]:
                        inc_rec = s.get(IncidentRecord, inc_id)
                        if inc_rec:
                            inc_rec.status = IncidentStatus.DEPLOYED.value
                            if inc_id not in closed_incident_ids:
                                closed_incident_ids.append(inc_id)
                            if inc_rec.mitigation_family and inc_rec.mitigation_family != "generic":
                                covered_fams.add(inc_rec.mitigation_family.lower())
                            if inc_rec.assigned_label:
                                covered_labels.add(inc_rec.assigned_label.lower())

                # Also close any late-arriving open incidents of the exact same attack family covered by this rollout
                if covered_fams or covered_labels:
                    extra_open = s.scalars(
                        select(IncidentRecord).where(
                            IncidentRecord.status.in_(
                                [
                                    IncidentStatus.OPEN.value,
                                    IncidentStatus.ANALYZED.value,
                                    IncidentStatus.LABELED.value,
                                    IncidentStatus.RETRAINED.value,
                                ]
                            )
                        )
                    ).all()
                    for ex in extra_open:
                        ex_fam = (ex.mitigation_family or "").lower()
                        ex_lbl = (ex.assigned_label or "").lower()
                        if (ex_fam and ex_fam in covered_fams) or (ex_lbl and ex_lbl in covered_labels):
                            ex.status = IncidentStatus.DEPLOYED.value
                            if ex.incident_id not in closed_incident_ids:
                                closed_incident_ids.append(ex.incident_id)

        result = DeployResult(
            version=version,
            class_names=list(mv.class_names),
            sha256=mv.sha256,
            only_healthy=only_healthy,
            outcomes=ordered_outcomes,
            closed_incident_ids=closed_incident_ids,
        )
        await self.ws.broadcast_dashboard("deploy_complete", result.model_dump())
        return result

    async def unblock_client_mitigations(
        self, client_id: str, target: Optional[str] = None
    ) -> Dict[str, Any]:
        """Unblock one masked/raw IP or all IPs on one Edge Client or across all connected clients."""
        targets = (
            sorted(CLIENT_CONFIGS.keys())
            if client_id.strip().lower() in ("all", "*")
            else [client_id]
        )
        results: Dict[str, Any] = {}
        for cid in targets:
            if not self.ws.is_edge_connected(cid):
                results[cid] = {"ok": False, "error": "Client WS offline"}
                continue
            try:
                res = await self.ws.send_edge_command(
                    cid, "unblock_mitigation", {"target": target}, timeout=10.0
                )
                results[cid] = {"ok": True, **res}
                # Immediately update cached telemetry in registry/DB so Cloud UI updates instantly
                tel_dict = res.get("telemetry")
                if isinstance(tel_dict, dict):
                    c_info = self.registry.get_client(cid)
                    self.registry.update_heartbeat(
                        ClientHeartbeatPayload(
                            client_id=cid,
                            status=ClientStatus(c_info["status"]),
                            model_version=int(c_info["model_version"]),
                            class_names=list(c_info.get("class_names") or []),
                            local_graph_count=int(c_info.get("local_graph_count") or 0),
                            flower_connected=bool(c_info.get("flower_connected")),
                            telemetry=GatewayTelemetry.model_validate(tel_dict),
                        )
                    )
            except Exception as exc:
                results[cid] = {"ok": False, "error": str(exc)}

        payload = {"client_id": client_id, "target": target or "all", "results": results}
        await self.ws.broadcast_dashboard("mitigation_unblocked", payload)
        return payload

    async def recover_client(self, client_id: str) -> Dict[str, Any]:
        c = self.registry.get_client(client_id)
        latest_mv = self.get_latest_model_version()
        self.registry.set_status(client_id, ClientStatus.RECOVERING)

        sync_res: Dict[str, Any] = {}
        if self.ws.is_edge_connected(client_id):
            sync_res = await self.ws.send_edge_command(
                client_id,
                "recover",
                {"target_version": latest_mv.version},
                timeout=35.0,
            )

        self.registry.set_status(client_id, ClientStatus.HEALTHY)
        fe = sync_res.get("sync", {}).get("fedeval", {})
        self.registry.record_deploy_fedeval(
            client_id=client_id,
            model_version=latest_mv.version,
            class_names=list(latest_mv.class_names),
            fedeval_metrics={
                "accuracy": fe.get("accuracy", 0.0),
                "macro_f1": fe.get("macro_f1", 0.0),
                "num_graphs": fe.get("num_graphs", 0),
                "version": latest_mv.version,
                "transport": "recover_sync",
            },
        )

        # Mark any open incidents for this client as RESOLVED
        with self.db.session() as s:
            incs = s.scalars(
                select(IncidentRecord).where(IncidentRecord.client_id == client_id)
            ).all()
            for r in incs:
                if r.status in ("DEPLOYED", "RETRAINED", "ANALYZED", "LABELED"):
                    r.status = IncidentStatus.RESOLVED.value

        if not self.registry.get_isolated_client_ids():
            self._active_mode = "MODE_1_NORMAL_FL"

        out = {
            "client_id": client_id,
            "domain": c["domain"],
            "status": ClientStatus.HEALTHY.value,
            "model_version": latest_mv.version,
            "class_names": list(latest_mv.class_names),
            "sync": sync_res,
        }
        await self.ws.broadcast_dashboard("client_recovered", out)
        return out

    # --- Mode 1: Flower FedAvg Rounds ---

    def run_fl_rounds(self, rounds: int = 2, local_epochs: int = 2) -> Dict[str, Any]:
        latest_mv = self.get_latest_model_version()
        records, out_ckpt, sha, new_ver = self.flower.run_fedavg_rounds(
            checkpoint_path=Path(latest_mv.checkpoint_path),
            current_version=latest_mv.version,
            class_names=list(latest_mv.class_names),
            mitigation_families=dict(latest_mv.mitigation_families or {}),
            rounds=rounds,
            local_epochs=local_epochs,
        )

        with self.db.session() as s:
            s.add(
                ModelVersionRecord(
                    version=new_ver,
                    class_names=list(latest_mv.class_names),
                    checkpoint_path=str(out_ckpt),
                    sha256=sha or "",
                    origin_source=f"FLOWER_FEDAVG_{rounds}R",
                    mitigation_families=dict(latest_mv.mitigation_families or {}),
                    fedeval_results={},
                )
            )
            # fl_rounds.model_version has a real FK on PostgreSQL: the parent row must hit the DB first
            # (no ORM relationship() exists to make the unit of work order these inserts).
            s.flush()
            for rec in records:
                s.add(
                    FLRoundRecordModel(
                        round_number=rec.round_number,
                        model_version=new_ver,
                        participating_clients=rec.participating_clients,
                        skipped_clients=rec.skipped_clients,
                        avg_loss=rec.avg_loss,
                        global_acc=rec.global_acc,
                        macro_f1=rec.macro_f1,
                    )
                )

        payload = {
            "new_version": new_ver,
            "sha256": sha,
            "rounds": [r.model_dump() for r in records],
        }
        self.ws.broadcast_from_thread("fl_round_complete", payload)
        return payload

    # --- M10 XAI Benchmark (Fidelity/Sparsity/HitRate + Edge vs Cloud Latency) ---

    @staticmethod
    def _cloud_threads() -> int:
        return max(2, os.cpu_count() or 4)

    def _get_cloud_bench_model(self):
        """Load (and cache) the latest global model used by the Cloud-side XAI benchmark worker."""
        latest_mv = self.get_latest_model_version()
        key = (int(latest_mv.version), str(latest_mv.checkpoint_path))
        if self._cloud_bench_model is None or self._cloud_bench_key != key:
            model, _ = load_model_checkpoint(Path(latest_mv.checkpoint_path), device="cpu")
            self._cloud_bench_model = model
            self._cloud_bench_key = key
        return self._cloud_bench_model

    def cloud_explain_for_benchmark(
        self,
        graph_payload: Dict[str, Any],
        method: str,
        target_cls: Optional[int] = None,
        gnn_epochs: int = 120,
    ) -> Dict[str, Any]:
        """Cloud half of the real Edge -> Cloud explanation round trip.

        Called by `POST /api/benchmark/cloud-explain` when an Edge client uploads an anonymized
        graph over the network. Deserialization + XAI compute (all CPU threads) are timed here;
        the Edge times the full HTTP round trip, so network/transport cost = E2E - this value.
        """
        t_recv = time.perf_counter()
        graph = deserialize_graph(SerializedGraph.model_validate(graph_payload))
        with self._cloud_bench_lock:
            model = self._get_cloud_bench_model()
            _, compute_ms = benchmark_xai_with_threads(
                model,
                graph,
                method,
                self._cloud_threads(),
                gnn_epochs,
                target_cls=target_cls,
            )
        server_total_ms = (time.perf_counter() - t_recv) * 1000.0
        return {
            "method": method,
            "cloud_compute_ms": round(float(compute_ms), 3),
            "server_processing_ms": round(float(server_total_ms), 3),
            "cloud_threads": self._cloud_threads(),
        }

    async def run_xai_benchmark(
        self, samples: int = 12, edge_threads: int = 1, gnn_epochs: int = 120
    ) -> XAIBenchmarkSummary:
        cloud_threads = self._cloud_threads()
        batch_id = f"BENCH-{uuid.uuid4().hex[:8].upper()}"

        rows_out: List[XAIBenchmarkRow] = []

        for cid in sorted(CLIENT_CONFIGS.keys()):
            if not self.ws.is_edge_connected(cid):
                continue

            # The Edge measures its own 1-thread latency, then uploads graphs to
            # /api/benchmark/cloud-explain over the real network and times the round trip.
            edge_res = await self.ws.send_edge_command(
                cid,
                "benchmark_xai",
                {"samples": samples, "edge_threads": edge_threads, "gnn_epochs": gnn_epochs},
                timeout=600.0,
            )
            domain = str(edge_res.get("domain", CLIENT_CONFIGS[cid]["domain"]))

            # Store representative per-domain XAI subgraphs (1 best sample per attack class)
            # ordered so the highest-fidelity representative becomes the featured benchmark card on /xai.
            reps = sorted(
                edge_res.get("representative_subgraphs", []),
                key=lambda rep: float((rep.get("subgraph") or {}).get("fidelity_plus") or 0.0)
                - abs(float((rep.get("subgraph") or {}).get("fidelity_minus") or 0.0)),
            )
            for rep in reps:
                self.registry.record_domain_subgraph(
                    client_id=cid,
                    domain=domain,
                    source_kind="BENCHMARK",
                    predicted_class=str(rep.get("category", "Attack")),
                    subgraph_dict=rep["subgraph"],
                )

            # All three latency figures below are measured, none is derived from a formula:
            # - edge_latency_ms: XAI on the Edge process (edge_threads CPU threads)
            # - cloud_compute_ms: XAI on the Cloud process (all CPU threads), timed by the Cloud
            # - cloud_e2e_ms: full Edge -> Cloud HTTP round trip (serialize, upload, compute, reply)
            cloud_meas = edge_res.get("cloud_measurements") or {}
            if not cloud_meas:
                raise RuntimeError(
                    f"{cid} could not measure the Edge -> Cloud round trip: "
                    f"{edge_res.get('cloud_measurement_error', 'no measurements returned')}"
                )

            summary_map = edge_res.get("summary", {})
            for method_name in (
                "GNNExplainer",
                "Pure_Attention_Rollout",
                "Hybrid_Rollout",
            ):
                m_stats = summary_map.get(method_name)
                c_stats = cloud_meas.get(method_name)
                if not m_stats or not c_stats:
                    continue

                edge_lat = float(m_stats["edge_latency_ms"])
                cloud_comp = round(float(c_stats["cloud_compute_ms"]), 2)
                cloud_e2e = round(float(c_stats["cloud_e2e_ms"]), 2)
                net_overhead_ms = round(float(c_stats["network_overhead_ms"]), 2)

                row = XAIBenchmarkRow(
                    client_id=cid,
                    domain=domain,
                    method=method_name,
                    samples=int(m_stats["samples"]),
                    fidelity_plus=float(m_stats["fidelity_plus"]),
                    fidelity_minus=float(m_stats["fidelity_minus"]),
                    sparsity=float(m_stats["sparsity"]),
                    hit_rate=float(m_stats["hit_rate"]),
                    edge_latency_ms=round(edge_lat, 2),
                    cloud_compute_ms=cloud_comp,
                    cloud_e2e_ms=cloud_e2e,
                    network_overhead_ms=net_overhead_ms,
                    speedup_compute_vs_edge=round(edge_lat / max(0.1, cloud_comp), 2),
                    speedup_e2e_vs_edge=round(edge_lat / max(0.1, cloud_e2e), 2),
                )
                rows_out.append(row)

                with self.db.session() as s:
                    s.add(
                        XAIBenchmarkRecord(
                            run_batch_id=batch_id,
                            client_id=cid,
                            domain=domain,
                            method=method_name,
                            samples=row.samples,
                            edge_threads=edge_threads,
                            cloud_threads=cloud_threads,
                            fidelity_plus=row.fidelity_plus,
                            fidelity_minus=row.fidelity_minus,
                            sparsity=row.sparsity,
                            hit_rate=row.hit_rate,
                            edge_latency_ms=row.edge_latency_ms,
                            cloud_compute_ms=row.cloud_compute_ms,
                            cloud_e2e_ms=row.cloud_e2e_ms,
                            network_overhead_ms=row.network_overhead_ms,
                        )
                    )

        summary = XAIBenchmarkSummary(
            run_batch_id=batch_id,
            samples_per_client=samples,
            edge_threads=edge_threads,
            cloud_threads=cloud_threads,
            rows=rows_out,
        )
        await self.ws.broadcast_dashboard("benchmark_complete", summary.model_dump())
        return summary

    # --- Export Report (CSV + JSON from PostgreSQL for M10 Thesis Report) ---

    def export_report(self, output_dir: Optional[Path] = None) -> Dict[str, Any]:
        out = Path(output_dir or REPORTS_DIR)
        out.mkdir(parents=True, exist_ok=True)
        files: Dict[str, str] = {}

        with self.db.session() as s:
            # 1. XAI Benchmarks CSV
            bench_rows = s.scalars(
                select(XAIBenchmarkRecord).order_by(desc(XAIBenchmarkRecord.id))
            ).all()
            bench_csv = out / "xai_benchmarks.csv"
            with open(bench_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "run_batch_id", "client_id", "domain", "method", "samples",
                    "fidelity_plus", "fidelity_minus", "sparsity_pct", "hit_rate_pct",
                    "edge_latency_ms", "cloud_compute_ms", "cloud_e2e_ms", "network_overhead_ms",
                ])
                for r in bench_rows:
                    w.writerow([
                        r.run_batch_id, r.client_id, r.domain, r.method, r.samples,
                        r.fidelity_plus, r.fidelity_minus, r.sparsity, r.hit_rate,
                        r.edge_latency_ms, r.cloud_compute_ms, r.cloud_e2e_ms, r.network_overhead_ms,
                    ])
            files["xai_benchmarks_csv"] = str(bench_csv)

            # 2. Privacy Audits CSV
            priv_rows = s.scalars(
                select(PrivacyAuditRecord).order_by(desc(PrivacyAuditRecord.id))
            ).all()
            priv_csv = out / "privacy_audits.csv"
            with open(priv_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "id", "client_id", "domain", "transfer_type",
                    "edges_original", "edges_exported", "edges_pruned_pct",
                    "dp_sigma", "raw_ips_leaked", "payload_bytes_leaked", "created_at",
                ])
                for r in priv_rows:
                    w.writerow([
                        r.id, r.client_id, r.domain, r.transfer_type,
                        r.edges_original, r.edges_exported, r.edges_pruned_pct,
                        r.dp_sigma, r.raw_ips_leaked, r.payload_bytes_leaked,
                        r.created_at.isoformat() if r.created_at else "",
                    ])
            files["privacy_audits_csv"] = str(priv_csv)

            # 3. FL Rounds CSV
            fl_rows = s.scalars(select(FLRoundRecordModel).order_by(FLRoundRecordModel.id)).all()
            fl_csv = out / "fl_rounds.csv"
            with open(fl_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["round", "model_version", "participating_clients", "avg_loss", "global_acc", "macro_f1"])
                for r in fl_rows:
                    w.writerow([
                        r.round_number, r.model_version, ",".join(r.participating_clients or []),
                        r.avg_loss, r.global_acc, r.macro_f1,
                    ])
            files["fl_rounds_csv"] = str(fl_csv)

        # 4. Full JSON snapshot
        full_json = out / "full_monitoring_report.json"
        full_payload = {
            "exported_at": utc_now_iso(),
            "db_backend": self.db.backend_name,
            "overview": self.get_overview_state(),
            "model_versions": self.list_model_versions(),
            "incidents": self.list_incidents(),
            "retrain_runs": self.list_retrain_runs(),
        }
        full_json.write_text(json.dumps(full_payload, indent=2, default=str), encoding="utf-8")
        files["full_report_json"] = str(full_json)
        return {"output_dir": str(out), "files": files}

    # --- Full System Reset ---

    async def reset_system(self) -> Dict[str, Any]:
        self._active_mode = "MODE_1_NORMAL_FL"
        self._live_retrain_progress = None
        self._auto_train_job = None
        self.retrainer.reset_store()
        self.db.clear_runtime_tables()
        self._ensure_base_model_version()
        self.registry.reset_all()

        client_results: Dict[str, Any] = {}
        for cid in sorted(self.ws.edge_sockets.keys()):
            try:
                client_results[cid] = await self.ws.send_edge_command(cid, "reset", timeout=20.0)
            except Exception as exc:
                client_results[cid] = {"error": str(exc)}

        await self.ws.broadcast_dashboard("system_reset", self.get_overview_state())
        return {"reset": True, "model_version": 1, "clients": client_results}
