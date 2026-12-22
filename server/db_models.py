"""SQLAlchemy 2.x Relational ORM Schema for TNver5 Cloud Monitoring Server (PostgreSQL 16 Docker)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ClientRecord(Base):
    __tablename__ = "clients"

    client_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    domain: Mapped[str] = mapped_column(String(64), nullable=False)
    display_name: Mapped[str] = mapped_column(String(128), default="")
    ui_port: Mapped[int] = mapped_column(Integer, default=8001)
    gateway_port: Mapped[int] = mapped_column(Integer, default=9001)
    status: Mapped[str] = mapped_column(String(32), default="HEALTHY")
    model_version: Mapped[int] = mapped_column(Integer, default=1)
    class_names: Mapped[List[str]] = mapped_column(JSON, default=list)
    local_graph_count: Mapped[int] = mapped_column(Integer, default=0)
    flower_connected: Mapped[bool] = mapped_column(Boolean, default=False)
    latest_telemetry: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    fedeval_metrics: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AlertEventRecord(Base):
    __tablename__ = "alert_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[str] = mapped_column(String(64), ForeignKey("clients.client_id"), index=True)
    domain: Mapped[str] = mapped_column(String(64), nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    predicted_class: Mapped[str] = mapped_column(String(64), nullable=False)
    is_ood: Mapped[bool] = mapped_column(Boolean, default=False)
    mitigated: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    details: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)


class XAISubgraphRecord(Base):
    __tablename__ = "xai_subgraphs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[str] = mapped_column(String(64), ForeignKey("clients.client_id"), index=True)
    domain: Mapped[str] = mapped_column(String(64), nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32), default="LIVE")  # LIVE | BENCHMARK | INCIDENT
    predicted_class: Mapped[str] = mapped_column(String(64), nullable=False)
    method: Mapped[str] = mapped_column(String(64), default="Attention_Rollout")
    fidelity_plus: Mapped[float] = mapped_column(Float, default=0.0)
    fidelity_minus: Mapped[float] = mapped_column(Float, default=0.0)
    sparsity: Mapped[float] = mapped_column(Float, default=0.0)
    hit_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    subgraph_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)


class PrivacyAuditRecord(Base):
    __tablename__ = "privacy_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[str] = mapped_column(String(64), ForeignKey("clients.client_id"), index=True)
    domain: Mapped[str] = mapped_column(String(64), nullable=False)
    transfer_type: Mapped[str] = mapped_column(String(64), nullable=False)
    edges_original: Mapped[int] = mapped_column(Integer, default=0)
    edges_exported: Mapped[int] = mapped_column(Integer, default=0)
    edges_pruned_pct: Mapped[float] = mapped_column(Float, default=0.0)
    dp_sigma: Mapped[float] = mapped_column(Float, default=0.0)
    raw_ips_leaked: Mapped[int] = mapped_column(Integer, default=0)
    payload_bytes_leaked: Mapped[int] = mapped_column(Integer, default=0)
    notes: Mapped[str] = mapped_column(String(256), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)


class IncidentRecord(Base):
    __tablename__ = "incidents"

    incident_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    client_id: Mapped[str] = mapped_column(String(64), ForeignKey("clients.client_id"), index=True)
    domain: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="OPEN")
    trigger_type: Mapped[str] = mapped_column(String(64), nullable=False)
    assigned_label: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    label_mode: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)  # NEW_CLASS | MERGE_VARIANT
    mitigation_family: Mapped[str] = mapped_column(String(32), default="generic")
    impact_telemetry: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    ood_context: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    anonymized_xai_subgraph: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    anonymized_graphs: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    privacy_audit: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    rca_report: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    mitre_matches: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)


class RetrainRunRecord(Base):
    __tablename__ = "retrain_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[str] = mapped_column(String(32), ForeignKey("incidents.incident_id"), index=True)
    target_version: Mapped[int] = mapped_column(Integer, nullable=False)
    class_names: Mapped[List[str]] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(32), default="RUNNING")  # RUNNING | PASSED | FAILED | ABORTED
    epochs_planned: Mapped[int] = mapped_column(Integer, default=15)
    backbone_lr: Mapped[float] = mapped_column(Float, default=3e-4)
    head_lr: Mapped[float] = mapped_column(Float, default=3e-3)
    final_loss: Mapped[float] = mapped_column(Float, default=0.0)
    base_4cls_acc: Mapped[float] = mapped_column(Float, default=0.0)
    new_cls_acc: Mapped[float] = mapped_column(Float, default=0.0)
    overall_acc: Mapped[float] = mapped_column(Float, default=0.0)
    gate_passed: Mapped[bool] = mapped_column(Boolean, default=False)
    gate_details: Mapped[str] = mapped_column(Text, default="")
    checkpoint_path: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    checkpoint_sha256: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class RetrainEpochRecord(Base):
    __tablename__ = "retrain_epochs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(Integer, ForeignKey("retrain_runs.id"), index=True)
    epoch: Mapped[int] = mapped_column(Integer, nullable=False)
    loss: Mapped[float] = mapped_column(Float, default=0.0)
    base_4cls_acc: Mapped[float] = mapped_column(Float, default=0.0)
    new_cls_acc: Mapped[float] = mapped_column(Float, default=0.0)
    overall_acc: Mapped[float] = mapped_column(Float, default=0.0)


class ModelVersionRecord(Base):
    __tablename__ = "model_versions"

    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    class_names: Mapped[List[str]] = mapped_column(JSON, default=list)
    checkpoint_path: Mapped[str] = mapped_column(String(256), nullable=False)
    sha256: Mapped[str] = mapped_column(String(128), default="")
    origin_source: Mapped[str] = mapped_column(String(64), default="BASE_4CLS")
    mitigation_families: Mapped[Dict[str, str]] = mapped_column(JSON, default=dict)
    fedeval_results: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class FLRoundRecordModel(Base):
    __tablename__ = "fl_rounds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    round_number: Mapped[int] = mapped_column(Integer, nullable=False)
    model_version: Mapped[int] = mapped_column(Integer, ForeignKey("model_versions.version"))
    participating_clients: Mapped[List[str]] = mapped_column(JSON, default=list)
    skipped_clients: Mapped[List[str]] = mapped_column(JSON, default=list)
    avg_loss: Mapped[float] = mapped_column(Float, default=0.0)
    global_acc: Mapped[float] = mapped_column(Float, default=0.0)
    macro_f1: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class XAIBenchmarkRecord(Base):
    __tablename__ = "xai_benchmarks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_batch_id: Mapped[str] = mapped_column(String(64), index=True)
    client_id: Mapped[str] = mapped_column(String(64), ForeignKey("clients.client_id"), index=True)
    domain: Mapped[str] = mapped_column(String(64), nullable=False)
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    samples: Mapped[int] = mapped_column(Integer, default=0)
    edge_threads: Mapped[int] = mapped_column(Integer, default=1)
    cloud_threads: Mapped[int] = mapped_column(Integer, default=4)
    fidelity_plus: Mapped[float] = mapped_column(Float, default=0.0)
    fidelity_minus: Mapped[float] = mapped_column(Float, default=0.0)
    sparsity: Mapped[float] = mapped_column(Float, default=0.0)
    hit_rate: Mapped[float] = mapped_column(Float, default=0.0)
    edge_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    cloud_compute_ms: Mapped[float] = mapped_column(Float, default=0.0)
    cloud_e2e_ms: Mapped[float] = mapped_column(Float, default=0.0)
    network_overhead_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
