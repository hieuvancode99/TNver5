"""Pydantic v2 contracts shared between Cloud Server, Edge Clients, and CLI."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from shared.config import FCIL_DEFAULT_EPOCHS, FCIL_DEFAULT_FL_ROUNDS


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ClientStatus(str, Enum):
    HEALTHY = "HEALTHY"
    AFFECTED_ISOLATED = "AFFECTED_ISOLATED"
    RECOVERING = "RECOVERING"


class IncidentStatus(str, Enum):
    OPEN = "OPEN"
    ANALYZED = "ANALYZED"
    LABELED = "LABELED"
    RETRAINED = "RETRAINED"
    DEPLOYED = "DEPLOYED"
    RESOLVED = "RESOLVED"


class TriggerType(str, Enum):
    SERVICE_EXHAUSTION = "SERVICE_EXHAUSTION"
    BODY_BUFFER_EXHAUSTION = "BODY_BUFFER_EXHAUSTION"
    AUTH_LOCKOUT = "AUTH_LOCKOUT"
    AUTH_COMPROMISED = "AUTH_COMPROMISED"
    RESOURCE_SATURATION = "RESOURCE_SATURATION"
    ENDPOINT_ENUMERATION_ABUSE = "ENDPOINT_ENUMERATION_ABUSE"
    APP_INJECTION_PROBE = "APP_INJECTION_PROBE"
    HTTP_COMPUTE_FLOOD = "HTTP_COMPUTE_FLOOD"
    ZERODAY_ANOMALY = "ZERODAY_ANOMALY"


class MitigationEntry(BaseModel):
    ip_masked: str
    attack_class: str
    confidence: float
    mode: str = "surgical"
    blocked_count: int = 0
    since: str = Field(default_factory=utc_now_iso)
    last_hit_at: str = Field(default_factory=utc_now_iso)


class GatewayTelemetry(BaseModel):
    conn_pool_active: int = 0
    conn_pool_max: int = 24
    conn_pool_pct: float = 0.0
    conn_pool_high_secs: float = 0.0
    body_buffer_active: int = 0
    body_buffer_max: int = 16
    body_buffer_pct: float = 0.0
    body_buffer_high_secs: float = 0.0
    http_200_count: int = 0
    http_503_count: int = 0
    http_503_rate: float = 0.0
    auth_401_5s: int = 0
    account_locked: bool = False
    account_compromised: bool = False
    udp_queue_depth: int = 0
    udp_queue_max: int = 128
    telemetry_drop_pct: float = 0.0
    cpu_load_pct: float = 12.0
    cpu_high_secs: float = 0.0
    http_404_5s: int = 0
    http_404_rate_pct: float = 0.0
    injection_hits_5s: int = 0
    http_500_count: int = 0
    http_req_5s: int = 0
    mitigated_total: int = 0
    active_mitigations: List[MitigationEntry] = Field(default_factory=list)
    last_attack_ts: float = 0.0
    last_attack_class: str = ""
    last_attack_source_masked: str = ""
    alert_level: str = "HEALTHY"  # HEALTHY | DEFENDING | UNDER_ATTACK | ISOLATED
    seconds_since_attack: Optional[float] = None


class PrototypeEntry(BaseModel):
    class_id: int
    class_name: str
    embedding_centroid: List[float]
    cosine_radius: float
    behavior_centroid: List[float]
    behavior_radius: float
    sample_count: int = 0
    energy_mean: float = 0.0
    energy_std: float = 1.0


class PrototypeBankPayload(BaseModel):
    version: int = 1
    class_names: List[str]
    prototypes: List[PrototypeEntry]
    energy_threshold: float = -2.0
    entropy_threshold: float = 0.85


class AnonymizedNode(BaseModel):
    id: str
    role: str = "node"
    role_label: str = ""
    display_label: Optional[str] = None  # Local Edge UI only; always None when sent to Cloud
    out_ratio: float = 0.0
    in_ratio: float = 0.0
    importance: float = 0.0
    flow_count: int = 0


class AnonymizedEdge(BaseModel):
    source: str
    target: str
    importance: float
    is_important: bool = True
    proto_id: float = 0.0
    state_number: float = 0.0
    flow_count: int = 1
    protocol: str = "TCP"
    summary_tag: str = ""


class AnonymizedSubgraph(BaseModel):
    nodes: List[AnonymizedNode] = Field(default_factory=list)
    edges: List[AnonymizedEdge] = Field(default_factory=list)
    method: str = "Hybrid_GNNExplainer_Rollout"
    fidelity_plus: float = 0.0
    fidelity_minus: float = 0.0
    sparsity: float = 0.0
    hit_rate: Optional[float] = None
    latency_ms: float = 0.0
    important_edge_count: int = 0
    total_edge_count: int = 0
    explanation_vi: str = ""
    top_features: List[Dict[str, Any]] = Field(default_factory=list)


class PrivacyAuditMetrics(BaseModel):
    transfer_type: str = "SUBGRAPH_ONLY_INCIDENT"
    edges_original: int = 0
    edges_exported: int = 0
    edges_pruned_pct: float = 0.0
    dp_sigma: float = 0.05
    hmac_anonymized: bool = True
    raw_ips_leaked: int = 0
    payload_bytes_leaked: int = 0


class SerializedGraph(BaseModel):
    """Strictly numeric normalized PyG subgraph tensors (zero raw IP / zero payload)."""

    x: List[List[float]]
    edge_index: List[List[int]]
    edge_attr: List[List[float]]
    num_nodes: int
    num_edges: int
    original_edge_count: int = 0
    # Index of the OOD traffic window (within one incident) this subgraph was pruned from;
    # re-sampled copies of the same window share it, so the Cloud can hold out whole windows.
    window_id: int = 0


class OODContext(BaseModel):
    is_ood: bool = True
    cosine_distance: float = 0.0
    cosine_threshold: float = 0.0
    behavior_distance: float = 0.0
    behavior_threshold: float = 0.0
    energy: float = 0.0
    entropy: float = 0.0
    nearest_class_id: int = 0
    nearest_class_name: str = "Normal"
    confidence: float = 0.0
    ood_reason: str = ""


class IncidentReportPayload(BaseModel):
    client_id: str
    domain: str
    trigger_type: TriggerType
    model_version: int = 1
    impact_telemetry: GatewayTelemetry
    ood_context: OODContext
    anonymized_xai_subgraph: AnonymizedSubgraph
    anonymized_graphs: List[SerializedGraph] = Field(default_factory=list)
    privacy_audit: PrivacyAuditMetrics
    timestamp: str = Field(default_factory=utc_now_iso)


class FeatureZScore(BaseModel):
    feature: str
    incident_mean: float
    normal_mean: float
    normal_std: float
    z_score: float


class MitreMatch(BaseModel):
    profile_id: str
    attack_name: str
    mitre_id: str
    mitre_tactic: str
    feature_similarity: float
    impact_similarity: float
    match_score: float
    suggested_action: str  # CREATE_NEW_CLASS | MERGE_VARIANT | ZERO_DAY_CLUSTER
    existing_target_class: Optional[str] = None
    mitigation_family: str = "generic"


class RCAReport(BaseModel):
    incident_id: str
    client_id: str
    domain: str
    trigger_type: str
    root_cause_summary: str
    causal_chain: List[str]
    feature_zscores: List[FeatureZScore]
    mitre_matches: List[MitreMatch]
    recommended_action: str
    recommended_class_name: str
    recommended_mitigation_family: str = "generic"
    privacy_audit: PrivacyAuditMetrics
    xai_summary: Dict[str, Any] = Field(default_factory=dict)


class LabelIncidentRequest(BaseModel):
    class_name: Optional[str] = None
    existing_class: Optional[str] = None
    mitigation_family: Optional[str] = None


class RetrainRequest(BaseModel):
    epochs: int = Field(default=FCIL_DEFAULT_EPOCHS, ge=3, le=60)
    backbone_lr: float = Field(default=3e-4, gt=0.0, le=0.05)
    head_lr: float = Field(default=3e-3, gt=0.0, le=0.1)
    # Training runs only on the Edge Clients (Flower Federated FCIL); the Cloud never trains.
    retrain_mode: Literal["federated"] = "federated"
    fl_rounds: int = Field(default=FCIL_DEFAULT_FL_ROUNDS, ge=1, le=20)


class RetrainEpochMetric(BaseModel):
    epoch: int
    total_epochs: int
    loss: float
    base_4cls_acc: float
    new_cls_acc: float
    overall_acc: float


class RetrainResult(BaseModel):
    incident_id: str
    run_id: int
    target_version: int
    class_names: List[str]
    epochs_run: int
    final_loss: float
    base_4cls_acc: float
    new_cls_acc: float
    overall_acc: float
    gate_passed: bool
    gate_details: str
    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    merged_incident_ids: List[str] = Field(default_factory=list)
    retrain_mode: str = "federated"
    participating_clients: List[str] = Field(default_factory=list)
    fl_rounds_run: int = 0
    epoch_history: List[RetrainEpochMetric] = Field(default_factory=list)


class DeployRequest(BaseModel):
    version: int
    only_healthy: bool = True


class ClientDeployOutcome(BaseModel):
    client_id: str
    domain: str
    status: str
    action: str  # PUSH | SKIP | FAILED
    reason: str = ""
    model_version: int = 1
    fedeval_accuracy: Optional[float] = None
    fedeval_macro_f1: Optional[float] = None
    fedeval_num_graphs: Optional[int] = None
    transport: str = "flower_grpc"


class DeployResult(BaseModel):
    version: int
    class_names: List[str]
    sha256: str
    only_healthy: bool
    outcomes: List[ClientDeployOutcome]
    closed_incident_ids: List[str] = Field(default_factory=list)


class FLRoundRequest(BaseModel):
    rounds: int = Field(default=2, ge=1, le=20)
    local_epochs: int = Field(default=2, ge=1, le=10)


class FLRoundRecord(BaseModel):
    round_number: int
    model_version: int
    participating_clients: List[str]
    skipped_clients: List[str]
    avg_loss: float
    global_acc: float
    macro_f1: float


class AlertTelemetryEvent(BaseModel):
    client_id: str
    domain: str
    event_type: str  # KNOWN_ATTACK | UNKNOWN_OOD | MITIGATED | INCIDENT_TRIGGERED
    predicted_class: str
    is_ood: bool = False
    mitigated: bool = False
    confidence: float = 0.0
    subgraph: Optional[AnonymizedSubgraph] = None
    privacy_audit: Optional[PrivacyAuditMetrics] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class ClientRegistrationPayload(BaseModel):
    client_id: str
    domain: str
    display_name: str
    ui_port: int
    gateway_port: int
    model_version: int = 1
    class_names: List[str] = Field(default_factory=list)
    local_graph_count: int = 0
    status: ClientStatus = ClientStatus.HEALTHY


class ClientHeartbeatPayload(BaseModel):
    client_id: str
    status: ClientStatus
    model_version: int
    class_names: List[str]
    local_graph_count: int
    flower_connected: bool = False
    telemetry: GatewayTelemetry
    timestamp: str = Field(default_factory=utc_now_iso)


class XAIBenchmarkRow(BaseModel):
    client_id: str
    domain: str
    method: str  # GNNExplainer | Attention_Rollout
    samples: int
    fidelity_plus: float
    fidelity_minus: float
    sparsity: float
    hit_rate: float
    edge_latency_ms: float
    cloud_compute_ms: float
    cloud_e2e_ms: float
    network_overhead_ms: float
    speedup_compute_vs_edge: float
    speedup_e2e_vs_edge: float


class XAIBenchmarkSummary(BaseModel):
    run_batch_id: str
    samples_per_client: int
    edge_threads: int
    cloud_threads: int
    rows: List[XAIBenchmarkRow]
    timestamp: str = Field(default_factory=utc_now_iso)
