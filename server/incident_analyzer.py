"""Server-Side Root Cause Analysis (RCA) + MITRE ATT&CK Threat Intelligence Matcher."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from data_pipeline.csv_to_graphs import load_dataset_manifest
from shared.config import (
    EDGE_FEATURE_COLS,
    STATE_APP_INJECTION_500,
    STATE_AUTH_BRUTEFORCE,
    STATE_ENDPOINT_FUZZING_404,
    STATE_HTTP_COMPUTE_FLOOD,
    STATE_SLOW_POST_BODY,
    STATE_SLOWLORIS_HALFOPEN,
    STATE_UDP_QUEUE_OVERFLOW,
)
from shared.schemas import (
    FeatureZScore,
    GatewayTelemetry,
    IncidentReportPayload,
    MitreMatch,
    PrivacyAuditMetrics,
    RCAReport,
    TriggerType,
)


# Reference MITRE ATT&CK knowledge base: 7 Unknown Kali attack profiles + 3 Base attack variants
# `raw_signature` is expressed in raw UNSW feature space and dynamically standardized using dataset_manifest!
MITRE_PROFILES: List[Dict[str, Any]] = [
    {
        "profile_id": "slowloris_t1499_001",
        "attack_name": "SlowHTTP_Slowloris",
        "suggested_short_name": "Slowloris",
        "mitre_id": "T1499.001",
        "mitre_tactic": "Impact — OS Exhaustion Flood (Slow HTTP Headers)",
        "is_base_class": False,
        "mitigation_family": "slowloris",
        "expected_triggers": {TriggerType.SERVICE_EXHAUSTION.value},
        # [proto, stddev, N_Src, min, state, mean, N_Dst, drate, srate, max]
        "raw_signature": [3.0, 3.2, 85.0, 4.0, STATE_SLOWLORIS_HALFOPEN, 10.0, 85.0, 0.0, 0.25, 14.5],
        "key_features": ["state_number", "mean", "max", "stddev", "N_IN_Conn_P_DstIP"],
    },
    {
        "profile_id": "slowpost_t1499_002",
        "attack_name": "SlowHTTP_PostBody",
        "suggested_short_name": "SlowPostBody",
        "mitre_id": "T1499.002",
        "mitre_tactic": "Impact — Service Exhaustion Flood (Slow HTTP POST / R-U-Dead-Yet)",
        "is_base_class": False,
        "mitigation_family": "slow_post",
        "expected_triggers": {TriggerType.BODY_BUFFER_EXHAUSTION.value, TriggerType.SERVICE_EXHAUSTION.value},
        "raw_signature": [3.0, 1.35, 65.0, 2.5, STATE_SLOW_POST_BODY, 8.0, 80.0, 0.05, 1.8, 10.5],
        "key_features": ["state_number", "mean", "max", "N_IN_Conn_P_DstIP"],
    },
    {
        "profile_id": "bruteforce_t1110",
        "attack_name": "Credential_BruteForce",
        "suggested_short_name": "BruteForce",
        "mitre_id": "T1110",
        "mitre_tactic": "Credential Access — Brute Force (/iot/login)",
        "is_base_class": False,
        "mitigation_family": "bruteforce",
        "expected_triggers": {TriggerType.AUTH_LOCKOUT.value, TriggerType.AUTH_COMPROMISED.value},
        "raw_signature": [3.0, 0.015, 120.0, 0.002, STATE_AUTH_BRUTEFORCE, 0.015, 130.0, 180.0, 210.0, 0.05],
        "key_features": ["state_number", "N_IN_Conn_P_SrcIP", "drate", "N_IN_Conn_P_DstIP"],
    },
    {
        "profile_id": "udp_flood_t1498_002",
        "attack_name": "UDP_Telemetry_Flood",
        "suggested_short_name": "UDPFlood",
        "mitre_id": "T1498.002",
        "mitre_tactic": "Impact — Direct Network Flood (UDP Sensor Queue Jamming)",
        "is_base_class": False,
        "mitigation_family": "udp_flood",
        "expected_triggers": {TriggerType.RESOURCE_SATURATION.value},
        "raw_signature": [4.0, 0.0005, 180.0, 0.0001, STATE_UDP_QUEUE_OVERFLOW, 0.0004, 210.0, 0.0, 22000.0, 0.001],
        "key_features": ["proto", "state_number", "N_IN_Conn_P_DstIP", "srate"],
    },
    {
        "profile_id": "api_fuzzing_t1595_003",
        "attack_name": "API_Endpoint_Fuzzing",
        "suggested_short_name": "EndpointFuzzing",
        "mitre_id": "T1595.003",
        "mitre_tactic": "Reconnaissance — Wordlist Scanning / Directory Fuzzing",
        "is_base_class": False,
        "mitigation_family": "fuzzing",
        "expected_triggers": {TriggerType.ENDPOINT_ENUMERATION_ABUSE.value},
        "raw_signature": [3.0, 0.002, 145.0, 0.001, STATE_ENDPOINT_FUZZING_404, 0.003, 150.0, 120.0, 155.0, 0.006],
        "key_features": ["state_number", "N_IN_Conn_P_SrcIP", "drate"],
    },
    {
        "profile_id": "app_injection_t1190",
        "attack_name": "IoT_App_Injection",
        "suggested_short_name": "AppInjection",
        "mitre_id": "T1190",
        "mitre_tactic": "Initial Access — Exploit Public-Facing IoT App (SQLi / CMDi / LFI)",
        "is_base_class": False,
        "mitigation_family": "injection",
        "expected_triggers": {TriggerType.APP_INJECTION_PROBE.value},
        "raw_signature": [3.0, 1.85, 75.0, 0.08, STATE_APP_INJECTION_500, 0.45, 105.0, 12.0, 18.0, 1.65],
        "key_features": ["state_number", "stddev", "N_IN_Conn_P_DstIP"],
    },
    {
        "profile_id": "http_flood_t1499_003",
        "attack_name": "HTTP_Compute_Flood",
        "suggested_short_name": "HTTPFlood",
        "mitre_id": "T1499.003",
        "mitre_tactic": "Impact — Application Exhaustion Flood (L7 HTTP Request Burst)",
        "is_base_class": False,
        "mitigation_family": "http_flood",
        "expected_triggers": {TriggerType.HTTP_COMPUTE_FLOOD.value, TriggerType.SERVICE_EXHAUSTION.value},
        "raw_signature": [3.0, 0.008, 200.0, 0.001, STATE_HTTP_COMPUTE_FLOOD, 0.003, 210.0, 1800.0, 2100.0, 0.01],
        "key_features": ["state_number", "drate", "N_IN_Conn_P_SrcIP", "N_IN_Conn_P_DstIP"],
    },
    # Base 3 known attack classes (for variant detection / merge suggestions)
    {
        "profile_id": "base_ddos_t1498",
        "attack_name": "DDoS",
        "suggested_short_name": "DDoS",
        "mitre_id": "T1498",
        "mitre_tactic": "Impact — Network Denial of Service (Base Variant)",
        "is_base_class": True,
        "mitigation_family": "http_flood",
        "expected_triggers": {TriggerType.RESOURCE_SATURATION.value},
        "raw_signature": [3.5, 0.94, 82.0, 1.32, 3.06, 2.57, 100.0, 0.006, 0.52, 3.37],
        "key_features": ["N_IN_Conn_P_DstIP", "mean", "max"],
    },
    {
        "profile_id": "base_dos_t1499",
        "attack_name": "DoS",
        "suggested_short_name": "DoS",
        "mitre_id": "T1499",
        "mitre_tactic": "Impact — Endpoint Denial of Service (Base Variant)",
        "is_base_class": True,
        "mitigation_family": "http_flood",
        "expected_triggers": {TriggerType.SERVICE_EXHAUSTION.value},
        "raw_signature": [3.63, 0.86, 85.0, 0.77, 3.31, 2.01, 85.0, 0.004, 0.47, 2.82],
        "key_features": ["N_IN_Conn_P_SrcIP", "mean", "max"],
    },
    {
        "profile_id": "base_recon_t1595",
        "attack_name": "Reconnaissance",
        "suggested_short_name": "Reconnaissance",
        "mitre_id": "T1595",
        "mitre_tactic": "Reconnaissance — Active Scanning (Base Variant)",
        "is_base_class": True,
        "mitigation_family": "fuzzing",
        "expected_triggers": {TriggerType.ENDPOINT_ENUMERATION_ABUSE.value},
        "raw_signature": [2.96, 0.001, 64.0, 0.025, 2.29, 0.026, 84.0, 12.76, 76.25, 0.027],
        "key_features": ["N_IN_Conn_P_DstIP", "drate"],
    },
]


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    sim = float(np.dot(a, b) / (na * nb))
    # Map [-1, 1] -> [0, 1]
    return float(np.clip((sim + 1.0) * 0.5, 0.0, 1.0))


def _impact_similarity(
    trigger_type: str, telemetry: GatewayTelemetry, profile: Dict[str, Any]
) -> float:
    pid = profile["profile_id"]
    score = 0.15
    if trigger_type in profile["expected_triggers"]:
        score += 0.55

    if pid == "slowloris_t1499_001":
        if telemetry.conn_pool_pct >= 75.0 or telemetry.http_503_count >= 1:
            score += 0.30
    elif pid == "slowpost_t1499_002":
        if telemetry.body_buffer_pct >= 70.0:
            score += 0.30
    elif pid == "bruteforce_t1110":
        if telemetry.account_locked or telemetry.account_compromised or telemetry.auth_401_5s >= 10:
            score += 0.30
    elif pid == "udp_flood_t1498_002":
        if telemetry.telemetry_drop_pct >= 30.0 or telemetry.udp_queue_depth >= 80:
            score += 0.30
    elif pid == "api_fuzzing_t1595_003":
        if telemetry.http_404_5s >= 20 or telemetry.http_404_rate_pct >= 50.0:
            score += 0.30
    elif pid == "app_injection_t1190":
        if telemetry.injection_hits_5s >= 4 or telemetry.http_500_count >= 4:
            score += 0.30
    elif pid == "http_flood_t1499_003":
        if telemetry.http_req_5s >= 50 or telemetry.cpu_load_pct >= 85.0:
            score += 0.30

    return float(min(1.0, score))


class IncidentAnalyzer:
    """Computes RCA feature Z-scores, causal narratives, and MITRE ATT&CK MatchScores."""

    def __init__(self, manifest: Optional[Dict[str, Any]] = None) -> None:
        self._manifest = manifest or load_dataset_manifest() or {}

    def reload_manifest(self, manifest: Optional[Dict[str, Any]] = None) -> None:
        self._manifest = manifest or load_dataset_manifest() or {}

    def _get_normal_stats(self) -> Dict[str, Dict[str, float]]:
        stats = self._manifest.get("normal_feature_stats")
        if stats:
            return stats
        return {col: {"mean": 0.0, "std": 1.0} for col in EDGE_FEATURE_COLS}

    def _get_ref_scaler(self) -> tuple[np.ndarray, np.ndarray]:
        ref = self._manifest.get("reference_scaler")
        if ref and "mean" in ref and "scale" in ref:
            mean = np.array(ref["mean"], dtype=np.float32)
            scale = np.array(ref["scale"], dtype=np.float32)
            scale = np.where(scale < 1e-6, 1.0, scale)
            return mean, scale
        from shared.flow_extractor import DEFAULT_SCALER_MEAN, DEFAULT_SCALER_SCALE

        return DEFAULT_SCALER_MEAN, DEFAULT_SCALER_SCALE

    def analyze(self, incident_id: str, report: IncidentReportPayload) -> RCAReport:
        # 1. Aggregate mean standardized 10-feature vector from the anonymized pruned subgraphs
        edge_rows: List[np.ndarray] = []
        for g in report.anonymized_graphs:
            if g.edge_attr:
                edge_rows.append(np.array(g.edge_attr, dtype=np.float32))
        if edge_rows:
            all_edges = np.concatenate(edge_rows, axis=0)
            inc_mean = all_edges.mean(axis=0)
        else:
            inc_mean = np.zeros(len(EDGE_FEATURE_COLS), dtype=np.float32)

        # 2. Compute Z-scores against Normal baseline
        norm_stats = self._get_normal_stats()
        zscores: List[FeatureZScore] = []
        for idx, col in enumerate(EDGE_FEATURE_COLS):
            nm = float(norm_stats.get(col, {}).get("mean", 0.0))
            ns = max(0.25, float(norm_stats.get(col, {}).get("std", 1.0)))
            im = float(inc_mean[idx])
            z = (im - nm) / ns
            zscores.append(
                FeatureZScore(
                    feature=col,
                    incident_mean=round(im, 4),
                    normal_mean=round(nm, 4),
                    normal_std=round(ns, 4),
                    z_score=round(z, 3),
                )
            )
        zscores_sorted = sorted(zscores, key=lambda item: abs(item.z_score), reverse=True)

        # 3. Score against MITRE ATT&CK knowledge base:
        # MatchScore(r, k) = 0.6 * Sim_feature(f_r, f_k) + 0.4 * Sim_impact(s_r, s_k)
        ref_mean, ref_scale = self._get_ref_scaler()
        norm_vec = np.array(
            [float(norm_stats.get(c, {}).get("mean", 0.0)) for c in EDGE_FEATURE_COLS],
            dtype=np.float32,
        )
        inc_delta = inc_mean - norm_vec

        matches: List[MitreMatch] = []
        for prof in MITRE_PROFILES:
            raw_sig = np.array(prof["raw_signature"], dtype=np.float32)
            std_sig = np.clip((raw_sig - ref_mean) / ref_scale, -12.0, 20.0)
            prof_delta = std_sig - norm_vec

            # Combine directional cosine similarity & Gaussian RBF proximity on state_number + delta
            cos_s = _cosine_sim(inc_delta, prof_delta)
            state_diff = abs(float(inc_mean[4] - std_sig[4]))
            state_prox = float(np.exp(-0.35 * state_diff))
            sim_feat = float(np.clip(0.55 * cos_s + 0.45 * state_prox, 0.0, 1.0))
            sim_imp = _impact_similarity(report.trigger_type.value, report.impact_telemetry, prof)
            match_score = round(0.6 * sim_feat + 0.4 * sim_imp, 4)

            if prof["is_base_class"]:
                action = "MERGE_VARIANT" if match_score >= 0.72 else "CREATE_NEW_CLASS"
                existing_target = prof["attack_name"]
            else:
                action = "CREATE_NEW_CLASS" if match_score >= 0.55 else "ZERO_DAY_CLUSTER"
                existing_target = None

            matches.append(
                MitreMatch(
                    profile_id=prof["profile_id"],
                    attack_name=prof["attack_name"],
                    mitre_id=prof["mitre_id"],
                    mitre_tactic=prof["mitre_tactic"],
                    feature_similarity=round(sim_feat, 4),
                    impact_similarity=round(sim_imp, 4),
                    match_score=match_score,
                    suggested_action=action,
                    existing_target_class=existing_target,
                    mitigation_family=prof["mitigation_family"],
                )
            )

        matches.sort(key=lambda m: m.match_score, reverse=True)
        top = matches[0]
        top_prof = next(p for p in MITRE_PROFILES if p["profile_id"] == top.profile_id)

        if top.match_score < 0.55:
            rec_action = "ZERO_DAY_CLUSTER"
            rec_name = f"ZeroDay_{incident_id.replace('-', '_')}"
            rec_fam = "generic"
        else:
            rec_action = top.suggested_action
            rec_name = top_prof["suggested_short_name"]
            rec_fam = top.mitigation_family

        # 4. Build causal chain & XAI summary
        t = report.impact_telemetry
        top3_feats = ", ".join(f"{z.feature} (Z={z.z_score:+.2f})" for z in zscores_sorted[:3])
        symptom_str = self._describe_symptom(report.trigger_type.value, t)
        xai = report.anonymized_xai_subgraph

        causal_chain = [
            f"[1. OOD Escape] {report.client_id} ({report.domain}) observed traffic outside Base 4-Class prototypes "
            f"(Beh L2={report.ood_context.behavior_distance:.2f} > r={report.ood_context.behavior_threshold:.2f}, "
            f"Cos={report.ood_context.cosine_distance:.3f}).",
            f"[2. Feature Shift] Top anomalous graph edge features vs Normal baseline: {top3_feats}.",
            f"[3. XAI Subgraph] Isolated {xai.important_edge_count}/{xai.total_edge_count} malicious edges "
            f"(Fidelity+={xai.fidelity_plus:.3f}, Sparsity={xai.sparsity:.1f}%) with Subgraph-Only Privacy "
            f"({report.privacy_audit.edges_pruned_pct:.1f}% benign edges pruned, 0 raw IPs).",
            f"[4. Real Gateway Impact] Unblocked unknown flow caused {report.trigger_type.value}: {symptom_str}.",
            f"[5. Threat Intel Match] Top MITRE match: {top.attack_name} [{top.mitre_id}] "
            f"(MatchScore={top.match_score:.3f} -> {rec_action}).",
        ]

        summary = (
            f"Incident {incident_id} on {report.client_id} ({report.domain}) triggered by "
            f"{report.trigger_type.value}. Highest MITRE correlation: {top.attack_name} [{top.mitre_id}] "
            f"({top.match_score * 100:.1f}%). Recommended action: {rec_action} as '{rec_name}'."
        )

        return RCAReport(
            incident_id=incident_id,
            client_id=report.client_id,
            domain=report.domain,
            trigger_type=report.trigger_type.value,
            root_cause_summary=summary,
            causal_chain=causal_chain,
            feature_zscores=zscores_sorted,
            mitre_matches=matches[:6],
            recommended_action=rec_action,
            recommended_class_name=rec_name,
            recommended_mitigation_family=rec_fam,
            privacy_audit=report.privacy_audit,
            xai_summary={
                "method": xai.method,
                "nodes": len(xai.nodes),
                "edges": len(xai.edges),
                "important_edges": xai.important_edge_count,
                "fidelity_plus": xai.fidelity_plus,
                "fidelity_minus": xai.fidelity_minus,
                "sparsity": xai.sparsity,
                "latency_ms": xai.latency_ms,
                "top_suspect_nodes": [n.id for n in xai.nodes if n.role == "suspect_src"][:5],
            },
        )

    @staticmethod
    def _describe_symptom(trigger_type: str, t: GatewayTelemetry) -> str:
        if trigger_type == TriggerType.SERVICE_EXHAUSTION.value:
            return f"Connection Pool {t.conn_pool_active}/{t.conn_pool_max} ({t.conn_pool_pct}%), HTTP 503={t.http_503_count} ({t.http_503_rate}%)"
        if trigger_type == TriggerType.BODY_BUFFER_EXHAUSTION.value:
            return f"Upload Body Buffer {t.body_buffer_active}/{t.body_buffer_max} ({t.body_buffer_pct}%), HTTP 503={t.http_503_count}"
        if trigger_type in (TriggerType.AUTH_LOCKOUT.value, TriggerType.AUTH_COMPROMISED.value):
            return f"Auth 401/5s={t.auth_401_5s}, account_locked={t.account_locked}, compromised={t.account_compromised}"
        if trigger_type == TriggerType.RESOURCE_SATURATION.value:
            return f"UDP Drop={t.telemetry_drop_pct}%, UDP Queue={t.udp_queue_depth}/{t.udp_queue_max}, CPU={t.cpu_load_pct}%"
        if trigger_type == TriggerType.ENDPOINT_ENUMERATION_ABUSE.value:
            return f"404 Storm={t.http_404_5s}/5s ({t.http_404_rate_pct}%), API quota exhausted"
        if trigger_type == TriggerType.APP_INJECTION_PROBE.value:
            return f"Injection hits/5s={t.injection_hits_5s}, HTTP 500 Integrity Errors={t.http_500_count}"
        if trigger_type == TriggerType.HTTP_COMPUTE_FLOOD.value:
            return f"HTTP req/5s={t.http_req_5s}, CPU={t.cpu_load_pct}%, HTTP 503={t.http_503_count}"
        return f"Pool={t.conn_pool_pct}%, CPU={t.cpu_load_pct}%, Drop={t.telemetry_drop_pct}%"
