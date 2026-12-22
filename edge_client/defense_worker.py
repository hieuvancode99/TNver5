"""Thread 1: Real-Time Defense Worker (BotnetGAT Inference + Dual-Space OOD + Hybrid XAI
+ Surgical Active Mitigation + Subgraph-Only Privacy Incident Reporter)."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import httpx
import torch
from torch_geometric.data import Data

from edge_client.health_monitor import EdgeHealthMonitor
from edge_client.iot_gateway import IoTGateway
from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import LocalGraphStore
from shared.anonymizer import SubgraphAnonymizer, deserialize_graph
from shared.config import CATEGORY_MAP
from shared.flow_extractor import LiveFlowGraphExtractor
from shared.schemas import (
    AlertTelemetryEvent,
    AnonymizedSubgraph,
    IncidentReportPayload,
    OODContext,
    SerializedGraph,
    TriggerType,
    utc_now_iso,
)
from shared.xai_engine import (
    compute_hybrid_rollout,
    compute_hybrid_xai,
    eval_subgraph_metrics,
    extract_important_subgraph,
    extract_top_source_ips,
)

logger = logging.getLogger("tnver5.defense")

# The client is isolated as soon as the Dual-Condition Trigger fires, but the Incident Report waits
# (bounded) until the OOD buffer holds several distinct traffic windows, so the Cloud Validation
# Gate can hold out whole windows that no victim trains on.
INCIDENT_MIN_OOD_WINDOWS = 3
INCIDENT_MAX_COLLECT_SECS = 6.0


class DefenseWorker:
    """Runs continuously on Edge Thread 1 without blocking Flower FL or Gateway I/O."""

    def __init__(
        self,
        client_id: str,
        domain: str,
        server_http_url: str,
        gateway: IoTGateway,
        model_store: ThreadSafeModelStore,
        health_monitor: EdgeHealthMonitor,
        flow_extractor: LiveFlowGraphExtractor,
        anonymizer: SubgraphAnonymizer,
        graph_store: Optional[LocalGraphStore] = None,
        on_local_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.client_id = client_id
        self.domain = domain
        self.server_http_url = server_http_url.rstrip("/")
        self.gateway = gateway
        self.model_store = model_store
        self.health_monitor = health_monitor
        self.flow_extractor = flow_extractor
        self.anonymizer = anonymizer
        self.graph_store = graph_store
        self.on_local_event = on_local_event

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Buffer of recent Unknown_OOD pruned subgraphs (5..10) ready for Incident Report
        self._ood_graph_buffer: Deque[Tuple[Data, torch.Tensor, SerializedGraph]] = deque(maxlen=10)
        self._recent_detections: Deque[Dict[str, Any]] = deque(maxlen=80)
        self._latest_xai_subgraph: Optional[Dict[str, Any]] = None
        self._last_alert_push_ts: float = 0.0
        # (trigger_type, telemetry at trigger, ood_ctx, trigger time) while the report collects windows
        self._pending_incident: Optional[Tuple[TriggerType, Any, OODContext, float]] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"defense-{self.client_id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def clear_ood_buffer(self) -> None:
        self._ood_graph_buffer.clear()
        self._pending_incident = None

    def get_recent_detections(self) -> List[Dict[str, Any]]:
        return list(self._recent_detections)

    def get_latest_subgraph(self) -> Optional[Dict[str, Any]]:
        return self._latest_xai_subgraph

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                graph = self.flow_extractor.pop_graph()
                if graph is not None and graph.num_edges > 0:
                    self._process_graph(graph)

                # Always evaluate Dual-Condition Trigger on live Gateway telemetry
                telemetry = self.gateway.get_telemetry()
                triggered, trigger_type, ood_ctx = self.health_monitor.evaluate_dual_condition(
                    telemetry
                )
                if triggered and trigger_type is not None and ood_ctx is not None:
                    self._pending_incident = (trigger_type, telemetry, ood_ctx, time.time())
                self._maybe_dispatch_pending_incident()
            except Exception as exc:
                logger.warning("[%s] Defense loop warning: %s", self.client_id, exc)

            self._stop_event.wait(0.25)

    def _maybe_dispatch_pending_incident(self) -> bool:
        """Send the pending Incident Report once the OOD buffer holds enough distinct windows
        (or the bounded collection time is over). Returns True if a report was dispatched."""
        if self._pending_incident is None:
            return False
        trig, trig_telemetry, trig_ctx, t0 = self._pending_incident
        if (
            len(self._ood_graph_buffer) < INCIDENT_MIN_OOD_WINDOWS
            and time.time() - t0 < INCIDENT_MAX_COLLECT_SECS
        ):
            return False
        self._pending_incident = None
        self._dispatch_incident_report(trig, trig_telemetry, trig_ctx)
        return True

    def _process_graph(self, graph: Data) -> None:
        snap = self.model_store.get_snapshot()
        pred_id, pred_name, confidence, ood_ctx = snap.ood_engine.score_graph(
            snap.model, graph, device=self.model_store.device
        )

        # L3/L4 Signature Trust: the Scapy sniffer's packet-counting rule has already
        # confirmed a Base-class attack (DoS / DDoS / Reconnaissance) for this window.
        # A sparse / low-density flood can push the window just outside the strict
        # Dual-Space OOD radius and get mislabeled Unknown_OOD, so we trust the rule and
        # treat it as In-Distribution. L7 attacks (injection, Slowloris, ...) carry no
        # such signature and still flow through the OOD -> Incident path unchanged.
        sig_class = getattr(graph, "l34_sig_class", None)
        if sig_class in CATEGORY_MAP and sig_class != "Normal" and (
            ood_ctx.is_ood or pred_name == "Normal"
        ):
            pred_id = CATEGORY_MAP[sig_class]
            pred_name = sig_class
            confidence = max(confidence, 0.90)
            ood_ctx.is_ood = False
            ood_ctx.nearest_class_id = pred_id
            ood_ctx.nearest_class_name = sig_class
            ood_ctx.ood_reason = f"l34_signature_trusted({sig_class})"

        # Case 1: Unknown Out-of-Distribution traffic -> DO NOT auto-mitigate!
        # Record OOD + prune Subgraph-Only Privacy sample for potential Incident Report
        if ood_ctx.is_ood:
            self.health_monitor.record_unknown_ood(ood_ctx)
            # Under OOD (unknown attack with no trained logit yet), use Baseline-Anchored Hybrid_Rollout
            edge_scores, lat_ms = compute_hybrid_rollout(
                snap.model, graph, device=self.model_store.device
            )
            pruned_sub, _ = extract_important_subgraph(graph, edge_scores, threshold=0.52)
            ser_graph = self.anonymizer.serialize_pruned_graph(
                pruned_sub, original_edge_count=graph.num_edges, add_dp_noise=True
            )
            self._ood_graph_buffer.append((graph, edge_scores, ser_graph))

            metrics = eval_subgraph_metrics(
                snap.model, graph, edge_scores, target_cls=pred_id, device=self.model_store.device
            )
            # Cloud-safe subgraph (0 raw/masked IP strings) vs Edge local view (masked IP + gateway title)
            anon_sub_cloud = self.anonymizer.anonymize_subgraph_view(
                graph,
                edge_scores,
                metrics,
                method="Hybrid_Rollout",
                latency_ms=lat_ms,
                predicted_class="Unknown_OOD",
                confidence=confidence,
                domain=self.domain,
                include_local_masked_ip=False,
                scaler_mean=self.flow_extractor.scaler_mean,
                scaler_scale=self.flow_extractor.scaler_scale,
            )
            anon_sub_local = self.anonymizer.anonymize_subgraph_view(
                graph,
                edge_scores,
                metrics,
                method="Hybrid_Rollout",
                latency_ms=lat_ms,
                predicted_class="Unknown_OOD",
                confidence=confidence,
                domain=self.domain,
                include_local_masked_ip=True,
                scaler_mean=self.flow_extractor.scaler_mean,
                scaler_scale=self.flow_extractor.scaler_scale,
            )
            self.gateway.record_attack_event("Unknown_OOD", "")
            self._latest_xai_subgraph = {
                "predicted_class": "Unknown_OOD",
                "nearest_class": ood_ctx.nearest_class_name,
                "confidence": confidence,
                "is_ood": True,
                "subgraph": anon_sub_local.model_dump(),
                "timestamp": utc_now_iso(),
            }
            det = {
                "timestamp": utc_now_iso(),
                "predicted_class": "Unknown_OOD",
                "nearest_class": ood_ctx.nearest_class_name,
                "confidence": round(confidence, 4),
                "is_ood": True,
                "mitigated": False,
                "behavior_dist": ood_ctx.behavior_distance,
                "cosine_dist": ood_ctx.cosine_distance,
                "reason": ood_ctx.ood_reason,
                "model_version": snap.version,
            }
            self._recent_detections.appendleft(det)
            self._emit_local({"type": "detection", "data": det, "subgraph": self._latest_xai_subgraph})
            self._maybe_post_alert(
                event_type="UNKNOWN_OOD",
                predicted_class="Unknown_OOD",
                is_ood=True,
                mitigated=False,
                confidence=confidence,
                subgraph=anon_sub_cloud,
                details={"ood_reason": ood_ctx.ood_reason, "behavior_dist": ood_ctx.behavior_distance},
            )
            return

        # Case 2: In-Distribution Known Attack (pred != Normal) -> Activate Surgical Active Mitigation!
        if pred_name != "Normal":
            # In-Distribution known attack: same fast Hybrid_Rollout as OOD windows (~4 ms CPU).
            # (Gradient x Input put ~0% of the score on the real attacker in live windows.)
            edge_scores, lat_ms = compute_hybrid_rollout(
                snap.model, graph, device=self.model_store.device
            )
            attacker_ips = extract_top_source_ips(
                graph, edge_scores, top_k=2, exclude_prefixes=("10.0.",)
            )
            mitigated = False
            explicit_fam = snap.mitigation_families.get(pred_name)
            for raw_ip in attacker_ips:
                self.gateway.add_mitigation(
                    raw_ip=raw_ip,
                    attack_class=pred_name,
                    confidence=confidence,
                    mitigation_family=explicit_fam,
                )
                mitigated = True
            self.gateway.record_attack_event(pred_name, attacker_ips[0] if attacker_ips else "")

            metrics = eval_subgraph_metrics(
                snap.model, graph, edge_scores, target_cls=pred_id, device=self.model_store.device
            )
            anon_sub_cloud = self.anonymizer.anonymize_subgraph_view(
                graph,
                edge_scores,
                metrics,
                method="Hybrid_Rollout",
                latency_ms=lat_ms,
                predicted_class=pred_name,
                confidence=confidence,
                domain=self.domain,
                include_local_masked_ip=False,
                scaler_mean=self.flow_extractor.scaler_mean,
                scaler_scale=self.flow_extractor.scaler_scale,
            )
            anon_sub_local = self.anonymizer.anonymize_subgraph_view(
                graph,
                edge_scores,
                metrics,
                method="Hybrid_Rollout",
                latency_ms=lat_ms,
                predicted_class=pred_name,
                confidence=confidence,
                domain=self.domain,
                include_local_masked_ip=True,
                scaler_mean=self.flow_extractor.scaler_mean,
                scaler_scale=self.flow_extractor.scaler_scale,
            )
            self._latest_xai_subgraph = {
                "predicted_class": pred_name,
                "confidence": confidence,
                "is_ood": False,
                "mitigated": mitigated,
                "subgraph": anon_sub_local.model_dump(),
                "timestamp": utc_now_iso(),
            }
            det = {
                "timestamp": utc_now_iso(),
                "predicted_class": pred_name,
                "confidence": round(confidence, 4),
                "is_ood": False,
                "mitigated": mitigated,
                "mitigated_sources": len(attacker_ips),
                "behavior_dist": ood_ctx.behavior_distance,
                "cosine_dist": ood_ctx.cosine_distance,
                "model_version": snap.version,
            }
            self._recent_detections.appendleft(det)
            self._emit_local({"type": "detection", "data": det, "subgraph": self._latest_xai_subgraph})
            self._maybe_post_alert(
                event_type="MITIGATED" if mitigated else "KNOWN_ATTACK",
                predicted_class=pred_name,
                is_ood=False,
                mitigated=mitigated,
                confidence=confidence,
                subgraph=anon_sub_cloud,
                details={
                    "mitigated_sources": len(attacker_ips),
                    "model_version": snap.version,
                    "mode": self.gateway.mitigation_mode,
                },
            )
            return

        # Case 3: Benign Normal traffic
        det = {
            "timestamp": utc_now_iso(),
            "predicted_class": "Normal",
            "confidence": round(confidence, 4),
            "is_ood": False,
            "mitigated": False,
            "behavior_dist": ood_ctx.behavior_distance,
            "cosine_dist": ood_ctx.cosine_distance,
            "model_version": snap.version,
        }
        self._recent_detections.appendleft(det)
        self._emit_local({"type": "detection", "data": det})

    def _dispatch_incident_report(
        self,
        trigger_type: TriggerType,
        telemetry,
        ood_ctx: OODContext,
    ) -> None:
        """Build Subgraph-Only Privacy IncidentReport (5-10 pruned anonymized graphs, 0 raw IPs)."""
        snap = self.model_store.get_snapshot()

        # Gather 5..10 pruned anonymized subgraphs from the OOD buffer
        buffered = list(self._ood_graph_buffer)
        if not buffered:
            # Flush whatever is in the extractor right now
            g_fallback = self.flow_extractor.pop_graph()
            if g_fallback is not None and g_fallback.num_edges > 0:
                sc, _ = compute_hybrid_rollout(snap.model, g_fallback, device=self.model_store.device)
                pruned, _ = extract_important_subgraph(g_fallback, sc)
                ser = self.anonymizer.serialize_pruned_graph(
                    pruned, original_edge_count=g_fallback.num_edges, add_dp_noise=True
                )
                buffered.append((g_fallback, sc, ser))

        # Run deep Hybrid XAI (Dual-Objective GNNExplainer + Hybrid_Rollout) on the representative OOD incident graph
        rep_graph, rep_scores, _ = buffered[-1]
        hybrid_scores, lat_ms = compute_hybrid_xai(
            snap.model,
            rep_graph,
            gnn_epochs=80,
            target_cls=ood_ctx.nearest_class_id,
            is_ood=True,
            device=self.model_store.device,
        )
        metrics = eval_subgraph_metrics(
            snap.model,
            rep_graph,
            hybrid_scores,
            target_cls=ood_ctx.nearest_class_id,
            device=self.model_store.device,
        )
        anon_sub = self.anonymizer.anonymize_subgraph_view(
            rep_graph,
            hybrid_scores,
            metrics,
            method="Hybrid_GNNExplainer_Rollout",
            latency_ms=lat_ms,
            predicted_class=f"Sự cố {trigger_type.value}",
            confidence=ood_ctx.confidence,
            domain=self.domain,
            include_local_masked_ip=False,
            scaler_mean=self.flow_extractor.scaler_mean,
            scaler_scale=self.flow_extractor.scaler_scale,
        )
        anon_sub_local = self.anonymizer.anonymize_subgraph_view(
            rep_graph,
            hybrid_scores,
            metrics,
            method="Hybrid_GNNExplainer_Rollout",
            latency_ms=lat_ms,
            predicted_class=f"Sự cố {trigger_type.value}",
            confidence=ood_ctx.confidence,
            domain=self.domain,
            include_local_masked_ip=True,
            scaler_mean=self.flow_extractor.scaler_mean,
            scaler_scale=self.flow_extractor.scaler_scale,
        )

        # Ensure 6..10 serialized pruned subgraphs (re-sample with independent DP noise if buffer < 6).
        # Each subgraph carries the index of its source OOD window: re-sampled copies share it.
        buffered = buffered[-10:]
        serialized_list: List[SerializedGraph] = [
            item[2].model_copy(update={"window_id": w_idx}) for w_idx, item in enumerate(buffered)
        ]
        while len(serialized_list) < 6 and buffered:
            w_idx = len(serialized_list) % len(buffered)
            g_src, sc_src, _ = buffered[w_idx]
            pruned_extra, _ = extract_important_subgraph(g_src, sc_src, threshold=0.40)
            extra = self.anonymizer.serialize_pruned_graph(
                pruned_extra, original_edge_count=g_src.num_edges, add_dp_noise=True
            )
            serialized_list.append(extra.model_copy(update={"window_id": w_idx}))
        n_windows = len({sg.window_id for sg in serialized_list})
        logger.info(
            "[%s] Incident %s: %d subgraphs from %d distinct OOD windows",
            self.client_id,
            trigger_type.value,
            len(serialized_list),
            n_windows,
        )

        # Persist local OOD subgraphs strictly on Edge so this client can participate in
        # Federated Client Retraining (Flower FCIL) once Server reviews & assigns the label.
        if self.graph_store is not None and serialized_list:
            local_ood_graphs = [deserialize_graph(sg) for sg in serialized_list[:10]]
            self.graph_store.save_pending_ood_graphs(
                local_ood_graphs, trigger_type=trigger_type.value
            )

        privacy_audit = self.anonymizer.build_privacy_audit(
            serialized_list, transfer_type="SUBGRAPH_ONLY_INCIDENT"
        )

        payload = IncidentReportPayload(
            client_id=self.client_id,
            domain=self.domain,
            trigger_type=trigger_type,
            model_version=snap.version,
            impact_telemetry=telemetry,
            ood_context=ood_ctx,
            anonymized_xai_subgraph=anon_sub,
            anonymized_graphs=serialized_list[:10],
            privacy_audit=privacy_audit,
        )

        self._latest_xai_subgraph = {
            "predicted_class": f"INCIDENT:{trigger_type.value}",
            "confidence": ood_ctx.confidence,
            "is_ood": True,
            "subgraph": anon_sub_local.model_dump(),
            "privacy_audit": privacy_audit.model_dump(),
            "timestamp": utc_now_iso(),
        }
        self._emit_local(
            {
                "type": "incident_dispatched",
                "trigger_type": trigger_type.value,
                "status": "AFFECTED_ISOLATED",
                "privacy_audit": privacy_audit.model_dump(),
                "subgraph": self._latest_xai_subgraph,
            }
        )

        try:
            with httpx.Client(timeout=10.0, trust_env=False) as client:
                resp = client.post(
                    f"{self.server_http_url}/api/incidents/report",
                    json=payload.model_dump(),
                )
                resp.raise_for_status()
                logger.info(
                    "[%s] Incident Report dispatched (%s) -> Server response: %s",
                    self.client_id,
                    trigger_type.value,
                    resp.json().get("incident_id"),
                )
        except Exception as exc:
            logger.error("[%s] Failed to send IncidentReport to Server: %s", self.client_id, exc)

    def _maybe_post_alert(
        self,
        event_type: str,
        predicted_class: str,
        is_ood: bool,
        mitigated: bool,
        confidence: float,
        subgraph: AnonymizedSubgraph,
        details: Dict[str, Any],
    ) -> None:
        now = time.time()
        if (now - self._last_alert_push_ts) < 1.2:
            return
        self._last_alert_push_ts = now
        ev = AlertTelemetryEvent(
            client_id=self.client_id,
            domain=self.domain,
            event_type=event_type,
            predicted_class=predicted_class,
            is_ood=is_ood,
            mitigated=mitigated,
            confidence=round(confidence, 4),
            subgraph=subgraph,
            details=details,
        )
        try:
            with httpx.Client(timeout=4.0, trust_env=False) as client:
                client.post(f"{self.server_http_url}/api/clients/alert", json=ev.model_dump())
        except Exception:
            pass

    def _emit_local(self, msg: Dict[str, Any]) -> None:
        if self.on_local_event:
            try:
                self.on_local_event(msg)
            except Exception:
                pass
