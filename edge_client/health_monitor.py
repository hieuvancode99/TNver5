"""Dual-Condition Incident Trigger & Edge Client Health State Machine."""
from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

from shared.config import (
    TRIGGER_404_BURST_5S,
    TRIGGER_404_RATE_PCT,
    TRIGGER_AUTH_401_5S,
    TRIGGER_BODY_BUFFER_PCT,
    TRIGGER_BODY_BUFFER_SECS,
    TRIGGER_CONN_POOL_PCT,
    TRIGGER_CONN_POOL_SECS,
    TRIGGER_CPU_HIGH_SECS,
    TRIGGER_CPU_LOAD_PCT,
    TRIGGER_HTTP_503_RATE,
    TRIGGER_HTTP_RPS_5S,
    TRIGGER_INJECTION_5S,
    TRIGGER_UDP_DROP_PCT,
)
from shared.schemas import ClientStatus, GatewayTelemetry, OODContext, TriggerType


class EdgeHealthMonitor:
    """Enforces Dual-Condition Trigger: [Real Gateway Impact] AND [Unknown_OOD Graph]."""

    def __init__(self, client_id: str, ood_recency_secs: float = 15.0) -> None:
        self.client_id = client_id
        self.ood_recency_secs = ood_recency_secs
        self._lock = threading.RLock()
        self._status: ClientStatus = ClientStatus.HEALTHY
        self._last_ood_ts: float = 0.0
        self._last_ood_ctx: Optional[OODContext] = None
        self._incident_reported: bool = False
        self._last_trigger_type: Optional[TriggerType] = None

    @property
    def status(self) -> ClientStatus:
        with self._lock:
            return self._status

    def set_status(self, new_status: ClientStatus) -> None:
        with self._lock:
            self._status = new_status
            if new_status == ClientStatus.HEALTHY:
                self._incident_reported = False
                self._last_ood_ts = 0.0
                self._last_ood_ctx = None
                self._last_trigger_type = None

    def is_healthy(self) -> bool:
        return self.status == ClientStatus.HEALTHY

    def is_isolated(self) -> bool:
        return self.status == ClientStatus.AFFECTED_ISOLATED

    def record_unknown_ood(self, ctx: OODContext) -> None:
        with self._lock:
            self._last_ood_ts = time.time()
            self._last_ood_ctx = ctx

    def has_recent_unknown_ood(self) -> bool:
        with self._lock:
            if self._last_ood_ts <= 0.0:
                return False
            return (time.time() - self._last_ood_ts) <= self.ood_recency_secs

    def get_last_ood_context(self) -> Optional[OODContext]:
        with self._lock:
            return self._last_ood_ctx

    def detect_gateway_impact(self, t: GatewayTelemetry) -> Optional[TriggerType]:
        """Evaluate all 7 real IoT Gateway outage/integrity conditions."""
        # 1. Slowloris Connection Pool Exhaustion
        if (
            (t.conn_pool_pct >= TRIGGER_CONN_POOL_PCT and t.conn_pool_high_secs >= TRIGGER_CONN_POOL_SECS)
            or (t.http_503_rate >= TRIGGER_HTTP_503_RATE and t.http_503_count >= 2)
        ):
            # Distinguish Slow POST body exhaustion vs HTTP compute flood vs Slowloris
            if t.body_buffer_pct >= TRIGGER_BODY_BUFFER_PCT:
                return TriggerType.BODY_BUFFER_EXHAUSTION
            if t.http_req_5s >= TRIGGER_HTTP_RPS_5S:
                return TriggerType.HTTP_COMPUTE_FLOOD
            return TriggerType.SERVICE_EXHAUSTION

        # 2. Slow POST Body Buffer Exhaustion
        if (
            t.body_buffer_pct >= TRIGGER_BODY_BUFFER_PCT
            and t.body_buffer_high_secs >= TRIGGER_BODY_BUFFER_SECS
        ):
            return TriggerType.BODY_BUFFER_EXHAUSTION

        # 3. Credential Brute Force / Compromise
        if t.account_compromised:
            return TriggerType.AUTH_COMPROMISED
        if t.account_locked or t.auth_401_5s >= TRIGGER_AUTH_401_5S:
            return TriggerType.AUTH_LOCKOUT

        # 4. UDP Sensor Telemetry Jamming / Flood
        if t.telemetry_drop_pct >= TRIGGER_UDP_DROP_PCT:
            return TriggerType.RESOURCE_SATURATION

        # 5. IoT App Injection / Integrity Breach (sqlmap / nikto)
        if t.injection_hits_5s >= TRIGGER_INJECTION_5S:
            return TriggerType.APP_INJECTION_PROBE

        # 6. API Endpoint Enumeration / 404 Fuzzing Storm (gobuster / ffuf)
        if t.http_404_5s >= TRIGGER_404_BURST_5S and t.http_404_rate_pct >= TRIGGER_404_RATE_PCT:
            return TriggerType.ENDPOINT_ENUMERATION_ABUSE

        # 7. HTTP Compute Flood (ab / wrk / siege)
        if t.http_req_5s >= TRIGGER_HTTP_RPS_5S and t.cpu_load_pct >= TRIGGER_CPU_LOAD_PCT:
            return TriggerType.HTTP_COMPUTE_FLOOD

        # 8. Generic Sustained CPU Saturation (Zero-Day resource abuse)
        if t.cpu_load_pct >= TRIGGER_CPU_LOAD_PCT and t.cpu_high_secs >= TRIGGER_CPU_HIGH_SECS:
            return TriggerType.RESOURCE_SATURATION

        return None

    def detect_training_pressure(self, t: GatewayTelemetry) -> Optional[TriggerType]:
        """Is the gateway still under attack load right now? Same thresholds as the trigger.

        Local FCIL training is refused while this returns a condition. The account flags
        (locked / compromised) are left out: they stay set until `socctl recover`, cost no CPU,
        and would otherwise block retraining an auth incident until after it is resolved.
        Brute force that is still running shows up through the 5 s `auth_401_5s` window.
        """
        return self.detect_gateway_impact(
            t.model_copy(update={"account_locked": False, "account_compromised": False})
        )

    def evaluate_dual_condition(
        self, telemetry: GatewayTelemetry
    ) -> Tuple[bool, Optional[TriggerType], Optional[OODContext]]:
        """Returns (should_trigger_incident, trigger_type, ood_context)."""
        with self._lock:
            if self._status != ClientStatus.HEALTHY or self._incident_reported:
                return False, None, None

            if not self.has_recent_unknown_ood():
                return False, None, None

            impact = self.detect_gateway_impact(telemetry)
            if impact is None:
                return False, None, None

            # Dual condition satisfied! Isolate client immediately (NO local FL training!)
            self._status = ClientStatus.AFFECTED_ISOLATED
            self._incident_reported = True
            self._last_trigger_type = impact
            return True, impact, self._last_ood_ctx
