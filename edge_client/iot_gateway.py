"""Real Bounded IoT Gateway Service (TCP HTTP/1.1 + UDP Sensor Queue) with 7 Kali Attack Surfaces
and Surgical Active Mitigation.

Runs smoothly on Windows/Linux without Admin/Npcap privileges.
"""
from __future__ import annotations

import asyncio
import base64
import json
import random
import re
import time
import urllib.parse
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from shared.config import (
    GATEWAY_BODY_BUFFER_MAX,
    GATEWAY_CONN_POOL_MAX,
    GATEWAY_UDP_QUEUE_MAX,
    MITIGATION_MODE,
    STATE_APP_INJECTION_500,
    STATE_AUTH_BRUTEFORCE,
    STATE_ENDPOINT_FUZZING_404,
    STATE_HTTP_COMPUTE_FLOOD,
    STATE_NORMAL_CON,
    STATE_RECON_SCAN,
    STATE_SLOW_POST_BODY,
    STATE_SLOWLORIS_HALFOPEN,
    STATE_UDP_QUEUE_OVERFLOW,
)
from shared.flow_extractor import FlowRecord
from shared.schemas import GatewayTelemetry, MitigationEntry, utc_now_iso

# Detection regexes for real SQLi / CMDi / Path Traversal / XSS probes on /iot/query & /iot/config
INJECTION_PATTERNS = re.compile(
    r"(union\s+select|'\s*or\s*['\d]|--\s*$|;\s*(cat|ls|id|whoami|wget|curl|sh|bash)\b|"
    r"\.\./|\.\.\\|<script|sleep\s*\(|benchmark\s*\(|/etc/passwd|cmd\.exe|xp_cmdshell)",
    re.IGNORECASE,
)

# Valid IoT admin credential & deliberately weak credential for compromise detection
VALID_USERNAME = "iot_admin"
VALID_PASSWORD = "TNver5_Strong!2026"
WEAK_COMPROMISE_PASSWORDS = {"admin", "123456", "password", "root"}


def _mask_ip_display(ip: str) -> str:
    parts = ip.split(".")
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.***.{parts[3]}"
    return ip[:6] + "***"


@dataclass
class ActiveMitigationRule:
    raw_ip: str
    attack_class: str
    mitigation_family: str  # slowloris | slow_post | bruteforce | udp_flood | fuzzing | recon | injection | http_flood | generic
    confidence: float
    mode: str = MITIGATION_MODE
    since: str = field(default_factory=utc_now_iso)
    last_hit_at: str = field(default_factory=utc_now_iso)
    last_hit_ts: float = field(default_factory=time.time)
    blocked_count: int = 0
    _rate_tokens: Deque[float] = field(default_factory=lambda: deque(maxlen=64))

    def record_hit(self, count: int = 1) -> None:
        self.blocked_count += count
        self.last_hit_ts = time.time()
        self.last_hit_at = utc_now_iso()

    def to_schema(self) -> MitigationEntry:
        return MitigationEntry(
            ip_masked=_mask_ip_display(self.raw_ip),
            attack_class=self.attack_class,
            confidence=round(self.confidence, 4),
            mode=self.mode,
            blocked_count=self.blocked_count,
            since=self.since,
            last_hit_at=self.last_hit_at,
        )


def infer_mitigation_family(attack_class: str, explicit_family: Optional[str] = None) -> str:
    if explicit_family and explicit_family != "generic":
        return explicit_family
    low = attack_class.lower()
    if "slowloris" in low or ("slow" in low and "header" in low):
        return "slowloris"
    if "slow" in low and ("post" in low or "body" in low or "rudy" in low):
        return "slow_post"
    if "brute" in low or "hydra" in low or "cred" in low or "login" in low or "auth" in low:
        return "bruteforce"
    if "udp" in low or "jam" in low or "telemetry_flood" in low:
        return "udp_flood"
    if "fuzz" in low or "dir" in low or "gobuster" in low or "enum" in low or "404" in low:
        return "fuzzing"
    if "recon" in low or "scan" in low or "nmap" in low:
        return "recon"
    if "inject" in low or "sql" in low or "cmd" in low or "traversal" in low or "nikto" in low:
        return "injection"
    if "http" in low or "compute" in low or "l7" in low or "ddos" in low or "dos" in low:
        return "http_flood"
    if "slow" in low:
        return "slowloris"
    return "generic"


class _UDPReceiverProtocol(asyncio.DatagramProtocol):
    def __init__(self, gateway: "IoTGateway") -> None:
        self.gateway = gateway

    def datagram_received(self, data: bytes, addr: Tuple[str, int]) -> None:
        self.gateway._handle_udp_datagram(data, addr[0])


class IoTGateway:
    """Bounded TCP HTTP/1.1 + UDP IoT Gateway producing real outages & real Active Mitigation."""

    def __init__(
        self,
        client_id: str,
        domain: str,
        subnet_prefix: str = "10.0.1",
        host: str = "0.0.0.0",
        port: int = 9001,
        conn_pool_max: int = GATEWAY_CONN_POOL_MAX,
        body_buffer_max: int = GATEWAY_BODY_BUFFER_MAX,
        udp_queue_max: int = GATEWAY_UDP_QUEUE_MAX,
        mitigation_mode: str = MITIGATION_MODE,
        flow_callback: Optional[Callable[[FlowRecord], None]] = None,
        model_version_getter: Optional[Callable[[], int]] = None,
    ) -> None:
        self.client_id = client_id
        self.domain = domain
        self.subnet_prefix = subnet_prefix
        self.gateway_ip = f"{subnet_prefix}.1"
        self.host = host
        self.port = port
        self.conn_pool_max = conn_pool_max
        self.body_buffer_max = body_buffer_max
        self.udp_queue_max = udp_queue_max
        self.mitigation_mode = mitigation_mode
        self._flow_callback = flow_callback
        self._model_version_getter = model_version_getter

        # Real bounded TCP Connection Pool & Upload Body Buffer tracking
        self._active_pool_writers: Dict[asyncio.StreamWriter, Tuple[str, float, bool]] = {}
        self._active_body_writers: Dict[asyncio.StreamWriter, Tuple[str, float]] = {}
        self._per_ip_conn_counts: Dict[str, int] = {}

        # Sliding 5-second event trackers
        self._http_status_window: Deque[Tuple[float, int]] = deque(maxlen=600)
        self._auth_401_window: Deque[float] = deque(maxlen=400)
        self._http_404_window: Deque[float] = deque(maxlen=400)
        self._injection_window: Deque[float] = deque(maxlen=200)
        self._http_req_window: Deque[float] = deque(maxlen=1000)
        self._tcp_probe_window: Dict[str, Deque[float]] = {}

        # Cumulative counters
        self.http_200_count: int = 0
        self.http_503_count: int = 0
        self.http_500_count: int = 0
        self.account_locked: bool = False
        self.account_compromised: bool = False
        self._lockout_until: float = 0.0

        # Real bounded UDP Sensor Queue & drop tracking
        self._udp_queue: Deque[Tuple[float, str, int]] = deque()
        self._udp_events_window: Deque[Tuple[float, bool]] = deque(maxlen=2000)  # (ts, dropped)
        self._udp_per_ip_burst: Dict[str, int] = {}

        # Duration timers for sustained resource exhaustion
        self._pool_high_since: Optional[float] = None
        self._body_high_since: Optional[float] = None
        self._cpu_high_since: Optional[float] = None
        self._cpu_load_pct: float = 12.5

        # Active Mitigation Blocklist (raw IP -> rule) & Live Attack Alert state
        self.mitigation_rules: Dict[str, ActiveMitigationRule] = {}
        self.mitigated_total: int = 0
        self._last_attack_ts: float = 0.0
        self._last_attack_class: str = ""
        self._last_attack_source_masked: str = ""

        # Runtime handles
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._tcp_server: Optional[asyncio.AbstractServer] = None
        self._udp_transport: Optional[asyncio.DatagramTransport] = None
        self._bg_tasks: List[asyncio.Task] = []
        self._running: bool = False
        self.bound_port: int = port

    async def start(self) -> int:
        if self._running:
            return self.bound_port
        loop = asyncio.get_running_loop()
        self._loop = loop
        attempts = 12 if self.port == 0 else 1
        last_exc: Optional[Exception] = None
        for _ in range(attempts):
            tcp_srv = await asyncio.start_server(
                self._handle_tcp_connection,
                host=self.host,
                port=self.port,
                backlog=256,
            )
            bound = int(tcp_srv.sockets[0].getsockname()[1])
            try:
                udp_tr, _ = await loop.create_datagram_endpoint(
                    lambda: _UDPReceiverProtocol(self),
                    local_addr=(self.host, bound),
                )
                self._tcp_server = tcp_srv
                self._udp_transport = udp_tr
                self.bound_port = bound
                last_exc = None
                break
            except OSError as exc:
                last_exc = exc
                tcp_srv.close()
                try:
                    await asyncio.wait_for(tcp_srv.wait_closed(), timeout=0.5)
                except Exception:
                    pass
        if last_exc is not None:
            raise last_exc

        self._running = True
        self._bg_tasks = [
            asyncio.create_task(self._udp_drain_and_metrics_loop()),
            asyncio.create_task(self._benign_iot_heartbeat_loop()),
            asyncio.create_task(self._slow_connection_telemetry_loop()),
        ]
        return self.bound_port

    async def stop(self) -> None:
        self._running = False
        for task in self._bg_tasks:
            task.cancel()
        self._bg_tasks.clear()

        for writer in list(self._active_pool_writers.keys()):
            try:
                writer.close()
            except Exception:
                pass
        self._active_pool_writers.clear()
        self._active_body_writers.clear()

        if self._udp_transport is not None:
            self._udp_transport.close()
            self._udp_transport = None
        if self._tcp_server is not None:
            self._tcp_server.close()
            try:
                await asyncio.wait_for(self._tcp_server.wait_closed(), timeout=1.0)
            except Exception:
                pass
            self._tcp_server = None

    def _emit_flow(self, record: FlowRecord) -> None:
        if self._flow_callback:
            try:
                self._flow_callback(record)
            except Exception:
                pass

    # --- Active Mitigation API ---

    def record_attack_event(self, attack_class: str, raw_ip: str = "") -> None:
        """Record live attack activity so Edge UI & Cloud /fleet light up red immediately."""
        self._last_attack_ts = time.time()
        if attack_class:
            self._last_attack_class = attack_class
        if raw_ip:
            self._last_attack_source_masked = _mask_ip_display(raw_ip)

    def _note_mitigation_hit(self, rule: ActiveMitigationRule, count: int = 1) -> None:
        rule.record_hit(count)
        self.mitigated_total += count
        self._last_attack_ts = rule.last_hit_ts
        self._last_attack_class = rule.attack_class
        self._last_attack_source_masked = _mask_ip_display(rule.raw_ip)

    def add_mitigation(
        self,
        raw_ip: str,
        attack_class: str,
        confidence: float = 0.95,
        mitigation_family: Optional[str] = None,
    ) -> ActiveMitigationRule:
        fam = infer_mitigation_family(attack_class, mitigation_family)
        existing = self.mitigation_rules.get(raw_ip)
        if existing:
            existing.attack_class = attack_class
            existing.mitigation_family = fam
            existing.confidence = max(existing.confidence, confidence)
            existing.last_hit_ts = time.time()
            existing.last_hit_at = utc_now_iso()
            rule = existing
        else:
            rule = ActiveMitigationRule(
                raw_ip=raw_ip,
                attack_class=attack_class,
                mitigation_family=fam,
                confidence=confidence,
                mode=self.mitigation_mode,
            )
            self.mitigation_rules[raw_ip] = rule

        self.record_attack_event(attack_class, raw_ip)
        # Immediately reap any currently stalled slowloris / slow-post sockets from this attacker!
        self._reap_attacker_sockets(raw_ip)
        # Clear any transient drop/lockout effects caused just before mitigation kicked in
        if fam == "bruteforce":
            self.account_locked = False
            self._auth_401_window.clear()
        elif fam == "udp_flood":
            self._udp_queue.clear()
        elif fam == "http_flood":
            self._http_req_window.clear()
        elif fam == "fuzzing":
            self._http_404_window.clear()
        elif fam == "recon":
            self._tcp_probe_window.pop(raw_ip, None)
        elif fam == "injection":
            self._injection_window.clear()
        return rule

    def remove_mitigation(self, target: Optional[str] = None) -> Dict[str, Any]:
        """Unblock one IP (matched by raw IP or masked IP like '172.16.***.13') or clear all."""
        removed: List[str] = []
        if not target or target.strip().lower() in ("all", "*"):
            for raw_ip in list(self.mitigation_rules.keys()):
                removed.append(_mask_ip_display(raw_ip))
                self.mitigation_rules.pop(raw_ip, None)
        else:
            key = target.strip()
            for raw_ip in list(self.mitigation_rules.keys()):
                if raw_ip == key or _mask_ip_display(raw_ip) == key:
                    removed.append(_mask_ip_display(raw_ip))
                    self.mitigation_rules.pop(raw_ip, None)

        if not self.mitigation_rules:
            self._last_attack_ts = 0.0
            self._last_attack_class = ""
            self._last_attack_source_masked = ""
            self.account_locked = False
            self._auth_401_window.clear()
            self._http_404_window.clear()
            self._injection_window.clear()
            self._http_req_window.clear()
            self._tcp_probe_window.clear()

        return {
            "client_id": self.client_id,
            "removed": removed,
            "remaining_count": len(self.mitigation_rules),
        }

    @staticmethod
    def _close_writer_now(writer: asyncio.StreamWriter) -> None:
        try:
            if not writer.is_closing():
                writer.close()
        except Exception:
            pass

    def _close_writer_threadsafe(self, writer: asyncio.StreamWriter) -> None:
        """Close an asyncio StreamWriter safely on the Gateway's owning ProactorEventLoop thread."""
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                if asyncio.get_running_loop() is loop:
                    self._close_writer_now(writer)
                    return
            except RuntimeError:
                pass
            try:
                loop.call_soon_threadsafe(self._close_writer_now, writer)
                return
            except Exception:
                pass
        self._close_writer_now(writer)

    def _reap_attacker_sockets(self, raw_ip: str) -> int:
        reaped = 0
        for writer, (ip, _, _) in list(self._active_pool_writers.items()):
            if ip == raw_ip:
                self._active_pool_writers.pop(writer, None)
                self._active_body_writers.pop(writer, None)
                self._per_ip_conn_counts[ip] = max(0, self._per_ip_conn_counts.get(ip, 1) - 1)
                self._close_writer_threadsafe(writer)
                reaped += 1
        if reaped and raw_ip in self.mitigation_rules:
            self._note_mitigation_hit(self.mitigation_rules[raw_ip], reaped)
        return reaped

    def clear_mitigations(self) -> None:
        self.mitigation_rules.clear()
        self.mitigated_total = 0
        self._last_attack_ts = 0.0
        self._last_attack_class = ""
        self._last_attack_source_masked = ""

    def reset_service_health(self, keep_mitigations: bool = True) -> None:
        """Recover gateway resources cleanly (used by `socctl recover <client_id>`)."""
        for writer in list(self._active_pool_writers.keys()):
            self._close_writer_threadsafe(writer)
        self._active_pool_writers.clear()
        self._active_body_writers.clear()
        self._per_ip_conn_counts.clear()
        self._http_status_window.clear()
        self._auth_401_window.clear()
        self._http_404_window.clear()
        self._injection_window.clear()
        self._http_req_window.clear()
        self._tcp_probe_window.clear()
        self._udp_queue.clear()
        self._udp_events_window.clear()
        self._udp_per_ip_burst.clear()
        self.account_locked = False
        self.account_compromised = False
        self._lockout_until = 0.0
        self._pool_high_since = None
        self._body_high_since = None
        self._cpu_high_since = None
        self._cpu_load_pct = 12.5
        if not keep_mitigations:
            self.clear_mitigations()

    # --- HTTP/1.1 Raw TCP Handler ---

    async def _send_http(
        self,
        writer: asyncio.StreamWriter,
        status_code: int,
        reason: str,
        payload: Dict[str, Any],
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        header = (
            f"HTTP/1.1 {status_code} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8")
        try:
            writer.write(header + body)
            await writer.drain()
        except Exception:
            pass

    def _record_status(self, code: int) -> None:
        now = time.time()
        self._http_status_window.append((now, code))
        if code == 200:
            self.http_200_count += 1
        elif code == 503:
            self.http_503_count += 1
        elif code == 500:
            self.http_500_count += 1

    async def _handle_tcp_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        peer = writer.get_extra_info("peername")
        src_ip = str(peer[0]) if peer else "0.0.0.0"
        conn_start = time.time()
        rule = self.mitigation_rules.get(src_ip)

        # Strict IP drop mode drops 100% of packets from flagged IP immediately
        if rule and rule.mode == "strict_ip_drop":
            self._note_mitigation_hit(rule, 1)
            try:
                await self._send_http(
                    writer,
                    403,
                    "Forbidden",
                    {"error": "mitigated_strict_ip_drop", "attack_class": rule.attack_class},
                )
            finally:
                writer.close()
            return

        # Surgical Slowloris/SlowPost/Recon mitigation: bypass shared 24-slot pool and enforce tight deadline!
        # Fast valid `curl GET /iot/status` sends complete headers in <2ms and still succeeds with 200 OK!
        surgical_slow_guard = bool(
            rule and rule.mitigation_family in ("slowloris", "slow_post", "generic")
        )
        surgical_recon_guard = bool(rule and rule.mitigation_family == "recon")
        bypass_shared_pool = surgical_slow_guard or surgical_recon_guard
        in_shared_pool = False

        try:
            if not bypass_shared_pool:
                # Check real bounded Connection Pool (24 slots)
                if len(self._active_pool_writers) >= self.conn_pool_max:
                    # Briefly drain unread request bytes so Windows TCP sends FIN instead of RST
                    try:
                        await asyncio.wait_for(reader.read(4096), timeout=0.05)
                    except Exception:
                        pass
                    self._record_status(503)
                    await self._send_http(
                        writer,
                        503,
                        "Service Unavailable",
                        {
                            "status": "service_unavailable",
                            "reason": "connection_pool_exhausted",
                            "client_id": self.client_id,
                            "pool_active": len(self._active_pool_writers),
                            "pool_max": self.conn_pool_max,
                        },
                    )
                    return

                self._active_pool_writers[writer] = (src_ip, conn_start, False)
                self._per_ip_conn_counts[src_ip] = self._per_ip_conn_counts.get(src_ip, 0) + 1
                in_shared_pool = True

            # Read HTTP request headers (looping incrementally so slowhttptest truly holds sockets!)
            header_buf = b""
            header_deadline = (
                0.20 if surgical_recon_guard else (0.25 if surgical_slow_guard else 30.0)
            )
            first_chunk_t = time.time()
            chunk_intervals: List[float] = []
            last_chunk_t = first_chunk_t

            while b"\r\n\r\n" not in header_buf:
                elapsed = time.time() - conn_start
                rem = header_deadline - elapsed
                if rem <= 0:
                    if (surgical_slow_guard or surgical_recon_guard) and rule:
                        self._note_mitigation_hit(rule, 1)
                        return
                    # Slowloris timeout without mitigation -> emit slowloris flow & 408
                    self._emit_slowloris_flow(src_ip, elapsed, chunk_intervals)
                    return

                try:
                    chunk = await asyncio.wait_for(reader.read(2048), timeout=min(rem, 1.5))
                except asyncio.TimeoutError:
                    elapsed = time.time() - conn_start
                    if (surgical_slow_guard or surgical_recon_guard) and rule:
                        self._note_mitigation_hit(rule, 1)
                        return
                    if elapsed >= 0.9:
                        self._emit_slowloris_flow(src_ip, elapsed, chunk_intervals)
                    continue

                if not chunk:
                    # Client closed incomplete socket
                    elapsed = time.time() - conn_start
                    if (surgical_slow_guard or surgical_recon_guard) and rule:
                        self._note_mitigation_hit(rule, 1)
                    elif elapsed >= 0.8 and len(header_buf) > 0:
                        self._emit_slowloris_flow(src_ip, elapsed, chunk_intervals)
                    elif elapsed < 0.8:
                        # Rapid empty TCP connect-close or aborted banner probe (e.g. `nmap -sT` / `nmap -sV`)
                        self._record_tcp_recon_probe(src_ip, elapsed)
                    return

                now = time.time()
                chunk_intervals.append(now - last_chunk_t)
                last_chunk_t = now
                header_buf += chunk
                # Detect non-HTTP binary/text scanner probes immediately (e.g. `nmap -sV` service probes)
                if b"\n" in header_buf and b"\r\n\r\n" not in header_buf:
                    first_line_probe = header_buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
                    valid_methods = ("GET ", "POST ", "PUT ", "DELETE ", "HEAD ", "OPTIONS ", "PATCH ")
                    if first_line_probe and not first_line_probe.startswith(valid_methods):
                        if surgical_recon_guard and rule:
                            self._note_mitigation_hit(rule, 1)
                            return
                        self._record_tcp_recon_probe(src_ip, time.time() - conn_start)
                        return
                if len(header_buf) > 32768:
                    break

            # Headers completed
            if in_shared_pool and writer in self._active_pool_writers:
                self._active_pool_writers[writer] = (src_ip, conn_start, True)

            header_part, _, rest_body = header_buf.partition(b"\r\n\r\n")
            header_lines = header_part.decode("utf-8", errors="replace").split("\r\n")
            if not header_lines or len(header_lines[0].split(" ")) < 2:
                if surgical_recon_guard and rule:
                    self._note_mitigation_hit(rule, 1)
                else:
                    self._record_tcp_recon_probe(src_ip, time.time() - conn_start)
                return
            req_parts = header_lines[0].split(" ")
            method = req_parts[0].upper()
            if method not in ("GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"):
                if surgical_recon_guard and rule:
                    self._note_mitigation_hit(rule, 1)
                else:
                    self._record_tcp_recon_probe(src_ip, time.time() - conn_start)
                return
            raw_target = req_parts[1]
            parsed_url = urllib.parse.urlsplit(raw_target)
            path = parsed_url.path
            query_str = urllib.parse.unquote_plus(parsed_url.query)

            headers: Dict[str, str] = {}
            for line in header_lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_length = int(headers.get("content-length", "0") or "0")

            # Read HTTP body if Content-Length > 0 (target for slowhttptest -B Slow POST!)
            body_bytes = rest_body
            if content_length > len(body_bytes):
                body_deadline = 0.35 if surgical_slow_guard else 25.0
                if not surgical_slow_guard:
                    if len(self._active_body_writers) >= self.body_buffer_max:
                        self._record_status(503)
                        self._emit_slow_post_flow(src_ip, time.time() - conn_start)
                        await self._send_http(
                            writer,
                            503,
                            "Service Unavailable",
                            {
                                "status": "body_buffer_exhausted",
                                "client_id": self.client_id,
                                "body_buffer_active": len(self._active_body_writers),
                                "body_buffer_max": self.body_buffer_max,
                            },
                        )
                        return
                    self._active_body_writers[writer] = (src_ip, time.time())

                body_start = time.time()
                while len(body_bytes) < content_length:
                    b_elapsed = time.time() - body_start
                    rem = body_deadline - b_elapsed
                    if rem <= 0:
                        if surgical_slow_guard and rule:
                            self._note_mitigation_hit(rule, 1)
                            return
                        self._emit_slow_post_flow(src_ip, b_elapsed)
                        await self._send_http(
                            writer, 408, "Request Timeout", {"error": "slow_body_timeout"}
                        )
                        return
                    try:
                        chunk = await asyncio.wait_for(
                            reader.read(min(4096, content_length - len(body_bytes))),
                            timeout=min(rem, 1.2),
                        )
                    except asyncio.TimeoutError:
                        if surgical_slow_guard and rule:
                            self._note_mitigation_hit(rule, 1)
                            return
                        if (time.time() - body_start) >= 0.8:
                            self._emit_slow_post_flow(src_ip, time.time() - body_start)
                        continue
                    if not chunk:
                        if (time.time() - body_start) >= 0.8:
                            self._emit_slow_post_flow(src_ip, time.time() - body_start)
                        return
                    body_bytes += chunk

                self._active_body_writers.pop(writer, None)

            body_text = body_bytes.decode("utf-8", errors="replace")
            req_dur = max(0.001, time.time() - conn_start)
            await self._dispatch_http_request(
                writer, src_ip, method, path, query_str, headers, body_text, req_dur, rule
            )

        except Exception:
            pass
        finally:
            if in_shared_pool:
                self._active_pool_writers.pop(writer, None)
                self._per_ip_conn_counts[src_ip] = max(0, self._per_ip_conn_counts.get(src_ip, 1) - 1)
            self._active_body_writers.pop(writer, None)
            try:
                writer.close()
            except Exception:
                pass

    async def _dispatch_http_request(
        self,
        writer: asyncio.StreamWriter,
        src_ip: str,
        method: str,
        path: str,
        query_str: str,
        headers: Dict[str, str],
        body_text: str,
        req_dur: float,
        rule: Optional[ActiveMitigationRule],
    ) -> None:
        now = time.time()

        # Surgical HTTP Compute Flood rate clamp: allow clean low-rate /iot/status (<= 2 req/s), drop flood excess
        if rule and rule.mitigation_family == "http_flood":
            while rule._rate_tokens and now - rule._rate_tokens[0] > 1.0:
                rule._rate_tokens.popleft()
            if path == "/iot/status" and len(rule._rate_tokens) < 2:
                rule._rate_tokens.append(now)
            else:
                self._note_mitigation_hit(rule, 1)
                await self._send_http(
                    writer,
                    429,
                    "Too Many Requests",
                    {"status": "mitigated_http_flood", "attack_class": rule.attack_class},
                )
                return

        self._http_req_window.append(now)
        self._prune_windows(now)

        # Check HTTP L7 Compute Flood saturation (only when NOT mitigated)
        recent_rps_5s = len(self._http_req_window)
        if recent_rps_5s >= 60 and path in ("/iot/telemetry", "/iot/status", "/iot/heavy"):
            self._cpu_load_pct = min(99.0, 88.0 + (recent_rps_5s - 60) * 0.25)
            self._emit_flow(
                FlowRecord(
                    saddr=src_ip,
                    daddr=self.gateway_ip,
                    proto="tcp",
                    stddev=0.008,
                    n_in_conn_src=float(min(300, recent_rps_5s * 2.5)),
                    min_dur=0.001,
                    state_number=STATE_HTTP_COMPUTE_FLOOD,
                    mean_dur=0.003,
                    n_in_conn_dst=float(min(300, recent_rps_5s * 2.5)),
                    drate=float(recent_rps_5s * 25.0),
                    srate=float(recent_rps_5s * 30.0),
                    max_dur=0.01,
                    is_anomalous_hint=True,
                )
            )
            self._record_status(503)
            await self._send_http(
                writer,
                503,
                "Service Unavailable",
                {
                    "status": "overloaded_http_flood",
                    "client_id": self.client_id,
                    "http_req_5s": recent_rps_5s,
                    "cpu_load_pct": round(self._cpu_load_pct, 1),
                },
            )
            return

        # --- Endpoint 1: GET /iot/status ---
        if path == "/iot/status":
            self._record_status(200)
            self._emit_flow(
                FlowRecord(
                    saddr=src_ip,
                    daddr=self.gateway_ip,
                    proto="tcp",
                    stddev=0.02,
                    n_in_conn_src=float(max(4, min(22, self._per_ip_conn_counts.get(src_ip, 1) * 4))),
                    min_dur=0.008,
                    state_number=STATE_NORMAL_CON,
                    mean_dur=min(0.4, req_dur),
                    n_in_conn_dst=float(max(4, min(14, len(self._active_pool_writers) + 4))),
                    drate=4.5,
                    srate=5.0,
                    max_dur=min(0.5, req_dur * 1.2),
                    is_anomalous_hint=False,
                )
            )
            model_ver = self._model_version_getter() if self._model_version_getter else 1
            await self._send_http(
                writer,
                200,
                "OK",
                {
                    "status": "ok",
                    "client_id": self.client_id,
                    "domain": self.domain,
                    "model_version": model_ver,
                    "pool_active": len(self._active_pool_writers),
                    "pool_max": self.conn_pool_max,
                    "mitigated_total": self.mitigated_total,
                },
            )
            return

        # --- Endpoint 2: GET/POST /iot/login (Credential Brute Force target) ---
        if path == "/iot/login":
            if rule and rule.mitigation_family in ("bruteforce", "generic"):
                self._note_mitigation_hit(rule, 1)
                await self._send_http(
                    writer,
                    429,
                    "Too Many Requests",
                    {"status": "mitigated_bruteforce", "attack_class": rule.attack_class},
                )
                return

            if self.account_locked:
                self._emit_bruteforce_flow(src_ip, req_dur)
                self._record_status(423)
                await self._send_http(
                    writer,
                    423,
                    "Locked",
                    {
                        "status": "account_locked",
                        "client_id": self.client_id,
                        "auth_401_5s": len(self._auth_401_window),
                    },
                )
                return

            username, password = self._extract_credentials(headers, query_str, body_text)
            if username == VALID_USERNAME and password == VALID_PASSWORD:
                self._record_status(200)
                await self._send_http(writer, 200, "OK", {"status": "authenticated", "user": username})
                return

            # Invalid attempt
            self._auth_401_window.append(now)
            self._prune_windows(now)
            self._emit_bruteforce_flow(src_ip, req_dur)

            if password in WEAK_COMPROMISE_PASSWORDS and len(self._auth_401_window) >= 12:
                self.account_compromised = True

            if len(self._auth_401_window) >= 15:
                self.account_locked = True
                self._record_status(423)
                await self._send_http(
                    writer,
                    423,
                    "Locked",
                    {
                        "status": "account_locked",
                        "reason": "bruteforce_threshold_exceeded",
                        "auth_401_5s": len(self._auth_401_window),
                    },
                )
                return

            self._record_status(401)
            await self._send_http(
                writer,
                401,
                "Unauthorized",
                {"status": "unauthorized", "auth_401_5s": len(self._auth_401_window)},
            )
            return

        # --- Endpoint 3: GET/POST /iot/query & /iot/config (SQLi / CMDi / LFI target) ---
        if path in ("/iot/query", "/iot/config", "/iot/device"):
            combined_input = f"{query_str} {body_text}"
            is_malicious = bool(INJECTION_PATTERNS.search(combined_input))
            if is_malicious:
                if rule and rule.mitigation_family in ("injection", "generic"):
                    self._note_mitigation_hit(rule, 1)
                    await self._send_http(
                        writer,
                        403,
                        "Forbidden",
                        {"status": "mitigated_injection_waf", "attack_class": rule.attack_class},
                    )
                    return

                self._injection_window.append(now)
                self._prune_windows(now)
                self._emit_flow(
                    FlowRecord(
                        saddr=src_ip,
                        daddr=self.gateway_ip,
                        proto="tcp",
                        stddev=1.85,
                        n_in_conn_src=float(35 + len(self._injection_window) * 6),
                        min_dur=0.08,
                        state_number=STATE_APP_INJECTION_500,
                        mean_dur=0.45,
                        n_in_conn_dst=float(55 + len(self._injection_window) * 8),
                        drate=12.0,
                        srate=18.0,
                        max_dur=1.65,
                        is_anomalous_hint=True,
                    )
                )
                self._record_status(500)
                await self._send_http(
                    writer,
                    500,
                    "Internal Server Error",
                    {
                        "status": "integrity_parser_error",
                        "client_id": self.client_id,
                        "injection_hits_5s": len(self._injection_window),
                    },
                )
                return

            self._record_status(200)
            await self._send_http(writer, 200, "OK", {"status": "query_ok", "domain": self.domain})
            return

        # --- Endpoint 4: GET/POST /iot/telemetry & /iot/heavy ---
        if path in ("/iot/telemetry", "/iot/heavy"):
            self._record_status(200)
            await self._send_http(
                writer,
                200,
                "OK",
                {"status": "telemetry_accepted", "bytes": len(body_text), "domain": self.domain},
            )
            return

        # --- Endpoint 5: Unknown path -> 404 (gobuster / ffuf / dirb Fuzzing target) ---
        if rule and rule.mitigation_family in ("fuzzing", "generic"):
            self._note_mitigation_hit(rule, 1)
            await self._send_http(
                writer,
                429,
                "Too Many Requests",
                {"status": "mitigated_endpoint_fuzzing", "attack_class": rule.attack_class},
            )
            return

        self._http_404_window.append(now)
        self._prune_windows(now)
        n404 = len(self._http_404_window)
        self._emit_flow(
            FlowRecord(
                saddr=src_ip,
                daddr=self.gateway_ip,
                proto="tcp",
                stddev=0.002,
                n_in_conn_src=float(45 + n404 * 4),
                min_dur=0.001,
                state_number=STATE_ENDPOINT_FUZZING_404,
                mean_dur=0.003,
                n_in_conn_dst=float(50 + n404 * 4),
                drate=float(45.0 + n404 * 3.0),
                srate=float(55.0 + n404 * 4.0),
                max_dur=0.006,
                is_anomalous_hint=True,
            )
        )
        if n404 >= 25:
            self._record_status(429)
            await self._send_http(
                writer,
                429,
                "Too Many Requests",
                {"status": "api_quota_exhausted", "http_404_5s": n404},
            )
            return

        self._record_status(404)
        await self._send_http(writer, 404, "Not Found", {"status": "not_found", "path": path})

    def _extract_credentials(
        self, headers: Dict[str, str], query_str: str, body_text: str
    ) -> Tuple[str, str]:
        auth = headers.get("authorization", "")
        if auth.lower().startswith("basic "):
            try:
                decoded = base64.b64decode(auth.split(" ", 1)[1]).decode("utf-8", errors="replace")
                if ":" in decoded:
                    u, p = decoded.split(":", 1)
                    return u, p
            except Exception:
                pass
        if body_text.strip().startswith("{"):
            try:
                obj = json.loads(body_text)
                return str(obj.get("username", obj.get("user", ""))), str(
                    obj.get("password", obj.get("pass", ""))
                )
            except Exception:
                pass
        params = urllib.parse.parse_qs(body_text or query_str)
        u = params.get("username", params.get("user", [""]))[0]
        p = params.get("password", params.get("pass", [""]))[0]
        return str(u), str(p)

    # --- Specialized Attack Flow Emitters ---

    def _record_tcp_recon_probe(self, src_ip: str, elapsed: float) -> None:
        """Track rapid TCP connect-close / non-HTTP service probes (e.g. `nmap -sT` / `nmap -sV`).

        Emits flows matching the UNSW-BoT-IoT Base `Reconnaissance` distribution so Model v1
        classifies them In-Distribution immediately, activates Surgical `recon` mitigation,
        and streams anonymized XAI subgraphs without isolating the client.
        """
        now = time.time()
        dq = self._tcp_probe_window.setdefault(src_ip, deque(maxlen=200))
        dq.append(now)
        cutoff = now - 5.0
        while dq and dq[0] < cutoff:
            dq.popleft()
        probe_count = len(dq)
        if probe_count >= 3:
            # Emit 2 flows per burst probe so 6..10 rapid probes flush a graph window within ~1s
            self._emit_recon_scan_flow(src_ip, probe_count, elapsed)
            self._emit_recon_scan_flow(src_ip, probe_count, elapsed)

    def _emit_recon_scan_flow(self, src_ip: str, probe_count: int, elapsed: float) -> None:
        dur = max(0.002, min(0.025, elapsed if elapsed > 0.001 else 0.012))
        self._emit_flow(
            FlowRecord(
                saddr=src_ip,
                daddr=self.gateway_ip,
                proto="tcp",
                stddev=0.002,
                n_in_conn_src=float(min(96.0, max(64.0, 62.0 + probe_count * 2.0))),
                min_dur=0.005,
                state_number=STATE_RECON_SCAN,
                mean_dur=dur,
                n_in_conn_dst=float(min(100.0, max(76.0, 74.0 + probe_count * 2.0))),
                drate=12.0,
                srate=float(min(115.0, 72.0 + probe_count * 2.0)),
                max_dur=max(0.02, dur * 1.4),
                is_anomalous_hint=True,
            )
        )

    def _emit_slowloris_flow(
        self, src_ip: str, hold_secs: float, chunk_intervals: List[float]
    ) -> None:
        n_conn = max(len(self._active_pool_writers), self._per_ip_conn_counts.get(src_ip, 1))
        dur = max(5.5, min(24.0, hold_secs * 4.0))
        std = float(np.std(chunk_intervals)) if len(chunk_intervals) >= 2 else 3.2
        std = max(2.2, min(6.0, std + 2.4))
        self._emit_flow(
            FlowRecord(
                saddr=src_ip,
                daddr=self.gateway_ip,
                proto="tcp",
                stddev=std,
                n_in_conn_src=float(min(180, max(24, n_conn * 3))),
                min_dur=max(2.5, dur * 0.45),
                state_number=STATE_SLOWLORIS_HALFOPEN,
                mean_dur=dur,
                n_in_conn_dst=float(min(180, max(24, n_conn * 3))),
                drate=0.0,
                srate=0.22,
                max_dur=dur * 1.45,
                is_anomalous_hint=True,
            )
        )

    def _emit_slow_post_flow(self, src_ip: str, hold_secs: float) -> None:
        n_conn = max(len(self._active_body_writers), 12)
        dur = max(4.5, min(20.0, hold_secs * 3.5))
        self._emit_flow(
            FlowRecord(
                saddr=src_ip,
                daddr=self.gateway_ip,
                proto="tcp",
                stddev=1.35,
                n_in_conn_src=float(min(160, n_conn * 4)),
                min_dur=max(1.8, dur * 0.4),
                state_number=STATE_SLOW_POST_BODY,
                mean_dur=dur,
                n_in_conn_dst=float(min(160, n_conn * 5)),
                drate=0.05,
                srate=1.8,
                max_dur=dur * 1.3,
                is_anomalous_hint=True,
            )
        )

    def _emit_bruteforce_flow(self, src_ip: str, req_dur: float) -> None:
        burst = len(self._auth_401_window)
        self._emit_flow(
            FlowRecord(
                saddr=src_ip,
                daddr=self.gateway_ip,
                proto="tcp",
                stddev=0.015,
                n_in_conn_src=float(min(220, 45 + burst * 5)),
                min_dur=0.002,
                state_number=STATE_AUTH_BRUTEFORCE,
                mean_dur=min(0.04, max(0.004, req_dur)),
                n_in_conn_dst=float(min(220, 50 + burst * 5)),
                drate=float(65.0 + burst * 8.0),
                srate=float(75.0 + burst * 9.0),
                max_dur=0.05,
                is_anomalous_hint=True,
            )
        )

    # --- UDP Sensor Receiver ---

    def _handle_udp_datagram(self, data: bytes, src_ip: str) -> None:
        rule = self.mitigation_rules.get(src_ip)
        if rule and (
            rule.mode == "strict_ip_drop" or rule.mitigation_family in ("udp_flood", "generic")
        ):
            self._note_mitigation_hit(rule, 1)
            return

        now = time.time()
        dropped = False
        if len(self._udp_queue) >= self.udp_queue_max:
            dropped = True
        else:
            self._udp_queue.append((now, src_ip, len(data)))

        self._udp_events_window.append((now, dropped))
        self._udp_per_ip_burst[src_ip] = self._udp_per_ip_burst.get(src_ip, 0) + 1

        # Emit UDP flood flow summary every 6 packets during a burst so defense_worker catches it fast
        if self._udp_per_ip_burst[src_ip] >= 6:
            burst = self._udp_per_ip_burst[src_ip]
            self._udp_per_ip_burst[src_ip] = 0
            if dropped or len(self._udp_queue) >= int(self.udp_queue_max * 0.55):
                self._emit_flow(
                    FlowRecord(
                        saddr=src_ip,
                        daddr=self.gateway_ip,
                        proto="udp",
                        stddev=0.0005,
                        n_in_conn_src=float(min(300, 90 + len(self._udp_queue))),
                        min_dur=0.0001,
                        state_number=STATE_UDP_QUEUE_OVERFLOW,
                        mean_dur=0.0004,
                        n_in_conn_dst=float(min(350, 120 + len(self._udp_queue))),
                        drate=0.0,
                        srate=float(12000.0 + burst * 1500.0),
                        max_dur=0.001,
                        is_anomalous_hint=True,
                    )
                )

    # --- Background Loops ---

    def _prune_windows(self, now: float) -> None:
        cutoff = now - 5.0
        while self._http_status_window and self._http_status_window[0][0] < cutoff:
            self._http_status_window.popleft()
        while self._auth_401_window and self._auth_401_window[0] < cutoff:
            self._auth_401_window.popleft()
        while self._http_404_window and self._http_404_window[0] < cutoff:
            self._http_404_window.popleft()
        while self._injection_window and self._injection_window[0] < cutoff:
            self._injection_window.popleft()
        while self._http_req_window and self._http_req_window[0] < cutoff:
            self._http_req_window.popleft()
        while self._udp_events_window and self._udp_events_window[0][0] < cutoff:
            self._udp_events_window.popleft()
        for ip_k in list(self._tcp_probe_window.keys()):
            dq = self._tcp_probe_window[ip_k]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if not dq:
                self._tcp_probe_window.pop(ip_k, None)

    async def _udp_drain_and_metrics_loop(self) -> None:
        """Drains UDP sensor queue at realistic IoT rate (~40 pkt/s) and tracks sustained timers."""
        while self._running:
            await asyncio.sleep(0.25)
            now = time.time()
            # Drain up to 10 packets per 250ms = 40 pkt/s
            for _ in range(10):
                if self._udp_queue:
                    self._udp_queue.popleft()
                else:
                    break

            self._prune_windows(now)

            # Pool sustained timer
            pool_pct = (len(self._active_pool_writers) / max(1, self.conn_pool_max)) * 100.0
            if pool_pct >= 80.0:
                if self._pool_high_since is None:
                    self._pool_high_since = now
            else:
                self._pool_high_since = None

            # Body buffer sustained timer
            body_pct = (len(self._active_body_writers) / max(1, self.body_buffer_max)) * 100.0
            if body_pct >= 80.0:
                if self._body_high_since is None:
                    self._body_high_since = now
            else:
                self._body_high_since = None

            # Simulated CPU load from real gateway pressure (UDP drops + HTTP flood + Pool exhaustion)
            udp_total = len(self._udp_events_window)
            udp_dropped = sum(1 for _, d in self._udp_events_window if d)
            drop_pct = (udp_dropped / udp_total * 100.0) if udp_total >= 10 else 0.0
            req_pressure = min(82.0, (len(self._http_req_window) / 60.0) * 80.0)
            udp_pressure = min(85.0, drop_pct * 1.6 + (len(self._udp_queue) / self.udp_queue_max) * 45.0)
            pool_pressure = pool_pct * 0.45
            self._cpu_load_pct = round(min(99.5, 12.0 + max(req_pressure, udp_pressure, pool_pressure)), 1)

            if self._cpu_load_pct >= 90.0:
                if self._cpu_high_since is None:
                    self._cpu_high_since = now
            else:
                self._cpu_high_since = None

    async def _slow_connection_telemetry_loop(self) -> None:
        """Periodically emits flow telemetry for active half-open / slow-post sockets."""
        while self._running:
            await asyncio.sleep(0.5)
            now = time.time()
            # Slowloris incomplete header sockets held > 0.6s
            slow_by_ip: Dict[str, List[float]] = {}
            for _, (ip, started, hdr_done) in list(self._active_pool_writers.items()):
                age = now - started
                if not hdr_done and age >= 0.6:
                    slow_by_ip.setdefault(ip, []).append(age)
            for ip, ages in slow_by_ip.items():
                if ip in self.mitigation_rules and self.mitigation_rules[ip].mitigation_family in (
                    "slowloris",
                    "generic",
                ):
                    self._reap_attacker_sockets(ip)
                    continue
                if len(ages) >= 4:
                    for age in ages[:6]:
                        self._emit_slowloris_flow(ip, age, [])

            # Slow POST body sockets held > 0.6s
            body_by_ip: Dict[str, List[float]] = {}
            for _, (ip, started) in list(self._active_body_writers.items()):
                age = now - started
                if age >= 0.6:
                    body_by_ip.setdefault(ip, []).append(age)
            for ip, ages in body_by_ip.items():
                if ip in self.mitigation_rules and self.mitigation_rules[ip].mitigation_family in (
                    "slow_post",
                    "generic",
                ):
                    self._reap_attacker_sockets(ip)
                    continue
                if len(ages) >= 3:
                    for age in ages[:5]:
                        self._emit_slow_post_flow(ip, age)

    async def _benign_iot_heartbeat_loop(self) -> None:
        """Simulates background legitimate local IoT sensor heartbeats inside this domain."""
        sensor_ips = [f"{self.subnet_prefix}.{i}" for i in range(10, 17)]
        rng = random.Random(hash(self.client_id) & 0xFFFF)
        while self._running:
            await asyncio.sleep(0.35)
            s_ip = rng.choice(sensor_ips)
            proto = "udp" if rng.random() < 0.45 else "tcp"
            self._emit_flow(
                FlowRecord(
                    saddr=s_ip,
                    daddr=self.gateway_ip,
                    proto=proto,
                    stddev=round(rng.uniform(0.005, 0.06), 4),
                    n_in_conn_src=float(rng.randint(8, 26)),
                    min_dur=round(rng.uniform(0.005, 0.15), 4),
                    state_number=STATE_NORMAL_CON,
                    mean_dur=round(rng.uniform(0.01, 0.35), 4),
                    n_in_conn_dst=float(rng.randint(4, 14)),
                    drate=round(rng.uniform(0.5, 8.0), 3),
                    srate=round(rng.uniform(0.5, 12.0), 3),
                    max_dur=round(rng.uniform(0.02, 0.45), 4),
                    is_anomalous_hint=False,
                )
            )

    def get_telemetry(self, client_status: Optional[str] = None) -> GatewayTelemetry:
        now = time.time()
        self._prune_windows(now)

        pool_active = len(self._active_pool_writers)
        pool_pct = round((pool_active / max(1, self.conn_pool_max)) * 100.0, 1)
        pool_high_secs = round(now - self._pool_high_since, 2) if self._pool_high_since else 0.0

        body_active = len(self._active_body_writers)
        body_pct = round((body_active / max(1, self.body_buffer_max)) * 100.0, 1)
        body_high_secs = round(now - self._body_high_since, 2) if self._body_high_since else 0.0

        status_total = len(self._http_status_window)
        cnt_503 = sum(1 for _, code in self._http_status_window if code == 503)
        rate_503 = round((cnt_503 / status_total) * 100.0, 1) if status_total > 0 else 0.0

        cnt_404 = len(self._http_404_window)
        rate_404 = round((cnt_404 / status_total) * 100.0, 1) if status_total > 0 else 0.0

        udp_total = len(self._udp_events_window)
        udp_dropped = sum(1 for _, d in self._udp_events_window if d)
        drop_pct = round((udp_dropped / udp_total) * 100.0, 1) if udp_total >= 5 else 0.0

        cpu_high_secs = round(now - self._cpu_high_since, 2) if self._cpu_high_since else 0.0

        secs_since = (
            round(max(0.0, now - self._last_attack_ts), 1) if self._last_attack_ts > 0.0 else None
        )
        if client_status == "AFFECTED_ISOLATED":
            alert_level = "ISOLATED"
        elif secs_since is not None and secs_since <= 25.0:
            alert_level = "UNDER_ATTACK"
        elif len(self.mitigation_rules) > 0:
            alert_level = "DEFENDING"
        else:
            alert_level = "HEALTHY"

        return GatewayTelemetry(
            conn_pool_active=pool_active,
            conn_pool_max=self.conn_pool_max,
            conn_pool_pct=pool_pct,
            conn_pool_high_secs=pool_high_secs,
            body_buffer_active=body_active,
            body_buffer_max=self.body_buffer_max,
            body_buffer_pct=body_pct,
            body_buffer_high_secs=body_high_secs,
            http_200_count=self.http_200_count,
            http_503_count=self.http_503_count,
            http_503_rate=rate_503,
            auth_401_5s=len(self._auth_401_window),
            account_locked=self.account_locked,
            account_compromised=self.account_compromised,
            udp_queue_depth=len(self._udp_queue),
            udp_queue_max=self.udp_queue_max,
            telemetry_drop_pct=drop_pct,
            cpu_load_pct=self._cpu_load_pct,
            cpu_high_secs=cpu_high_secs,
            http_404_5s=cnt_404,
            http_404_rate_pct=rate_404,
            injection_hits_5s=len(self._injection_window),
            http_500_count=self.http_500_count,
            http_req_5s=len(self._http_req_window),
            mitigated_total=self.mitigated_total,
            active_mitigations=[r.to_schema() for r in self.mitigation_rules.values()],
            last_attack_ts=self._last_attack_ts,
            last_attack_class=self._last_attack_class,
            last_attack_source_masked=self._last_attack_source_masked,
            alert_level=alert_level,
            seconds_since_attack=secs_since,
        )
