"""Optional Scapy L3/L4 TCP SYN Sniffer (`--enable-scapy` / `TNVER5_ENABLE_SCAPY=1`).

Captures kernel-level half-open TCP probes hitting an Edge IoT Gateway port (:9001..:9003)
that never complete a user-space 3-way handshake:
- `nmap -sS` (Stealth SYN Scan -> UNSW Base `Reconnaissance` In-Distribution at v1)
- `hping3 -S` (Single-source TCP SYN Flood -> UNSW Base `DoS` In-Distribution at v1)
- `hping3 -S --rand-source` (Multi-source TCP SYN Flood -> UNSW Base `DDoS` In-Distribution at v1)

Requires Administrator privileges + Npcap on Windows (or root/CAP_NET_RAW on Linux).
Gracefully falls back to standard user-space Gateway capture if privileges or Npcap are missing.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, Optional, Tuple

from shared.config import STATE_DDOS_SYN, STATE_DOS_SYN, STATE_RECON_SCAN
from shared.flow_extractor import FlowRecord

logger = logging.getLogger("tnver5.scapy_sniffer")

# TCP flag bitmasks
TCP_FIN = 0x01
TCP_SYN = 0x02
TCP_RST = 0x04
TCP_ACK = 0x10


class OptionalScapySniffer:
    """Thread-safe optional L3/L4 TCP SYN/RST sniffer with graceful fallback."""

    def __init__(
        self,
        client_id: str,
        gateway_ip: str,
        gateway_port: int,
        flow_callback: Optional[Callable[[FlowRecord], None]] = None,
        iface: Optional[str] = None,
        window_secs: float = 3.0,
    ) -> None:
        self.client_id = client_id
        self.gateway_ip = gateway_ip
        self.gateway_port = int(gateway_port)
        self._flow_callback = flow_callback
        self.iface = iface
        self.window_secs = window_secs

        self._lock = threading.RLock()
        self._sniffer = None
        self.active: bool = False
        self.status_message: str = "disabled"

        # Sliding L3/L4 TCP state trackers
        self._all_syns: Deque[Tuple[float, str]] = deque(maxlen=2000)
        self._per_ip_syns: Dict[str, Deque[float]] = {}
        self._per_ip_rsts: Dict[str, Deque[float]] = {}
        self._per_ip_acks: Dict[str, float] = {}
        self._last_emit_ts: float = 0.0
        # Port-sweep tracker: pure SYNs per source to ANY destination port. A real
        # `nmap -sS` touches each port once, so only one SYN ever hits this Gateway's
        # port; the scan is visible only as many distinct ports probed by one source.
        self._per_ip_port_syns: Dict[str, Deque[Tuple[float, int]]] = {}
        self._sweep_emit_ts: Dict[str, float] = {}
        self.sweep_min_ports: int = 5

        # Telemetry counters
        self.packets_inspected: int = 0
        self.flows_emitted: int = 0

    def start(self) -> bool:
        """Start background Scapy AsyncSniffer if Npcap/privileges are available."""
        if self.active:
            return True
        sniffer = None
        try:
            from scapy.all import AsyncSniffer, conf, get_if_list  # type: ignore

            # Pre-validate explicit interface before spawning background sniffer thread
            if self.iface:
                known_ifaces = set(get_if_list())
                known_ifaces.update(str(k) for k in conf.ifaces.keys())
                known_ifaces.update(
                    str(getattr(v, "name", "")) for v in conf.ifaces.values()
                )
                known_ifaces.update(
                    str(getattr(v, "description", "")) for v in conf.ifaces.values()
                )
                if self.iface not in known_ifaces:
                    raise ValueError(f"Network interface '{self.iface}' not found")

            started_evt = threading.Event()
            # Own Gateway port (all flags, for flood / SYN-RST logic) + pure SYNs to any
            # port (for multi-port Stealth SYN scan detection).
            bpf = (
                f"tcp and (dst port {self.gateway_port} or "
                f"tcp[tcpflags] & (tcp-syn|tcp-ack) == tcp-syn)"
            )
            kwargs = {
                "filter": bpf,
                "prn": self._on_scapy_packet,
                "store": False,
                "started_callback": started_evt.set,
            }
            active_iface_names = []
            if self.iface:
                kwargs["iface"] = self.iface
                active_iface_names = [self.iface]
            else:
                # Auto-capture across all active non-loopback IPv4 adapters (e.g. Wi-Fi + VMnet8 + VMnet1)
                # so attacks from VMware/Kali subnets are never missed when conf.iface points to Wi-Fi.
                auto_ifaces = [
                    iface_obj
                    for iface_obj in conf.ifaces.values()
                    if getattr(iface_obj, "ip", None)
                    and str(iface_obj.ip) not in ("0.0.0.0", "127.0.0.1")
                    and not str(iface_obj.ip).startswith("169.254.")
                ]
                if auto_ifaces:
                    kwargs["iface"] = auto_ifaces
                    active_iface_names = [
                        str(getattr(i, "name", i)) for i in auto_ifaces
                    ]

            sniffer = AsyncSniffer(**kwargs)
            sniffer.start()
            if getattr(sniffer, "thread", None) is not None:
                try:
                    sniffer.thread.daemon = True
                except RuntimeError:
                    # Thread already started (benign race): daemon flag can't be
                    # changed on a live thread. We stop() the sniffer explicitly on
                    # teardown, so leaving it non-daemon is harmless.
                    pass

            # Wait briefly for Scapy's capture loop to actually bind pcap/Npcap
            if not started_evt.wait(timeout=1.5) or not getattr(sniffer, "running", False):
                raise RuntimeError(
                    "Scapy AsyncSniffer failed to initialize capture handle (missing Npcap or Admin rights)"
                )

            self._sniffer = sniffer
            self.active = True
            iface_label = ", ".join(active_iface_names) if active_iface_names else "default"
            self.status_message = f"active (BPF: {bpf} | ifaces: {iface_label})"
            logger.info(
                "[%s] Optional Scapy L3/L4 Sniffer started on TCP port %d (ifaces: %s)",
                self.client_id,
                self.gateway_port,
                iface_label,
            )
            return True
        except Exception as exc:
            if sniffer is not None:
                try:
                    sniffer.stop(join=False)
                except Exception:
                    pass
            self._sniffer = None
            self.active = False
            self.status_message = f"fallback_disabled ({type(exc).__name__}: {exc})"
            logger.warning(
                "[%s] Scapy L3/L4 Sniffer unavailable (requires Admin + Npcap on Windows): %s. "
                "Continuing normally with user-space IoT Gateway capture.",
                self.client_id,
                exc,
            )
            return False

    def stop(self) -> None:
        if self._sniffer is not None:
            try:
                self._sniffer.stop(join=False)
            except Exception:
                pass
            self._sniffer = None
        self.active = False
        if self.status_message.startswith("active"):
            self.status_message = "stopped"

    def _on_scapy_packet(self, pkt) -> None:
        try:
            from scapy.all import IP, TCP  # type: ignore

            if IP not in pkt or TCP not in pkt:
                return
            ip_layer = pkt[IP]
            tcp_layer = pkt[TCP]
            src_ip = str(ip_layer.src)
            dst_port = int(tcp_layer.dport)
            flags = int(tcp_layer.flags)
            self.process_tcp_packet_meta(src_ip=src_ip, flags=flags, dst_port=dst_port)
        except Exception:
            pass

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_secs
        while self._all_syns and self._all_syns[0][0] < cutoff:
            self._all_syns.popleft()
        for ip_k in list(self._per_ip_syns.keys()):
            dq = self._per_ip_syns[ip_k]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if not dq:
                self._per_ip_syns.pop(ip_k, None)
        for ip_k in list(self._per_ip_rsts.keys()):
            dq = self._per_ip_rsts[ip_k]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if not dq:
                self._per_ip_rsts.pop(ip_k, None)
        for ip_k in list(self._per_ip_port_syns.keys()):
            dq = self._per_ip_port_syns[ip_k]
            while dq and dq[0][0] < cutoff:
                dq.popleft()
            if not dq:
                self._per_ip_port_syns.pop(ip_k, None)
        for ip_k in list(self._sweep_emit_ts.keys()):
            if (now - self._sweep_emit_ts[ip_k]) > self.window_secs:
                self._sweep_emit_ts.pop(ip_k, None)
        for ip_k in list(self._per_ip_acks.keys()):
            if (now - self._per_ip_acks[ip_k]) > self.window_secs:
                self._per_ip_acks.pop(ip_k, None)

    def _emit_flow(self, record: FlowRecord) -> None:
        self.flows_emitted += 1
        if self._flow_callback:
            try:
                self._flow_callback(record)
            except Exception:
                pass

    def _recon_flow(self, src_ip: str) -> FlowRecord:
        return FlowRecord(
            saddr=src_ip,
            daddr=self.gateway_ip,
            proto="tcp",
            stddev=0.002,
            n_in_conn_src=72.0,
            min_dur=0.005,
            state_number=STATE_RECON_SCAN,
            mean_dur=0.012,
            n_in_conn_dst=82.0,
            drate=12.0,
            srate=78.0,
            max_dur=0.02,
            is_anomalous_hint=True,
        )

    def _check_port_sweep(self, src_ip: str, ts: float) -> bool:
        """Multi-port Stealth SYN scan: one source SYNs >= sweep_min_ports distinct ports
        (including this Gateway's port) inside the sliding window. Emits once per window."""
        ports = {p for _, p in self._per_ip_port_syns.get(src_ip, ())}
        if self.gateway_port not in ports or len(ports) < self.sweep_min_ports:
            return False
        if src_ip in self._sweep_emit_ts:
            return True
        self._sweep_emit_ts[src_ip] = ts
        self._last_emit_ts = ts
        self._emit_flow(self._recon_flow(src_ip))
        return True

    def process_tcp_packet_meta(
        self,
        src_ip: str,
        flags: int,
        dst_port: int,
        now: Optional[float] = None,
    ) -> Optional[str]:
        """Analyze one TCP header event and emit UNSW-aligned Base FlowRecords when L3/L4 attacks occur.

        Returns the detected L3/L4 signature family ('DDoS' | 'DoS' | 'Reconnaissance' | None).
        """
        if src_ip.startswith("10.0."):
            return None

        ts = float(now if now is not None else time.time())
        is_pure_syn = bool((flags & TCP_SYN) and not (flags & TCP_ACK))
        is_ack = bool((flags & TCP_ACK) and not (flags & TCP_SYN))
        is_rst = bool(flags & TCP_RST)
        own_port = int(dst_port) == self.gateway_port

        if not own_port and not is_pure_syn:
            return None

        with self._lock:
            self.packets_inspected += 1
            self._prune(ts)

            if is_pure_syn:
                self._per_ip_port_syns.setdefault(src_ip, deque(maxlen=4000)).append((ts, int(dst_port)))
                if self._check_port_sweep(src_ip, ts):
                    return "Reconnaissance"

            if not own_port:
                return None

            if is_ack:
                self._per_ip_acks[src_ip] = ts
                return None

            if is_rst:
                self._per_ip_rsts.setdefault(src_ip, deque(maxlen=200)).append(ts)

            if is_pure_syn:
                self._all_syns.append((ts, src_ip))
                self._per_ip_syns.setdefault(src_ip, deque(maxlen=400)).append(ts)

            if not (is_pure_syn or is_rst):
                return None

            # Ignore normal established HTTP clients that immediately follow SYN with ACK
            # unless total half-open SYN burst is clearly flooding.
            ip_syn_cnt = len(self._per_ip_syns.get(src_ip, ()))
            ip_rst_cnt = len(self._per_ip_rsts.get(src_ip, ()))
            has_recent_ack = src_ip in self._per_ip_acks

            # Count half-open (non-ACKed) SYN sources across the sliding window
            unacked_sources = {
                s for _, s in self._all_syns if s not in self._per_ip_acks
            }
            total_unacked_syns = sum(1 for _, s in self._all_syns if s not in self._per_ip_acks)

            # 1. Multi-source SYN Flood (`hping3 -S --rand-source`) -> Base DDoS
            if total_unacked_syns >= 25 and len(unacked_sources) >= 6:
                if (ts - self._last_emit_ts) >= 0.04:
                    self._last_emit_ts = ts
                    self._emit_flow(
                        FlowRecord(
                            saddr=src_ip,
                            daddr=self.gateway_ip,
                            proto="tcp",
                            stddev=0.87,
                            n_in_conn_src=91.0,
                            min_dur=1.95,
                            state_number=STATE_DDOS_SYN,
                            mean_dur=3.26,
                            n_in_conn_dst=100.0,
                            drate=0.5,
                            srate=1.0,
                            max_dur=3.97,
                            is_anomalous_hint=True,
                        )
                    )
                return "DDoS"

            # 2. Single-source SYN Flood (`hping3 -S`) -> Base DoS
            if ip_syn_cnt >= 20 and not has_recent_ack:
                if (ts - self._last_emit_ts) >= 0.04:
                    self._last_emit_ts = ts
                    self._emit_flow(
                        FlowRecord(
                            saddr=src_ip,
                            daddr=self.gateway_ip,
                            proto="tcp",
                            stddev=0.40,
                            n_in_conn_src=94.0,
                            min_dur=0.05,
                            state_number=STATE_DOS_SYN,
                            mean_dur=1.87,
                            n_in_conn_dst=94.0,
                            drate=0.0,
                            srate=2.0,
                            max_dur=3.19,
                            is_anomalous_hint=True,
                        )
                    )
                return "DoS"

            # 3. Stealth SYN Scan (`nmap -sS`: SYN+RST pairs or moderate unacked SYN probes) -> Base Reconnaissance
            if (ip_syn_cnt >= 4 and ip_rst_cnt >= 2) or (ip_syn_cnt >= 6 and not has_recent_ack):
                if (ts - self._last_emit_ts) >= 0.04:
                    self._last_emit_ts = ts
                    self._emit_flow(
                        FlowRecord(
                            saddr=src_ip,
                            daddr=self.gateway_ip,
                            proto="tcp",
                            stddev=0.002,
                            n_in_conn_src=72.0,
                            min_dur=0.005,
                            state_number=STATE_RECON_SCAN,
                            mean_dur=0.012,
                            n_in_conn_dst=82.0,
                            drate=12.0,
                            srate=78.0,
                            max_dur=0.02,
                            is_anomalous_hint=True,
                        )
                    )
                return "Reconnaissance"

            return None
