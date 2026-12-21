"""Domain-Invariant Live Flow-to-Graph Extractor for IoT Gateway traffic."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence
import time

import numpy as np
import torch
from torch_geometric.data import Data

from shared.config import (
    DEFAULT_PROTO_MAP,
    EDGE_DIM,
    EDGE_FEATURE_COLS,
    STATE_DDOS_SYN,
    STATE_DOS_SYN,
    STATE_NORMAL_CON,
    STATE_RECON_SCAN,
)


# L3/L4 Scapy-sniffer rule signatures that map 1:1 to a trained Base class. When the
# packet-counting rule has already confirmed one of these, the window carries that
# signature so the Defense Worker can trust it as In-Distribution (see defense_worker).
_L34_STATE_TO_CLASS: Dict[float, str] = {
    round(STATE_RECON_SCAN, 2): "Reconnaissance",
    round(STATE_DDOS_SYN, 2): "DDoS",
    round(STATE_DOS_SYN, 2): "DoS",
}


# Fallback UNSW-BoT-IoT global scaler parameters (overwritten once dataset_manifest.json is loaded)
DEFAULT_SCALER_MEAN = np.array(
    [3.42, 0.45, 58.0, 0.58, 2.88, 1.28, 62.0, 6.2, 1800.0, 1.72],
    dtype=np.float32,
)
DEFAULT_SCALER_SCALE = np.array(
    [0.88, 0.72, 34.0, 1.25, 1.35, 1.48, 38.0, 85.0, 28000.0, 1.82],
    dtype=np.float32,
)


@dataclass
class FlowRecord:
    """Single observed network/gateway flow event (TCP/HTTP/UDP)."""

    saddr: str
    daddr: str
    proto: str = "tcp"
    stddev: float = 0.02
    n_in_conn_src: float = 12.0
    min_dur: float = 0.01
    state_number: float = STATE_NORMAL_CON
    mean_dur: float = 0.05
    n_in_conn_dst: float = 8.0
    drate: float = 2.0
    srate: float = 2.0
    max_dur: float = 0.08
    is_anomalous_hint: bool = False
    timestamp: float = field(default_factory=time.time)

    def to_raw_edge_vector(self, proto_map: Dict[str, int]) -> np.ndarray:
        proto_id = float(proto_map.get(self.proto.lower(), proto_map.get("tcp", 3)))
        return np.array(
            [
                proto_id,
                float(self.stddev),
                float(self.n_in_conn_src),
                float(self.min_dur),
                float(self.state_number),
                float(self.mean_dur),
                float(self.n_in_conn_dst),
                float(self.drate),
                float(self.srate),
                float(self.max_dur),
            ],
            dtype=np.float32,
        )


class LiveFlowGraphExtractor:
    """Buffers live FlowRecords from IoTGateway and constructs standardized PyG Graphs."""

    def __init__(
        self,
        window_min: int = 35,
        window_max: int = 48,
        burst_flush_min: int = 16,
        burst_flush_interval: float = 0.9,
        scaler_mean: Optional[Sequence[float]] = None,
        scaler_scale: Optional[Sequence[float]] = None,
        proto_map: Optional[Dict[str, int]] = None,
    ) -> None:
        self.window_min = window_min
        self.window_max = window_max
        self.burst_flush_min = burst_flush_min
        self.burst_flush_interval = burst_flush_interval

        self.scaler_mean = (
            np.array(scaler_mean, dtype=np.float32)
            if scaler_mean is not None
            else DEFAULT_SCALER_MEAN.copy()
        )
        self.scaler_scale = (
            np.array(scaler_scale, dtype=np.float32)
            if scaler_scale is not None
            else DEFAULT_SCALER_SCALE.copy()
        )
        self.scaler_scale = np.where(self.scaler_scale < 1e-6, 1.0, self.scaler_scale)
        self.proto_map: Dict[str, int] = dict(proto_map or DEFAULT_PROTO_MAP)

        self._buffer: Deque[FlowRecord] = deque(maxlen=400)
        self._bg_ring: Deque[FlowRecord] = deque(maxlen=60)
        self._last_flush_ts: float = time.time()

    def update_scaler(
        self,
        mean: Sequence[float],
        scale: Sequence[float],
        proto_map: Optional[Dict[str, int]] = None,
    ) -> None:
        self.scaler_mean = np.array(mean, dtype=np.float32)
        s = np.array(scale, dtype=np.float32)
        self.scaler_scale = np.where(s < 1e-6, 1.0, s)
        if proto_map:
            self.proto_map = {str(k).lower(): int(v) for k, v in proto_map.items()}

    def add_flow(self, record: FlowRecord) -> None:
        self._buffer.append(record)
        if not record.is_anomalous_hint:
            self._bg_ring.append(record)

    def add_flows(self, records: Sequence[FlowRecord]) -> None:
        for r in records:
            self.add_flow(r)

    def clear(self) -> None:
        self._buffer.clear()
        self._last_flush_ts = time.time()

    def ready_to_flush(self) -> bool:
        n = len(self._buffer)
        if n >= self.window_min:
            return True
        now = time.time()
        anom_count = sum(1 for f in self._buffer if f.is_anomalous_hint)
        if anom_count >= 5 and (now - self._last_flush_ts) >= self.burst_flush_interval:
            return True
        if n >= self.burst_flush_min and (now - self._last_flush_ts) >= 2.5:
            return True
        return False

    def pop_graph(self) -> Optional[Data]:
        if not self.ready_to_flush():
            return None

        take = min(len(self._buffer), self.window_max)
        window: List[FlowRecord] = [self._buffer.popleft() for _ in range(take)]

        # If fast-flushed during an attack burst, pad with recent benign background flows to 36..44 edges
        # so the resulting window matches BotnetGAT's 35..50 edge structural distribution!
        if len(window) < self.window_min and self._bg_ring:
            needed = self.window_min - len(window)
            bg_list = list(self._bg_ring)
            for i in range(needed):
                window.append(bg_list[i % len(bg_list)])

        self._last_flush_ts = time.time()
        return self.build_graph(window)

    def build_graph(self, window: Sequence[FlowRecord]) -> Data:
        """Exact create_graph_from_window feature layout (4 node features, 10 edge features)."""
        if not window:
            return Data(
                x=torch.zeros((1, 4), dtype=torch.float32),
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                edge_attr=torch.zeros((0, EDGE_DIM), dtype=torch.float32),
                ip_list=["10.0.0.1"],
            )

        unique_ips: List[str] = []
        ip_to_id: Dict[str, int] = {}
        for f in window:
            for ip in (f.saddr, f.daddr):
                if ip not in ip_to_id:
                    ip_to_id[ip] = len(unique_ips)
                    unique_ips.append(ip)

        src_nodes = [ip_to_id[f.saddr] for f in window]
        dst_nodes = [ip_to_id[f.daddr] for f in window]
        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)

        raw_mat = np.stack([f.to_raw_edge_vector(self.proto_map) for f in window], axis=0)
        scaled_mat = (raw_mat - self.scaler_mean[None, :]) / self.scaler_scale[None, :]
        # Clip extreme outliers slightly for numerical stability while keeping distinct signatures
        scaled_mat = np.clip(scaled_mat, -12.0, 20.0).astype(np.float32)

        edge_attr = torch.tensor(scaled_mat, dtype=torch.float32)

        num_nodes = len(unique_ips)
        num_edges_f = float(len(window))
        node_features = np.zeros((num_nodes, 4), dtype=np.float32)

        # Scaled srate is column 8, scaled drate is column 7 (exact match with Doan.ipynb!)
        srate_col = EDGE_FEATURE_COLS.index("srate")
        drate_col = EDGE_FEATURE_COLS.index("drate")

        sent_lists: Dict[int, List[float]] = {i: [] for i in range(num_nodes)}
        rcvd_lists: Dict[int, List[float]] = {i: [] for i in range(num_nodes)}
        for idx_e, (s_i, d_i) in enumerate(zip(src_nodes, dst_nodes)):
            sent_lists[s_i].append(float(scaled_mat[idx_e, srate_col]))
            rcvd_lists[d_i].append(float(scaled_mat[idx_e, drate_col]))

        for idx_n in range(num_nodes):
            s_vals = sent_lists[idx_n]
            r_vals = rcvd_lists[idx_n]
            node_features[idx_n, 0] = len(s_vals) / num_edges_f
            node_features[idx_n, 1] = len(r_vals) / num_edges_f
            node_features[idx_n, 2] = float(np.mean(s_vals)) if s_vals else 0.0
            node_features[idx_n, 3] = float(np.mean(r_vals)) if r_vals else 0.0

        x = torch.tensor(node_features, dtype=torch.float32)

        # Dominant confirmed L3/L4 signature in this window (DoS / DDoS / Reconnaissance),
        # if the Scapy sniffer rule flagged one. None for L7 / benign windows.
        sig_counts: Dict[str, int] = {}
        for f in window:
            if f.is_anomalous_hint:
                cls = _L34_STATE_TO_CLASS.get(round(float(f.state_number), 2))
                if cls:
                    sig_counts[cls] = sig_counts.get(cls, 0) + 1
        l34_sig_class = max(sig_counts, key=sig_counts.get) if sig_counts else None

        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            ip_list=unique_ips,
            l34_sig_class=l34_sig_class,
        )
