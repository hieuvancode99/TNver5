"""Central configuration constants for TNver5 (1 Cloud Server + 3 Edge Clients)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

# Ensure local gRPC (Flower) and localhost clients never tunnel loopback through system HTTP proxies
os.environ.setdefault("grpc_enable_http_proxy", "0")
_no_proxy = os.environ.get("NO_PROXY", "")
for _h in ("127.0.0.1", "localhost", "::1"):
    if _h not in _no_proxy:
        _no_proxy = f"{_no_proxy},{_h}" if _no_proxy else _h
os.environ["NO_PROXY"] = _no_proxy
os.environ["no_proxy"] = _no_proxy

# Project root & directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

BASE_MODEL_PATH = PROJECT_ROOT / "fed_gat_global_model_4cls.pth"
DATA_DIR = PROJECT_ROOT / "data"
STAGED_GRAPHS_DIR = DATA_DIR / "staged_graphs"
MODELS_DIR = PROJECT_ROOT / "models"
EDGE_STORAGE_DIR = PROJECT_ROOT / "edge_storage"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_CSV_PATH = DATA_DIR / "UNSW_2018_IoT_Botnet_Final_10_Best.csv"

# Model architecture constants (100% match with fed_gat_global_model_4cls.pth & Doan.ipynb)
SEED = 42
NODE_DIM = 4
EDGE_DIM = 10
HIDDEN_DIM = 64
GAT_HEADS = 4
EMBEDDING_DIM = 128  # global_mean_pool (64) || global_max_pool (64)

BASE_CLASS_NAMES: List[str] = ["Normal", "DDoS", "DoS", "Reconnaissance"]
CATEGORY_MAP: Dict[str, int] = {name: idx for idx, name in enumerate(BASE_CLASS_NAMES)}

CSV_USE_COLS: List[str] = [
    "proto",
    "saddr",
    "daddr",
    "seq",
    "stddev",
    "N_IN_Conn_P_SrcIP",
    "min",
    "state_number",
    "mean",
    "N_IN_Conn_P_DstIP",
    "drate",
    "srate",
    "max",
    "attack",
    "category",
]

EDGE_FEATURE_COLS: List[str] = [
    "proto",
    "stddev",
    "N_IN_Conn_P_SrcIP",
    "min",
    "state_number",
    "mean",
    "N_IN_Conn_P_DstIP",
    "drate",
    "srate",
    "max",
]

# Default UNSW protocol mapping (sorted alphabetically by LabelEncoder in Doan.ipynb)
DEFAULT_PROTO_MAP: Dict[str, int] = {
    "arp": 0,
    "icmp": 1,
    "ipv6-icmp": 2,
    "tcp": 3,
    "udp": 4,
}

# 3 Edge Clients Topology
NUM_CLIENTS = 3
CLIENT_CONFIGS: Dict[str, Dict[str, object]] = {
    "client1": {
        "client_id": "client1",
        "client_index": 1,
        "domain": "smart_home",
        "display_name": "Smart Home Edge",
        "ui_port": 8001,
        "gateway_port": 9001,
        "subnet_prefix": "10.0.1",
    },
    "client2": {
        "client_id": "client2",
        "client_index": 2,
        "domain": "smart_factory",
        "display_name": "Smart Factory Edge",
        "ui_port": 8002,
        "gateway_port": 9002,
        "subnet_prefix": "10.0.2",
    },
    "client3": {
        "client_id": "client3",
        "client_index": 3,
        "domain": "smart_hospital",
        "display_name": "Smart Hospital Edge",
        "ui_port": 8003,
        "gateway_port": 9003,
        "subnet_prefix": "10.0.3",
    },
}

# Network defaults
SERVER_HOST = os.getenv("TNVER5_SERVER_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("TNVER5_SERVER_PORT", "8000"))
FLOWER_HOST = os.getenv("TNVER5_FLOWER_HOST", "0.0.0.0")
FLOWER_PORT = int(os.getenv("TNVER5_FLOWER_PORT", "8080"))

# Database URL (Docker PostgreSQL 16 default; override via DATABASE_URL env var)
DEFAULT_DATABASE_URL = (
    "postgresql+psycopg://tnver5:tnver5_pass@localhost:5432/tnver5_soc"
)
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)

# Privacy & Mitigation defaults
MITIGATION_MODE = os.getenv("TNVER5_MITIGATION_MODE", "surgical")  # "surgical" | "strict_ip_drop"
DP_NOISE_SIGMA = float(os.getenv("TNVER5_DP_SIGMA", "0.05"))
ENABLE_SCAPY_SNIFFER = os.getenv("TNVER5_ENABLE_SCAPY", "0").strip().lower() in ("1", "true", "yes")

# IoT Gateway bounded resource limits & Dual-Condition Incident Trigger thresholds
GATEWAY_CONN_POOL_MAX = 24
GATEWAY_BODY_BUFFER_MAX = 16
GATEWAY_UDP_QUEUE_MAX = 128

TRIGGER_CONN_POOL_PCT = 80.0
TRIGGER_CONN_POOL_SECS = 3.0
TRIGGER_HTTP_503_RATE = 40.0
TRIGGER_BODY_BUFFER_PCT = 80.0
TRIGGER_BODY_BUFFER_SECS = 3.0
TRIGGER_AUTH_401_5S = 15
TRIGGER_UDP_DROP_PCT = 35.0
TRIGGER_CPU_LOAD_PCT = 90.0
TRIGGER_CPU_HIGH_SECS = 3.0
TRIGGER_404_BURST_5S = 25
TRIGGER_404_RATE_PCT = 60.0
TRIGGER_INJECTION_5S = 6
TRIGGER_HTTP_RPS_5S = 60

# Pre-Release Validation Gate thresholds
VALIDATION_GATE_BASE_4CLS_MIN = 95.0
VALIDATION_GATE_NEW_CLS_MIN = 90.0

# Federated FCIL defaults: 12 Flower rounds x 3 local epochs (36 epochs budget). Only the victim
# client sees the new class, so after FedAvg it needs more rounds to converge: with 5-8 rounds it
# was still below 90% on a held-out OOD window the victim never trained on.
FCIL_DEFAULT_FL_ROUNDS = 12
FCIL_DEFAULT_EPOCHS = 36

# Custom flow state_number semantics for live IoT Gateway & optional Scapy L3/L4 extraction
STATE_RECON_SCAN = 1.5
STATE_NORMAL_CON = 2.0
STATE_DDOS_SYN = 3.52
STATE_DOS_SYN = 3.78
STATE_AUTH_BRUTEFORCE = 7.0
STATE_SLOWLORIS_HALFOPEN = 8.0
STATE_UDP_QUEUE_OVERFLOW = 9.0
STATE_SLOW_POST_BODY = 10.0
STATE_ENDPOINT_FUZZING_404 = 11.0
STATE_APP_INJECTION_500 = 12.0
STATE_HTTP_COMPUTE_FLOOD = 13.0
