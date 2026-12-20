"""Regression: `socctl benchmark-xai` must not leak stored UNSW test graphs into the live Edge XAI panel.

Before the fix, the Edge copied the first benchmark sample (e.g. a UNSW DDoS test graph on client3)
into DefenseWorker's live "latest subgraph" with a hard-coded 99% confidence, so an idle node showed
"DDoS (99.0%)" although no traffic had been classified as an attack.
"""
from __future__ import annotations

import socket
from pathlib import Path

import pytest

from data_pipeline.csv_to_graphs import load_dataset_manifest
from edge_client.main import EdgeClientRuntime
from shared.config import BASE_MODEL_PATH, STAGED_GRAPHS_DIR


def _free_port() -> int:
    # Bind UDP first: avoids Hyper-V reserved UDP ranges (WinError 10013) on Windows.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as su:
        su.bind(("127.0.0.1", 0))
        return int(su.getsockname()[1])


def test_benchmark_does_not_touch_live_xai_panel_and_reports_real_confidence(tmp_path):
    manifest = load_dataset_manifest(STAGED_GRAPHS_DIR)
    if manifest is None or not BASE_MODEL_PATH.exists():
        pytest.skip("staged graphs / base model not prepared (run socctl prepare-data)")

    rt = EdgeClientRuntime(
        client_id="client3",
        server_port=_free_port(),  # nothing listens here: Cloud round trip fails fast and is caught
        flower_port=_free_port(),
        ui_port=_free_port(),
        gateway_port=_free_port(),
        storage_root=tmp_path / "edge_storage",
        base_model_path=BASE_MODEL_PATH,
        enable_flower=False,
        enable_scapy=False,
    )
    graph_file = Path(manifest["clients"]["client3"]["graph_file"])
    rt.graph_store.save_provisioned_bytes(graph_file.read_bytes())
    assert rt.defense_worker.get_latest_subgraph() is None

    res = rt.run_edge_xai_benchmark(samples=3, edge_threads=1, gnn_epochs=5)
    reps = res["representative_subgraphs"]
    assert reps, "benchmark produced no representative subgraphs"

    # 1. The live panel only shows DefenseWorker detections, never benchmark samples
    assert rt.defense_worker.get_latest_subgraph() is None
    assert rt.get_state_snapshot()["latest_subgraph"] is None

    # 2. Confidence is the model's real softmax probability, not a hard-coded 0.99
    snap = rt.model_store.get_snapshot()
    selected = rt.graph_store.sample_known_attack_test_graphs(snap.model, max_samples=3, device="cpu")
    assert len(selected) >= len(reps)
    for rep, (true_cls, cname, g) in zip(reps, selected):
        assert rep["category"] == cname and rep["class_id"] == true_cls
        expected = rt._class_probability(snap.model, g, true_cls)
        assert 0.0 < rep["confidence"] <= 1.0
        assert rep["confidence"] == pytest.approx(round(expected, 4), abs=1e-4)
        assert f"({expected * 100:.1f}%)" in rep["subgraph"]["explanation_vi"]
