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
from server.client_registry import ClientRegistry
from server.database import DatabaseManager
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


def test_benchmark_subgraphs_have_single_hub_and_one_best_rep_per_class(tmp_path):
    """Regression: UNSW benchmark subgraphs must have <=1 target_hub, >=1 suspect_src,
    and 1 representative per attack class (DDoS/DoS/Reconnaissance) rather than duplicates."""
    manifest = load_dataset_manifest(STAGED_GRAPHS_DIR)
    if manifest is None or not BASE_MODEL_PATH.exists():
        pytest.skip("staged graphs / base model not prepared (run socctl prepare-data)")

    rt = EdgeClientRuntime(
        client_id="client3",
        server_port=_free_port(),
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

    res = rt.run_edge_xai_benchmark(samples=9, edge_threads=1, gnn_epochs=5)
    reps = res["representative_subgraphs"]
    cats = [r["category"] for r in reps]
    # Must cover all 3 known attack classes with zero duplicates (previously client3 returned 3x DDoS)
    assert len(cats) == len(set(cats)) == 3, f"Expected 3 distinct classes, got {cats}"
    assert set(cats) == {"DDoS", "DoS", "Reconnaissance"}

    for rep in reps:
        sub = rep["subgraph"]
        nodes = sub["nodes"]
        hubs = [n for n in nodes if n["role"] == "target_hub"]
        suspects = [n for n in nodes if n["role"] == "suspect_src"]
        assert len(hubs) <= 1, f"Multiple target_hubs would stack GW boxes: {hubs}"
        assert len(suspects) >= 1, f"Missing suspect_src attacker node: {nodes}"


def test_client_registry_hydrates_subgraphs_and_protects_live_from_benchmark(tmp_path):
    """Regression: BENCHMARK must not overwrite LIVE/INCIDENT cards, and /xai cards survive restart."""
    db_url = f"sqlite:///{(tmp_path / 'reg_test.db').as_posix()}"
    db = DatabaseManager(database_url=db_url, allow_sqlite_fallback=True)
    reg = ClientRegistry(db)

    bench_sub = {
        "nodes": [{"id": "node_a", "role": "suspect_src"}, {"id": "node_b", "role": "target_hub"}],
        "edges": [{"source": "node_a", "target": "node_b", "importance": 0.9, "is_important": True}],
        "method": "Edge_GradXInput",
        "fidelity_plus": 0.85,
        "fidelity_minus": 0.05,
        "sparsity": 75.0,
        "latency_ms": 4.2,
    }
    live_sub = {
        "nodes": [{"id": "node_k", "role": "suspect_src"}, {"id": "node_g", "role": "target_hub"}],
        "edges": [{"source": "node_k", "target": "node_g", "importance": 1.0, "is_important": True}],
        "method": "Hybrid_Rollout",
        "fidelity_plus": 0.91,
        "fidelity_minus": 0.02,
        "sparsity": 65.0,
        "latency_ms": 5.1,
    }

    # 1. Fresh benchmark populates client1 and client2
    reg.record_domain_subgraph("client1", "smart_home", "BENCHMARK", "DDoS", bench_sub)
    reg.record_domain_subgraph("client2", "smart_factory", "BENCHMARK", "DoS", bench_sub)
    latest = reg.get_latest_domain_subgraphs()
    assert latest["client1"]["source_kind"] == "BENCHMARK"
    assert latest["client1"]["predicted_class"] == "DDoS"

    # 2. LIVE detection replaces BENCHMARK on client1
    reg.record_domain_subgraph("client1", "smart_home", "LIVE", "Slowloris", live_sub)
    assert reg.get_latest_domain_subgraphs()["client1"]["source_kind"] == "LIVE"
    assert reg.get_latest_domain_subgraphs()["client1"]["predicted_class"] == "Slowloris"

    # 3. Subsequent BENCHMARK must NOT clobber active LIVE card on client1
    reg.record_domain_subgraph("client1", "smart_home", "BENCHMARK", "Reconnaissance", bench_sub)
    assert reg.get_latest_domain_subgraphs()["client1"]["source_kind"] == "LIVE"
    assert reg.get_latest_domain_subgraphs()["client1"]["predicted_class"] == "Slowloris"

    # 4. Simulate Server restart: new ClientRegistry hydrates client1 (LIVE) and client2 (BENCHMARK) from DB
    reg2 = ClientRegistry(db)
    rehydrated = reg2.get_latest_domain_subgraphs()
    assert rehydrated["client1"]["source_kind"] == "LIVE"
    assert rehydrated["client1"]["predicted_class"] == "Slowloris"
    assert rehydrated["client2"]["source_kind"] == "BENCHMARK"
    assert rehydrated["client2"]["predicted_class"] == "DoS"
    db.close()
