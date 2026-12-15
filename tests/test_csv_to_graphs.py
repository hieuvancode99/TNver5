"""Phase 1 & M10 Verification: CSV-to-Graph pipeline, 3-client split, BotnetGAT compatibility, and Hybrid XAI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from data_pipeline.csv_to_graphs import (
    evaluate_model_on_graphs,
    load_dataset_manifest,
    prepare_data_pipeline,
)
from shared.config import BASE_CLASS_NAMES, BASE_MODEL_PATH, DEFAULT_CSV_PATH, STAGED_GRAPHS_DIR
from shared.gat_model import BotnetGAT, compute_file_sha256, load_model_checkpoint
from shared.xai_engine import (
    benchmark_xai_with_threads,
    compute_edge_grad_x_input,
    compute_hybrid_rollout,
    compute_pure_attention_rollout,
    eval_subgraph_metrics,
    extract_important_subgraph,
)


def _create_synthetic_csv(path: Path, sep: str = ",") -> Path:
    rng = np.random.default_rng(42)
    rows = []
    seq = 1
    for cat, atk, n_rows in [
        ("Normal", 0, 120),
        ("DDoS", 1, 240),
        ("DoS", 1, 240),
        ("Reconnaissance", 1, 240),
        ("Theft", 1, 15),  # Must be filtered out
    ]:
        for i in range(n_rows):
            rows.append(
                {
                    "proto": "tcp" if i % 2 == 0 else "udp",
                    "saddr": f"192.168.100.{(i % 8) + 10}",
                    "daddr": "192.168.100.7",
                    "seq": seq,
                    "stddev": float(rng.uniform(0.01, 1.5)),
                    "N_IN_Conn_P_SrcIP": int(rng.integers(5, 100)),
                    "min": float(rng.uniform(0.0, 2.0)),
                    "state_number": int(rng.integers(1, 5)),
                    "mean": float(rng.uniform(0.01, 3.0)),
                    "N_IN_Conn_P_DstIP": int(rng.integers(5, 100)),
                    "drate": float(rng.uniform(0.0, 15.0)),
                    "srate": float(rng.uniform(0.0, 50.0)),
                    "max": float(rng.uniform(0.02, 4.5)),
                    "attack": atk,
                    "category": cat,
                }
            )
            seq += 1
    pd.DataFrame(rows).to_csv(path, sep=sep, index=False)
    return path


def test_csv_to_graphs_synthetic_comma_delimiter(tmp_path: Path):
    csv_file = _create_synthetic_csv(tmp_path / "mini_unsw.csv", sep=",")
    out_dir = tmp_path / "staged"

    manifest = prepare_data_pipeline(
        csv_path=csv_file,
        num_clients=3,
        output_dir=out_dir,
        base_model_path=BASE_MODEL_PATH,
        train_norm_per_client=12,
        train_atk_per_class=6,
        test_norm_per_client=4,
        test_atk_per_class=2,
        max_attack_rows_per_class=200,
    )

    assert manifest["num_clients"] == 3
    assert set(manifest["clients"].keys()) == {"client1", "client2", "client3"}
    assert "Theft" not in manifest["raw_flow_counts"]
    assert len(manifest["reference_scaler"]["mean"]) == 10
    assert len(manifest["reference_scaler"]["scale"]) == 10

    for cid, info in manifest["clients"].items():
        pt_path = Path(info["graph_file"])
        assert pt_path.exists()
        assert compute_file_sha256(pt_path) == info["sha256"]
        graphs = torch.load(pt_path, weights_only=False)
        assert len(graphs) == info["total_graphs"] == 40
        g0 = graphs[0]
        assert g0.x.shape[1] == 4
        assert g0.edge_attr.shape[1] == 10
        assert g0.edge_index.shape[0] == 2
        assert hasattr(g0, "edge_y") and hasattr(g0, "split")
        assert all(not hasattr(g, "ip_list") for g in graphs), "Staged client graphs on Server must not store raw ip_list"

    replay_path = Path(manifest["server_base_replay"]["path"])
    assert replay_path.exists()
    replay = torch.load(replay_path, weights_only=False)
    assert len(replay["train"]) > 0 and len(replay["val"]) > 0


def test_base_4class_model_strict_load_and_dynamic_expansion():
    assert BASE_MODEL_PATH.exists(), "fed_gat_global_model_4cls.pth must exist at project root"
    model, info = load_model_checkpoint(BASE_MODEL_PATH, device="cpu")
    assert info["class_names"] == BASE_CLASS_NAMES
    assert model.num_classes == 4

    # Deterministic forward pass before expansion
    x = torch.randn(6, 4)
    ei = torch.tensor([[0, 1, 2, 3, 4], [5, 5, 5, 5, 5]], dtype=torch.long)
    ea = torch.randn(5, 10)
    with torch.no_grad():
        logits_before, emb_before = model(x, ei, edge_attr=ea, return_embedding=True)
    assert logits_before.shape == (1, 4)
    assert emb_before.shape == (1, 128)

    # Expand 4 -> 5 -> 6 and verify original 4 class logits are preserved 100% verbatim!
    model.expand_classes(5)
    model.expand_classes(6)
    assert model.num_classes == 6
    with torch.no_grad():
        logits_after = model(x, ei, edge_attr=ea)
    assert logits_after.shape == (1, 6)
    assert torch.allclose(logits_before, logits_after[:, :4], atol=1e-6)


def test_real_unsw_staged_graphs_and_xai_metrics():
    """Verify real UNSW staged graphs (built from data/UNSW_2018_IoT_Botnet_Final_10_Best.csv)
    achieve >=90% accuracy with fed_gat_global_model_4cls.pth and produce valid XAI metrics."""
    manifest = load_dataset_manifest(STAGED_GRAPHS_DIR)
    if manifest is None:
        assert DEFAULT_CSV_PATH.exists()
        manifest = prepare_data_pipeline(csv_path=DEFAULT_CSV_PATH, num_clients=3)

    ver = manifest["base_model_verification"]
    assert ver["global_test"]["accuracy"] >= 90.0
    assert ver["server_replay_val"]["accuracy"] >= 95.0

    # Verify Hybrid XAI + Subgraph-Only Privacy pruning + thread-controlled Edge vs Cloud timing
    model, _ = load_model_checkpoint(BASE_MODEL_PATH, device="cpu")
    c1_graphs = torch.load(manifest["clients"]["client1"]["graph_file"], weights_only=False)
    assert all(not hasattr(g, "ip_list") for g in c1_graphs), "Staged client1 graphs must not store raw ip_list"
    atk_graph = next(g for g in c1_graphs if g.split == "test" and int(g.y.item()) in (1, 2, 3))

    grad_scores, grad_ms = compute_edge_grad_x_input(model, atk_graph, target_cls=int(atk_graph.y.item()))
    assert grad_scores.shape[0] == atk_graph.num_edges
    assert grad_ms >= 0.0

    pure_scores, _ = compute_pure_attention_rollout(model, atk_graph)
    assert pure_scores.shape[0] == atk_graph.num_edges

    att_scores, att_ms = compute_hybrid_rollout(model, atk_graph)
    assert att_scores.shape[0] == atk_graph.num_edges
    assert att_ms >= 0.0

    m = eval_subgraph_metrics(model, atk_graph, grad_scores, target_cls=int(atk_graph.y.item()))
    assert -1.0 <= m["fidelity_plus"] <= 1.0
    assert -1.0 <= m["fidelity_minus"] <= 1.0
    assert 0.0 <= m["sparsity"] <= 100.0
    assert m["hit_rate"] is not None

    pruned, mask = extract_important_subgraph(atk_graph, att_scores, threshold=0.45)
    assert 0 < pruned.num_edges < atk_graph.num_edges

    gnn_scores, gnn_edge_ms = benchmark_xai_with_threads(
        model, atk_graph, method="GNNExplainer", num_threads=1, gnn_epochs=40
    )
    assert gnn_scores.shape[0] == atk_graph.num_edges
    assert gnn_edge_ms > 0.0
