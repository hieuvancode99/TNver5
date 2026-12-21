"""Subgraph explanation (`SubgraphAnonymizer.anonymize_subgraph_view`) across edge cases.

Most cases use hand-made graphs + fixed XAI scores so each rule is checked on its own:
roles (attacker / Gateway / peer), Vietnamese wording, confidence formatting and Cloud privacy.
The last test runs the real BotnetGAT + Hybrid_Rollout on a live-like Kali window.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from shared.anonymizer import SubgraphAnonymizer, count_raw_ip_leaks


def _graph(ip_list, edges, n_feat=10, seed=0):
    gen = torch.Generator().manual_seed(seed)
    src = [s for s, _ in edges]
    dst = [d for _, d in edges]
    g = Data(
        x=torch.rand(len(ip_list), 4, generator=gen),
        edge_index=torch.tensor([src, dst], dtype=torch.long).view(2, -1),
        edge_attr=torch.rand(len(edges), n_feat, generator=gen),
    )
    g.ip_list = list(ip_list)
    return g


def _view(anon, g, scores, cls="DoS", conf=0.9, local=True, **kw):
    return anon.anonymize_subgraph_view(
        g,
        torch.as_tensor(scores, dtype=torch.float32),
        {"fidelity_plus": 0.9, "fidelity_minus": 0.05, "sparsity": 60.0},
        method="test",
        predicted_class=cls,
        confidence=conf,
        domain="smart_home",
        include_local_masked_ip=local,
        **kw,
    )


def _roles(sub):
    return {n.display_label or n.id: n.role for n in sub.nodes}


@pytest.fixture()
def anon(tmp_path: Path) -> SubgraphAnonymizer:
    return SubgraphAnonymizer("client1", storage_root=tmp_path / "salt")


# Gateway 10.0.1.1 (idx 0), 3 sensors (idx 1..3), Kali 172.16.40.13 (idx 4)
IPS = ["10.0.1.1", "10.0.1.11", "10.0.1.12", "10.0.1.13", "172.16.40.13"]


def _attack_window():
    edges = [(1, 0)] * 3 + [(2, 0)] * 3 + [(3, 0)] * 2 + [(4, 0)] * 14
    scores = [0.05] * 8 + [0.95] * 14
    return _graph(IPS, edges), scores


def test_known_attack_marks_attacker_and_gateway(anon):
    g, sc = _attack_window()
    sub = _view(anon, g, sc, cls="Reconnaissance", conf=0.986)
    roles = _roles(sub)
    assert roles["172.16.***.13"] == "suspect_src"
    assert roles["Gateway Smart Home"] == "target_hub"
    assert [n.role for n in sub.nodes].count("suspect_src") == 1
    imp = [e for e in sub.edges if e.is_important]
    assert len(imp) == 1 and imp[0].flow_count == 14
    assert sub.explanation_vi.startswith("BotnetGAT nhận diện Reconnaissance (98.6%) vì nút 172.16.***.13")
    assert "14 luồng" in sub.explanation_vi and "tới Gateway Smart Home" in sub.explanation_vi


def test_cloud_view_has_zero_ip_strings(anon):
    g, sc = _attack_window()
    sub = _view(anon, g, sc, cls="Reconnaissance", local=False)
    dump = sub.model_dump_json()
    assert count_raw_ip_leaks(dump) == []
    assert "172.16" not in dump and "10.0." not in dump
    assert all(n.display_label is None for n in sub.nodes)
    assert "Gateway đích (node_" in sub.explanation_vi


def test_many_flow_link_beats_single_flow_with_same_peak(anon):
    """A 14-flow attacker link must rank above a 1-flow sensor link with an equal peak score."""
    edges = [(1, 0)] + [(4, 0)] * 14 + [(2, 0)] * 5
    sc = [1.0] + [0.97] * 14 + [0.02] * 5
    sub = _view(anon, _graph(IPS, edges), sc, cls="DDoS")
    imp = [e for e in sub.edges if e.is_important]
    assert imp[0].flow_count == 14
    assert "nút 172.16.***.13" in sub.explanation_vi


def test_multi_source_attack_has_one_hub_and_several_attackers(anon):
    ips = ["10.0.1.1", "10.0.1.11", "172.16.50.20", "172.16.50.21", "172.16.50.22"]
    edges = [(1, 0)] * 6 + [(2, 0)] * 5 + [(3, 0)] * 5 + [(4, 0)] * 5
    sc = [0.03] * 6 + [0.9] * 15
    sub = _view(anon, _graph(ips, edges), sc, cls="DDoS")
    roles = [n.role for n in sub.nodes]
    assert roles.count("target_hub") == 1
    assert roles.count("suspect_src") == 3
    assert _roles(sub)["Cảm biến .11"] == "peer"


def test_normal_window_has_no_attacker(anon):
    edges = [(1, 0)] * 4 + [(2, 0)] * 4 + [(3, 0)]
    sc = [0.1] * 8 + [1.0]
    sub = _view(anon, _graph(IPS[:4], edges), sc, cls="Normal", conf=0.99)
    assert all(n.role != "suspect_src" for n in sub.nodes)
    assert "không có nguồn tấn công" in sub.explanation_vi
    assert "Nguồn tấn công" not in sub.explanation_vi and "nhận diện" not in sub.explanation_vi


def test_ood_wording_has_no_known_class_percentage(anon):
    g, sc = _attack_window()
    sub = _view(anon, g, sc, cls="Unknown_OOD", conf=0.81)
    assert sub.explanation_vi.startswith("Phát hiện lưu lượng lạ (Unknown_OOD)")
    assert "%" not in sub.explanation_vi
    assert "chưa tự chặn" in sub.explanation_vi
    assert _roles(sub)["172.16.***.13"] == "suspect_src"


def test_incident_wording_asks_soc_to_label(anon):
    g, sc = _attack_window()
    sub = _view(anon, g, sc, cls="Sự cố SERVICE_EXHAUSTION", conf=0.61, local=False)
    assert sub.explanation_vi.startswith("Sự cố SERVICE_EXHAUSTION (chưa có nhãn, cần SOC gán nhãn)")
    assert "%" not in sub.explanation_vi
    assert count_raw_ip_leaks(sub.model_dump_json()) == []


def test_gateway_sending_out_is_not_called_attack_source(anon):
    ips = ["10.0.1.1", "172.16.7.7", "10.0.1.12", "10.0.1.13"]
    edges = [(0, 1)] * 3 + [(2, 0), (3, 0)]
    sc = [1.0, 0.95, 0.9, 0.1, 0.05]
    sub = _view(anon, _graph(ips, edges), sc)
    hub = next(n for n in sub.nodes if n.role == "target_hub")
    remote = next(n for n in sub.nodes if n.role == "suspect_src")
    assert hub.display_label == "Gateway Smart Home"
    assert remote.display_label == "172.16.***.7" and remote.role_label == "Nút nghi vấn"
    assert "Gateway Smart Home (node_" in sub.explanation_vi
    assert "gửi 3 luồng" in sub.explanation_vi and "tới nút 172.16.***.7" in sub.explanation_vi


def test_self_loop_wording(anon):
    g = _graph(["10.0.1.1"], [(0, 0), (0, 0)])
    sub = _view(anon, g, [0.9, 1.0])
    assert len(sub.nodes) == 1 and sub.nodes[0].role == "target_hub"
    assert "tự gửi 2 luồng" in sub.explanation_vi and "tới chính nó" in sub.explanation_vi


def test_single_edge(anon):
    g = _graph(["172.16.9.9", "10.0.1.1"], [(0, 1)])
    sub = _view(anon, g, [1.0])
    assert _roles(sub) == {"172.16.***.9": "suspect_src", "Gateway Smart Home": "target_hub"}
    assert "1 luồng" in sub.explanation_vi


@pytest.mark.parametrize("conf, expected", [(0.986, "(98.6%)"), (98.0, "(98.0%)"), (250.0, "(100.0%)")])
def test_confidence_is_shown_as_percentage_in_range(anon, conf, expected):
    g = _graph(["172.16.9.9", "10.0.1.1"], [(0, 1)])
    sub = _view(anon, g, [1.0], conf=conf)
    assert expected in sub.explanation_vi
    assert "9800" not in sub.explanation_vi


def test_zero_confidence_has_no_percentage(anon):
    g = _graph(["172.16.9.9", "10.0.1.1"], [(0, 1)])
    assert "%" not in _view(anon, g, [1.0], conf=0.0).explanation_vi


def test_uniform_scores_still_pick_the_heaviest_link(anon):
    g, _ = _attack_window()
    sub = _view(anon, g, [0.5] * g.num_edges, cls="Reconnaissance")
    imp = [e for e in sub.edges if e.is_important]
    assert len(imp) >= 1 and imp[0].flow_count == 14


def test_few_edge_features_use_fallback_text(anon):
    g = _graph(["10.0.1.1", "172.16.1.2", "10.0.1.5"], [(1, 0), (2, 0)], n_feat=3)
    sub = _view(anon, g, [1.0, 0.1])
    assert sub.top_features == []
    assert "chưa đủ đặc trưng" in sub.explanation_vi


def test_nodes_without_edges(anon):
    g = Data(x=torch.rand(3, 4), edge_index=torch.zeros(2, 0, dtype=torch.long), edge_attr=torch.zeros(0, 10))
    g.ip_list = ["10.0.1.1", "10.0.1.2", "10.0.1.3"]
    sub = _view(anon, g, [], cls="Normal", conf=0.0)
    assert sub.nodes == [] and sub.edges == []
    assert sub.explanation_vi == "Cửa sổ không có luồng nào để giải thích."


def test_empty_graph(anon):
    g = Data(x=torch.zeros(0, 4), edge_index=torch.zeros(2, 0, dtype=torch.long), edge_attr=torch.zeros(0, 10))
    sub = _view(anon, g, [], cls="Normal", conf=0.0)
    assert sub.nodes == [] and sub.edges == [] and sub.explanation_vi == ""


def test_graph_without_ip_list_never_prints_placeholder_ips(anon):
    g, sc = _attack_window()
    del g.ip_list
    sub = _view(anon, g, sc, cls="DoS", local=False)
    assert "internal_" not in sub.model_dump_json()
    assert count_raw_ip_leaks(sub.model_dump_json()) == []


def test_real_model_hybrid_rollout_points_at_kali(tmp_path):
    """Real BotnetGAT: Hybrid_Rollout on a live-like Kali recon window explains the Kali link."""
    from data_pipeline.csv_to_graphs import load_dataset_manifest
    from shared.config import BASE_MODEL_PATH, STAGED_GRAPHS_DIR, STATE_NORMAL_CON, STATE_RECON_SCAN
    from shared.flow_extractor import FlowRecord, LiveFlowGraphExtractor
    from shared.gat_model import load_model_checkpoint
    from shared.xai_engine import compute_hybrid_rollout, eval_subgraph_metrics

    manifest = load_dataset_manifest(STAGED_GRAPHS_DIR)
    if manifest is None or not BASE_MODEL_PATH.exists():
        pytest.skip("staged graphs / base model not prepared (run socctl prepare-data)")
    model, _ = load_model_checkpoint(BASE_MODEL_PATH, device="cpu")
    c1 = manifest["clients"]["client1"]
    ext = LiveFlowGraphExtractor(
        scaler_mean=c1["scaler_mean"], scaler_scale=c1["scaler_scale"], proto_map=manifest["proto_mapping"]
    )
    common = dict(daddr="10.0.1.1", stddev=0.02, min_dur=0.05, mean_dur=0.15, max_dur=0.25)
    flows = [
        FlowRecord(saddr=f"10.0.1.{10 + i % 6}", proto="tcp" if i % 2 == 0 else "udp", n_in_conn_src=14.0,
                   state_number=STATE_NORMAL_CON, n_in_conn_dst=8.0, drate=4.0, srate=5.0,
                   is_anomalous_hint=False, **common)
        for i in range(24)
    ] + [
        FlowRecord(saddr="172.16.40.13", daddr="10.0.1.1", proto="tcp", stddev=0.002, n_in_conn_src=76.0,
                   min_dur=0.005, state_number=STATE_RECON_SCAN, mean_dur=0.012, n_in_conn_dst=86.0,
                   drate=12.0, srate=82.0, max_dur=0.02, is_anomalous_hint=True)
        for _ in range(14)
    ]
    g = ext.build_graph(flows)
    with torch.no_grad():
        out = model(g.x, g.edge_index, edge_attr=g.edge_attr, batch=torch.zeros(g.num_nodes, dtype=torch.long))
    probs = torch.softmax(out, dim=-1)[0]
    cls = int(probs.argmax())
    assert cls != 0, "BotnetGAT should not call the Kali recon window Normal"

    scores, lat_ms = compute_hybrid_rollout(model, g)
    metrics = eval_subgraph_metrics(model, g, scores, target_cls=cls)
    assert metrics["fidelity_plus"] >= 0.7 and metrics["fidelity_minus"] <= 0.25, metrics

    anon = SubgraphAnonymizer("client1", storage_root=tmp_path / "salt")
    sub = anon.anonymize_subgraph_view(
        g, scores, metrics, method="Hybrid_Rollout", latency_ms=lat_ms,
        predicted_class="Reconnaissance", confidence=float(probs[cls]), domain="smart_home",
        include_local_masked_ip=True, scaler_mean=ext.scaler_mean, scaler_scale=ext.scaler_scale,
    )
    suspects = [n for n in sub.nodes if n.role == "suspect_src"]
    assert [n.display_label for n in suspects] == ["172.16.***.13"]
    assert "nút 172.16.***.13" in sub.explanation_vi and "14 luồng" in sub.explanation_vi
