"""Validation Gate independence for Federated FCIL.

The Edge waits (bounded) for several distinct OOD windows before reporting an incident; each
subgraph carries its window id. The Cloud holds out whole windows (~1/3) to build the new-class
Validation Gate set. The victim Edge Client keeps the very same subgraphs locally in
`pending_ood_graphs.pt`, so it must drop the held-out ones (matched by content fingerprint
sent in `fit_config`) before stitching its new-class training graphs.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

import edge_client.fl_worker as fl_worker
from edge_client.health_monitor import EdgeHealthMonitor
from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import LocalGraphStore
from shared.anonymizer import SubgraphAnonymizer, deserialize_graph
from shared.config import BASE_CLASS_NAMES, EDGE_DIM, NODE_DIM
from shared.fcil_utils import exclude_holdout_graphs, graph_fingerprint, select_holdout_indices
from shared.gat_model import BotnetGAT
from shared.schemas import OODContext, SerializedGraph, TriggerType


def _rand_graph(seed: int, n_nodes: int = 6, n_edges: int = 9, label: int | None = None) -> Data:
    gen = torch.Generator().manual_seed(seed)
    g = Data(
        x=torch.randn(n_nodes, NODE_DIM, generator=gen),
        edge_index=torch.randint(0, n_nodes, (2, n_edges), generator=gen),
        edge_attr=torch.randn(n_edges, EDGE_DIM, generator=gen),
    )
    if label is not None:
        g.y = torch.tensor([label], dtype=torch.long)
    return g


def _serialized_incident(tmp_path: Path, n: int = 8) -> list[SerializedGraph]:
    anon = SubgraphAnonymizer("client1", storage_root=tmp_path / "salt")
    return [
        anon.serialize_pruned_graph(_rand_graph(i), original_edge_count=40, add_dp_noise=True)
        for i in range(n)
    ]


def test_fingerprint_matches_between_edge_pending_store_and_cloud_incident(tmp_path: Path):
    serialized = _serialized_incident(tmp_path)

    # Edge path: deserialize -> strip_to_core_data(label=-1) -> torch.save/load (pending_ood_graphs.pt)
    store = LocalGraphStore("client1", storage_root=tmp_path / "edge")
    store.save_pending_ood_graphs([deserialize_graph(sg) for sg in serialized], trigger_type="OUTAGE")
    edge_graphs = store.load_pending_ood_graphs()

    # Cloud path: HTTP JSON + DB JSON column -> SerializedGraph -> deserialize with the new class id
    cloud_graphs = [
        deserialize_graph(
            SerializedGraph.model_validate(json.loads(json.dumps(sg.model_dump()))), label_id=4
        )
        for sg in serialized
    ]

    edge_fps = [graph_fingerprint(g) for g in edge_graphs]
    cloud_fps = [graph_fingerprint(g) for g in cloud_graphs]
    assert edge_fps == cloud_fps
    assert len(set(cloud_fps)) == len(serialized)


def test_exclude_holdout_graphs_keeps_everything_else():
    graphs = [_rand_graph(i) for i in range(8)]
    holdout = [graph_fingerprint(g) for g in graphs[:2]]

    kept, n_excluded = exclude_holdout_graphs(graphs, holdout)
    assert n_excluded == 2
    assert [id(g) for g in kept] == [id(g) for g in graphs[2:]]

    kept_all, n_none = exclude_holdout_graphs(graphs, [])
    assert n_none == 0 and len(kept_all) == len(graphs)


def test_select_holdout_keeps_whole_ood_windows_out_of_training():
    # 3 OOD windows, each re-sampled twice: hold out 1 whole window (both of its copies)
    held, independent = select_holdout_indices(["0:0", "0:1", "0:2", "0:0", "0:1", "0:2"])
    assert held == [0, 3] and independent is True

    # Merged incidents: incident 0 spans 2 windows, incident 1 has a single window it must keep
    held, independent = select_holdout_indices(["0:0", "1:0", "0:1", "1:0", "0:1", "1:0"])
    assert held == [0] and independent is True


def test_select_holdout_single_window_is_flagged_not_independent():
    held, independent = select_holdout_indices(["0:0"] * 6)
    assert held == [0, 1] and independent is False

    held, independent = select_holdout_indices(["0:0"])
    assert held == [] and independent is False


def test_incident_report_waits_for_several_ood_windows(monkeypatch):
    import edge_client.defense_worker as dw

    worker = dw.DefenseWorker.__new__(dw.DefenseWorker)  # no gateway / threads needed
    worker._ood_graph_buffer = deque(maxlen=10)
    sent = []
    worker._dispatch_incident_report = lambda trig, tel, ctx: sent.append(trig)

    now = [1000.0]
    monkeypatch.setattr(dw.time, "time", lambda: now[0])
    worker._pending_incident = (TriggerType.SERVICE_EXHAUSTION, None, OODContext(), now[0])
    worker._ood_graph_buffer.append(object())

    # Isolation already happened at trigger time; the report keeps collecting OOD windows
    assert worker._maybe_dispatch_pending_incident() is False and sent == []
    for _ in range(dw.INCIDENT_MIN_OOD_WINDOWS - 1):
        worker._ood_graph_buffer.append(object())
    assert worker._maybe_dispatch_pending_incident() is True
    assert sent == [TriggerType.SERVICE_EXHAUSTION] and worker._pending_incident is None

    # A short attack never yields more windows: the report still leaves after the bounded wait
    worker._ood_graph_buffer.clear()
    worker._ood_graph_buffer.append(object())
    worker._pending_incident = (TriggerType.AUTH_LOCKOUT, None, OODContext(), now[0])
    now[0] += dw.INCIDENT_MAX_COLLECT_SECS - 0.5
    assert worker._maybe_dispatch_pending_incident() is False
    now[0] += 1.0
    assert worker._maybe_dispatch_pending_incident() is True
    assert sent[-1] == TriggerType.AUTH_LOCKOUT


def test_victim_fcil_retrain_never_trains_on_cloud_holdout(tmp_path: Path, monkeypatch):
    serialized = _serialized_incident(tmp_path)

    store = LocalGraphStore("client1", storage_root=tmp_path / "edge")
    base = [_rand_graph(100 + i, label=i % 4) for i in range(12)]
    store.graphs = list(base)
    store.train_graphs = list(base)
    store.save_pending_ood_graphs([deserialize_graph(sg) for sg in serialized], trigger_type="OUTAGE")

    # The Cloud holds out the first n // 4 subgraphs (same rule as run_fcil_retrain_rounds)
    cloud_graphs = [deserialize_graph(sg, label_id=4) for sg in serialized]
    holdout_fps = sorted({graph_fingerprint(g) for g in cloud_graphs[: len(cloud_graphs) // 4]})
    assert len(holdout_fps) == 2

    captured: dict = {}
    real_build = fl_worker.build_stitched_class_graphs

    def _spy_build(**kwargs):
        captured["fps"] = [graph_fingerprint(g) for g in kwargs["raw_subgraphs"]]
        return real_build(**kwargs)

    monkeypatch.setattr(fl_worker, "build_stitched_class_graphs", _spy_build)

    client = fl_worker.EdgeFlowerClient(
        client_id="client1",
        domain="smart_home",
        model_store=ThreadSafeModelStore(device="cpu"),
        graph_store=store,
        health_monitor=EdgeHealthMonitor("client1"),
    )
    model = BotnetGAT(num_classes=len(BASE_CLASS_NAMES))
    model.expand_classes(len(BASE_CLASS_NAMES) + 1)
    class_names = list(BASE_CLASS_NAMES) + ["Slowloris"]

    torch.manual_seed(0)
    np.random.seed(0)
    _, _, metrics = client.fit(
        model.get_numpy_weights(),
        {
            "mode": "fcil_retrain",
            "version": 2,
            "target_cls_id": 4,
            "old_num_classes": len(BASE_CLASS_NAMES),
            "class_names_json": json.dumps(class_names),
            "victim_client_ids_json": json.dumps(["client1"]),
            "holdout_graph_fps_json": json.dumps(holdout_fps),
            "local_epochs": 1,
            "total_rounds": 1,
            "server_round": 1,
        },
    )

    assert len(captured["fps"]) == len(serialized) - len(holdout_fps)
    assert set(captured["fps"]).isdisjoint(holdout_fps)
    assert metrics["holdout_excluded"] == len(holdout_fps)
    assert metrics["has_new_class"] is True

    # The local FCIL replay saved for future K -> K+1 rounds is built from training subgraphs only
    replay = store.load_fcil_replay_graphs()
    assert replay and all(int(g.y.item()) == 4 for g in replay)
