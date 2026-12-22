"""FCIL load guard: an Edge Client does not train while its gateway is still under attack load.

The victim trains the new class from OOD subgraphs it saved at incident time, so training does not
need the attack to continue, but it does need CPU that live defense may still be using. The Edge
refuses each FCIL round while a gateway-impact condition is still active (same thresholds as the
Dual-Condition Trigger, without the sticky account flags). The Cloud checks the victims before
starting, leaves refused results out of the Class-Aware aggregate, and stops the run if a victim
refuses mid-run.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from torch_geometric.data import Data

import edge_client.fl_worker as fl_worker
import server.fl_strategy as fl_strategy
from edge_client.health_monitor import EdgeHealthMonitor
from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import LocalGraphStore
from shared.anonymizer import SubgraphAnonymizer, deserialize_graph
from shared.config import BASE_CLASS_NAMES, EDGE_DIM, NODE_DIM
from shared.gat_model import BotnetGAT
from shared.schemas import ClientStatus, GatewayTelemetry, TriggerType

# Slowloris still holding the connection pool (same values the incident tests report as impact)
LOADED = GatewayTelemetry(
    conn_pool_active=24,
    conn_pool_max=24,
    conn_pool_pct=100.0,
    conn_pool_high_secs=4.2,
    http_503_count=5,
    http_503_rate=80.0,
)
CALM = GatewayTelemetry()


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


def _serialized_incident(tmp_path: Path, n: int = 6):
    anon = SubgraphAnonymizer("client1", storage_root=tmp_path / "salt")
    return [
        anon.serialize_pruned_graph(_rand_graph(i), original_edge_count=40, add_dp_noise=True)
        for i in range(n)
    ]


def _fcil_config() -> dict:
    return {
        "mode": "fcil_retrain",
        "version": 2,
        "target_cls_id": len(BASE_CLASS_NAMES),
        "old_num_classes": len(BASE_CLASS_NAMES),
        "class_names_json": json.dumps(list(BASE_CLASS_NAMES) + ["Slowloris"]),
        "victim_client_ids_json": json.dumps(["client1"]),
        "holdout_graph_fps_json": "[]",
        "local_epochs": 1,
        "total_rounds": 1,
        "server_round": 1,
    }


def _fit_res(params, client_id: str, refused: bool = False, n_examples: int = 10) -> FitRes:
    metrics = {"client_id": client_id}
    if refused:
        metrics.update({"refused": True, "refuse_reason": TriggerType.SERVICE_EXHAUSTION.value})
    return FitRes(
        status=Status(code=Code.OK, message=""),
        parameters=params,
        num_examples=0 if refused else n_examples,
        metrics=metrics,
    )


class _Proxy:
    """Stand-in for a Flower ClientProxy answering get_properties()."""

    def __init__(self, client_id: str, pressure: str = "") -> None:
        self.cid = client_id
        self.client_id = client_id
        self.pressure = pressure

    def get_properties(self, ins, timeout=None, group_id=None):
        return SimpleNamespace(
            properties={"client_id": self.client_id, "gateway_pressure": self.pressure}
        )


def test_training_pressure_ignores_sticky_account_flags():
    hm = EdgeHealthMonitor("client1")

    # Locked / compromised flags stay set until `socctl recover`: not a reason to refuse training
    sticky = GatewayTelemetry(account_locked=True, account_compromised=True)
    assert hm.detect_gateway_impact(sticky) == TriggerType.AUTH_COMPROMISED
    assert hm.detect_training_pressure(sticky) is None

    # Brute force still running (5 s window) and pool exhaustion are live load: refuse
    assert hm.detect_training_pressure(GatewayTelemetry(auth_401_5s=999)) == TriggerType.AUTH_LOCKOUT
    assert hm.detect_training_pressure(LOADED) == TriggerType.SERVICE_EXHAUSTION
    assert hm.detect_training_pressure(CALM) is None


def test_victim_refuses_fcil_round_while_gateway_under_load(tmp_path: Path, monkeypatch):
    store = LocalGraphStore("client1", storage_root=tmp_path / "edge")
    base = [_rand_graph(100 + i, label=i % 4) for i in range(12)]
    store.graphs = list(base)
    store.train_graphs = list(base)
    serialized = _serialized_incident(tmp_path)
    store.save_pending_ood_graphs([deserialize_graph(sg) for sg in serialized], trigger_type="OUTAGE")

    built = []
    real_build = fl_worker.build_stitched_class_graphs
    monkeypatch.setattr(
        fl_worker,
        "build_stitched_class_graphs",
        lambda **kw: built.append(1) or real_build(**kw),
    )

    telemetry = {"now": LOADED}
    hm = EdgeHealthMonitor("client1")
    hm.set_status(ClientStatus.AFFECTED_ISOLATED)  # the victim is isolated from FedAvg
    client = fl_worker.EdgeFlowerClient(
        client_id="client1",
        domain="smart_home",
        model_store=ThreadSafeModelStore(device="cpu"),
        graph_store=store,
        health_monitor=hm,
        telemetry_getter=lambda: telemetry["now"],
    )
    model = BotnetGAT(num_classes=len(BASE_CLASS_NAMES))
    model.expand_classes(len(BASE_CLASS_NAMES) + 1)
    weights = model.get_numpy_weights()

    # Under load: the Cloud sees it in get_properties, and fit() hands back untrained weights
    assert client.get_properties({})["gateway_pressure"] == TriggerType.SERVICE_EXHAUSTION.value
    out_w, n_examples, metrics = client.fit(weights, _fcil_config())
    assert metrics["refused"] is True
    assert metrics["refuse_reason"] == TriggerType.SERVICE_EXHAUSTION.value
    assert n_examples == 0
    assert all(np.array_equal(a, b) for a, b in zip(out_w, weights))
    assert built == [] and store.load_fcil_replay_graphs() == []

    # Load gone (attack mitigated or over): the same isolated victim trains the new class
    telemetry["now"] = CALM
    assert client.get_properties({})["gateway_pressure"] == ""
    torch.manual_seed(0)
    _, n_examples, metrics = client.fit(weights, _fcil_config())
    assert not metrics.get("refused")
    assert metrics["has_new_class"] is True and n_examples > 0 and built == [1]


def test_class_aware_aggregate_leaves_refused_results_out():
    model = BotnetGAT(num_classes=len(BASE_CLASS_NAMES) + 1)
    w0 = model.get_numpy_weights()
    strategy = fl_strategy.ClassAwareFCILStrategy(
        criterion=fl_strategy.TargetClientCriterion({"client1", "client2"}, lambda p: p.client_id),
        initial_parameters=ndarrays_to_parameters(w0),
        param_keys=list(model.state_dict().keys()),
        num_classes=len(BASE_CLASS_NAMES) + 1,
        old_num_classes=len(BASE_CLASS_NAMES),
    )
    trained = [w + 1.0 for w in w0]
    refused_junk = [w + 100.0 for w in w0]
    results = [
        (_Proxy("client1"), _fit_res(ndarrays_to_parameters(trained), "client1")),
        (_Proxy("client2"), _fit_res(ndarrays_to_parameters(refused_junk), "client2", refused=True)),
    ]
    agg, _ = strategy.aggregate_fit(1, results, [])
    agg_w = parameters_to_ndarrays(agg)
    # Backbone tensor 0 is the plain average of the clients that trained: client1 alone
    assert np.allclose(agg_w[0], trained[0])

    assert strategy.aggregate_fit(2, results[1:], []) == (None, {})


def _coordinator(tmp_path: Path, monkeypatch, proxies: dict):
    (tmp_path / "models").mkdir(exist_ok=True)
    coord = fl_strategy.PersistentFlowerCoordinator(registry=None, models_dir=tmp_path / "models")
    monkeypatch.setattr(coord, "get_connected_flower_clients", lambda: dict(proxies))
    monkeypatch.setattr(coord, "_resolve_logical_id", lambda proxy: proxy.client_id)
    return coord


def _run_fcil(coord, tmp_path: Path):
    base = [_rand_graph(200 + i, label=i % 4) for i in range(16)]
    return coord.run_fcil_retrain_rounds(
        incident_id="INC-001",
        run_id=1,
        current_checkpoint_path=tmp_path / "unused.pth",
        current_class_names=list(BASE_CLASS_NAMES),
        current_mitigation_families={},
        target_version=2,
        assigned_label="Slowloris",
        label_mode="NEW_CLASS",
        mitigation_family="slowloris",
        victim_client_ids=["client1"],
        anonymized_graphs=_serialized_incident(tmp_path),
        base_train=base,
        base_val=base,
        prior_store={},
        fl_rounds=2,
        epochs=2,
    )


def test_cloud_does_not_start_fcil_while_victim_under_load(tmp_path: Path, monkeypatch):
    coord = _coordinator(
        tmp_path,
        monkeypatch,
        {
            "client1": _Proxy("client1", pressure=TriggerType.SERVICE_EXHAUSTION.value),
            "client2": _Proxy("client2"),
        },
    )
    with pytest.raises(RuntimeError, match=r"client1 \(SERVICE_EXHAUSTION\).*chịu tải"):
        _run_fcil(coord, tmp_path)


class _FakeFlowerServer:
    """Replays one scripted FitRes per client each round through the real strategy aggregate."""

    refusing: set = set()

    def __init__(self, client_manager, strategy) -> None:
        self.strategy = strategy
        self.parameters = None

    def fit_round(self, server_round, timeout):
        results = [
            (_Proxy(cid), _fit_res(self.parameters, cid, refused=cid in self.refusing))
            for cid in ("client1", "client2")
        ]
        agg, metrics = self.strategy.aggregate_fit(server_round, results, [])
        return agg, metrics, (results, [])


def _patch_flower_server(monkeypatch, refusing: set) -> None:
    monkeypatch.setattr(_FakeFlowerServer, "refusing", set(refusing))
    monkeypatch.setattr(fl_strategy, "Server", _FakeFlowerServer)
    monkeypatch.setattr(
        fl_strategy,
        "load_model_checkpoint",
        lambda path, device="cpu": (BotnetGAT(num_classes=len(BASE_CLASS_NAMES)), {}),
    )


def test_cloud_stops_fcil_when_victim_refuses_mid_run(tmp_path: Path, monkeypatch):
    # Calm when the run starts, but the load comes back before the victim trains round 1
    coord = _coordinator(
        tmp_path, monkeypatch, {"client1": _Proxy("client1"), "client2": _Proxy("client2")}
    )
    _patch_flower_server(monkeypatch, refusing={"client1"})
    with pytest.raises(RuntimeError, match=r"Vòng FL 1: .*client1 \(SERVICE_EXHAUSTION\)"):
        _run_fcil(coord, tmp_path)


def test_cloud_aggregates_without_peer_that_refused(tmp_path: Path, monkeypatch):
    coord = _coordinator(
        tmp_path, monkeypatch, {"client1": _Proxy("client1"), "client2": _Proxy("client2")}
    )
    _patch_flower_server(monkeypatch, refusing={"client2"})
    result, _, fl_records, _ = _run_fcil(coord, tmp_path)

    assert len(fl_records) == 2
    for rec in fl_records:
        assert rec.participating_clients == ["client1"]
        assert rec.skipped_clients == ["client2"]
    assert result.participating_clients == ["client1"]
