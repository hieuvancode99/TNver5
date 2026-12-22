"""Phase 5 End-to-End 3-Client Integration Test:
Provisioning -> M10 XAI Benchmark -> client1 Unknown Attack Outage (503) & Isolation ->
Subgraph-Only Privacy (0 raw IPs) -> Server RCA/MITRE -> SOC labels on the Cloud ->
Edge Clients self-train (Federated FCIL 4->5 & 5->6, 0 training on the Cloud) + Validation Gate ->
Automatic Rollout (--only-healthy: SKIP client1, PUSH client2 & client3 + FedEval) ->
Active Surgical Mitigation on client2 & client3 (200 OK) -> Recover client1 ->
Mode 1 Flower FedAvg -> Export Report -> 7-Page Console Audit.
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path
from typing import List

import httpx
import pytest
import uvicorn

from data_pipeline.csv_to_graphs import load_dataset_manifest, prepare_data_pipeline
from edge_client.main import EdgeClientRuntime, create_edge_app
from server.app import create_server_app
from server.state import ServerState
from shared.anonymizer import count_raw_ip_leaks
from shared.config import BASE_MODEL_PATH, DEFAULT_CSV_PATH, STAGED_GRAPHS_DIR


def _free_port() -> int:
    for _ in range(50):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as su:
            su.bind(("127.0.0.1", 0))
            port = int(su.getsockname()[1])
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as st:
                st.bind(("127.0.0.1", port))
            return port
        except OSError:
            continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _ThreadedUvicorn:
    def __init__(self, app, host: str, port: int) -> None:
        self.config = uvicorn.Config(app, host=host, port=port, log_level="error")
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        deadline = time.time() + 15.0
        while not self.server.started and time.time() < deadline:
            time.sleep(0.1)
        assert self.server.started, "Uvicorn server failed to start in time"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=6.0)


def _open_slowloris_sockets(port: int, count: int) -> List[socket.socket]:
    socks: List[socket.socket] = []
    for _ in range(count):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(3.0)
        s.connect(("127.0.0.1", port))
        s.sendall(b"GET /iot/status HTTP/1.1\r\nHost: localhost\r\nX-Slow: 1\r\n")
        socks.append(s)
    return socks


def _close_sockets(socks: List[socket.socket]) -> None:
    for s in socks:
        try:
            s.close()
        except Exception:
            pass


def _wait_until_gateway_calm(runtime, timeout: float = 15.0) -> None:
    """The attack is over: wait until the victim's gateway no longer reports attack load."""
    deadline = time.time() + timeout
    while time.time() < deadline and runtime.flower_client.gateway_pressure() is not None:
        time.sleep(0.3)
    assert runtime.flower_client.gateway_pressure() is None, "gateway still under attack load"


def _label_and_wait(client: httpx.Client, base_url: str, incident_id: str, body: dict) -> List[dict]:
    """Call `socctl label`'s NDJSON stream and return every event until done/error."""
    events: List[dict] = []
    with client.stream(
        "POST", f"{base_url}/api/cli/incidents/{incident_id}/label-stream", json=body, timeout=900.0
    ) as resp:
        assert resp.status_code == 200, resp.read()
        for line in resp.iter_lines():
            if line.strip():
                events.append(json.loads(line))
    return events


def test_e2e_3clients_m10_and_unknown_attack_defense(tmp_path: Path):
    # Ensure real staged graphs exist (built from data/UNSW_2018_IoT_Botnet_Final_10_Best.csv)
    if load_dataset_manifest(STAGED_GRAPHS_DIR) is None:
        assert DEFAULT_CSV_PATH.exists()
        prepare_data_pipeline(csv_path=DEFAULT_CSV_PATH, num_clients=3)

    server_port = _free_port()
    flower_port = _free_port()
    db_url = f"sqlite:///{(tmp_path / 'e2e_soc.db').as_posix()}"

    srv_state = ServerState(
        database_url=db_url,
        models_dir=tmp_path / "models",
        staged_dir=STAGED_GRAPHS_DIR,
        base_model_path=BASE_MODEL_PATH,
        flower_host="127.0.0.1",
        flower_port=flower_port,
        enable_flower=True,
        allow_sqlite_fallback=False,
    )
    srv_app = create_server_app(srv_state)
    srv_runner = _ThreadedUvicorn(srv_app, "127.0.0.1", server_port)

    edge_runners: List[_ThreadedUvicorn] = []
    edge_runtimes = {}
    gw_ports = {}
    ui_ports = {}

    for cid in ("client1", "client2", "client3"):
        ui_p = _free_port()
        gw_p = _free_port()
        ui_ports[cid] = ui_p
        gw_ports[cid] = gw_p
        rt = EdgeClientRuntime(
            client_id=cid,
            server_host="127.0.0.1",
            server_port=server_port,
            flower_port=flower_port,
            ui_port=ui_p,
            gateway_port=gw_p,
            storage_root=tmp_path / "edge_storage",
            base_model_path=BASE_MODEL_PATH,
            mitigation_mode="surgical",
            enable_flower=True,
        )
        edge_runtimes[cid] = rt
        edge_runners.append(_ThreadedUvicorn(create_edge_app(rt), "127.0.0.1", ui_p))

    base_url = f"http://127.0.0.1:{server_port}"
    srv_runner.start()
    for er in edge_runners:
        er.start()

    slow_socks_c1: List[socket.socket] = []
    slow_socks_c2: List[socket.socket] = []
    slow_socks_c3: List[socket.socket] = []

    try:
        with httpx.Client(timeout=120.0, trust_env=False) as client:
            # Wait until all 3 Edge Clients connect WS + Flower gRPC
            deadline = time.time() + 20.0
            while time.time() < deadline:
                ov = client.get(f"{base_url}/api/dashboard/state").json()
                if len(ov["connected_ws_clients"]) == 3:
                    break
                time.sleep(0.3)
            assert len(client.get(f"{base_url}/api/dashboard/state").json()["connected_ws_clients"]) == 3

            # 1. Verify all 7 Cloud Console pages load cleanly & zero fake-attack buttons exist
            for route in ("/fleet", "/xai", "/privacy", "/incidents", "/retrain", "/fl", "/benchmark"):
                r_page = client.get(f"{base_url}{route}")
                assert r_page.status_code == 200
                html_low = r_page.text.lower()
                assert "simulate attack" not in html_low
                assert "dry-run" not in html_low
                if route == "/retrain":
                    # Cloud page = investigate + label only: no train / deploy buttons any more
                    assert "btn-label" in r_page.text
                    assert "btn-retrain" not in r_page.text and "btn-deploy" not in r_page.text

            # 2. Distribute CSV-built graphs to client1, client2, client3 & calibrate Base Prototypes
            dist = client.post(f"{base_url}/api/cli/distribute-data").json()
            for cid in ("client1", "client2", "client3"):
                assert dist["clients"][cid]["ok"] is True
                assert dist["clients"][cid]["total"] == 400
                assert (tmp_path / "edge_storage" / cid / "local_graphs.pt").exists()
            assert dist["global_prototypes_ready"] is True

            # 3. Run M10 XAI Benchmark (Fidelity/Sparsity/HitRate + Edge vs Cloud Latency)
            bench = client.post(
                f"{base_url}/api/cli/benchmark-xai",
                json={"samples": 6, "edge_threads": 1, "gnn_epochs": 15},
            ).json()
            assert len(bench["rows"]) == 9  # 3 clients x 3 methods (GNNExplainer + 2 Attention Rollout variants)
            assert {r["method"] for r in bench["rows"]} == {
                "GNNExplainer",
                "Pure_Attention_Rollout",
                "Hybrid_Rollout",
            }
            # Edge -> Cloud latency is measured over a real HTTP round trip, not a fixed WAN formula
            for r in bench["rows"]:
                assert r["cloud_compute_ms"] > 0.0
                assert r["network_overhead_ms"] > 0.0
                assert r["cloud_e2e_ms"] >= r["cloud_compute_ms"]
                assert abs(r["cloud_e2e_ms"] - (r["cloud_compute_ms"] + r["network_overhead_ms"])) < 0.05
            xai_state = client.get(f"{base_url}/api/xai/subgraphs").json()
            assert set(xai_state["latest_by_client"].keys()) == {"client1", "client2", "client3"}

            # 4. Baseline healthy check: all 3 IoT Gateways return HTTP 200 OK
            for cid in ("client1", "client2", "client3"):
                assert client.get(f"http://127.0.0.1:{gw_ports[cid]}/iot/status").status_code == 200

            # 5. Unknown Attack #1 (Slowloris) against client1 -> Real 503 + Dual-Condition Trigger!
            slow_socks_c1 = _open_slowloris_sockets(gw_ports["client1"], 26)
            time.sleep(0.5)
            # Confirm real HTTP 503 Service Unavailable on client1 Gateway
            assert client.get(f"http://127.0.0.1:{gw_ports['client1']}/iot/status").status_code == 503
            assert client.get(f"http://127.0.0.1:{gw_ports['client1']}/iot/status").status_code == 503

            # Wait for DefenseWorker OOD + Dual-Condition Trigger -> INC-001 on Server
            inc_list = []
            deadline = time.time() + 25.0
            while time.time() < deadline:
                inc_list = client.get(f"{base_url}/api/incidents").json()["incidents"]
                if inc_list:
                    break
                time.sleep(0.5)
            assert len(inc_list) >= 1, "client1 did not dispatch INC-001 under Slowloris attack"
            inc1 = inc_list[0]
            assert inc1["incident_id"] == "INC-001"
            assert inc1["client_id"] == "client1"

            # Verify client1 is AFFECTED_ISOLATED and strictly REFUSES Flower local FL training!
            assert edge_runtimes["client1"].health_monitor.is_isolated() is True
            with pytest.raises(RuntimeError, match="strictly forbidden"):
                edge_runtimes["client1"].flower_client.fit(
                    edge_runtimes["client1"].model_store.get_snapshot().model.get_numpy_weights(),
                    {"local_epochs": 1},
                )

            # Verify Subgraph-Only Privacy: 0 raw IPv4 leaks & benign edges pruned!
            inc1_full = srv_state.get_incident("INC-001", include_graphs=True)
            assert count_raw_ip_leaks(json.dumps(inc1_full)) == []
            assert inc1_full["privacy_audit"]["raw_ips_leaked"] == 0
            assert inc1_full["privacy_audit"]["edges_pruned_pct"] > 0.0

            # Verify Server RCA + MITRE ATT&CK top match is SlowHTTP_Slowloris [T1499.001]
            top_mitre = inc1["mitre_matches"][0]
            assert top_mitre["mitre_id"] == "T1499.001"

            # 6a. Slowloris still holds client1's connection pool: the victim refuses to train, so the
            #     Cloud stops before any FL round and asks to wait for the attack to subside.
            events = _label_and_wait(
                client, base_url, "INC-001", {"class_name": "Slowloris", "mitigation_family": "slowloris"}
            )
            kinds = [e["event"] for e in events]
            assert kinds[-1] == "error" and "chịu tải" in events[-1]["detail"], events[-1]
            assert "round" not in kinds
            aborted_run = srv_state.list_retrain_runs()[0]
            assert aborted_run["status"] == "ABORTED"

            # The attack ends: client1's gateway frees its pool and the 5 s windows drain
            _close_sockets(slow_socks_c1)
            _wait_until_gateway_calm(edge_runtimes["client1"])

            # 6b. SOC labels again on the Cloud (`socctl label`); the Edge Clients then train by
            #     themselves (client1 from the OOD subgraphs it saved) and the newest version is
            #     rolled out automatically.
            events = _label_and_wait(
                client, base_url, "INC-001", {"class_name": "Slowloris", "mitigation_family": "slowloris"}
            )
            kinds = [e["event"] for e in events]
            assert kinds[0] == "labeled" and events[0]["data"]["assigned_label"] == "Slowloris"
            assert "client_training" in kinds and "round" in kinds and "rollout" in kinds
            assert kinds[-1] == "done", f"Auto-train failed: {events[-1]}"
            done = events[-1]["data"]
            assert done["status"] == "DONE"
            retrain_res = done["train"]
            assert retrain_res["gate_passed"] is True, f"Validation Gate failed: {retrain_res}"
            assert retrain_res["base_4cls_acc"] >= 95.0
            assert retrain_res["new_cls_acc"] >= 90.0
            assert retrain_res["target_version"] == 2
            assert "Slowloris" in retrain_res["class_names"]
            assert Path(retrain_res["checkpoint_path"]).exists()

            assert retrain_res["retrain_mode"] == "federated"

            # 7. Automatic targeted rollout (--only-healthy): MUST SKIP client1 and PUSH ONLY client2 & client3!
            dep = done["deploy"]
            by_cid = {o["client_id"]: o for o in dep["outcomes"]}
            assert by_cid["client1"]["action"] == "SKIP"
            assert by_cid["client2"]["action"] == "PUSH" and by_cid["client2"]["model_version"] == 2
            assert by_cid["client3"]["action"] == "PUSH" and by_cid["client3"]["model_version"] == 2
            assert by_cid["client2"]["fedeval_accuracy"] >= 85.0
            assert by_cid["client3"]["fedeval_accuracy"] >= 85.0

            # 7b. Edge convergence table: the healthy clients logged their own local training rounds
            for cid in ("client2", "client3"):
                lt = edge_runtimes[cid].get_local_training_snapshot()
                assert lt["sessions"], f"{cid} shows no local training session"
                sess = lt["sessions"][0]
                assert sess["rows"], f"{cid} convergence table is empty"
                assert all(r["loss"] is not None for r in sess["rows"])
                assert sess["status"] == "UPDATED"
                assert any(u["version"] == 2 for u in lt["model_updates"])

            # 8. Fire EXACT SAME Slowloris attack at vaccinated client2 & client3!
            slow_socks_c2 = _open_slowloris_sockets(gw_ports["client2"], 26)
            slow_socks_c3 = _open_slowloris_sockets(gw_ports["client3"], 26)

            # Wait up to 8s for DefenseWorker on client2 & client3 to classify Slowloris (In-Distribution)
            # and activate Surgical Mitigation (reaping slow sockets so /iot/status stays 200 OK!)
            deadline = time.time() + 10.0
            while time.time() < deadline:
                t2 = edge_runtimes["client2"].gateway.get_telemetry()
                t3 = edge_runtimes["client3"].gateway.get_telemetry()
                if t2.mitigated_total > 0 and t3.mitigated_total > 0:
                    break
                time.sleep(0.35)

            assert edge_runtimes["client2"].gateway.get_telemetry().mitigated_total > 0
            assert edge_runtimes["client3"].gateway.get_telemetry().mitigated_total > 0
            assert edge_runtimes["client2"].health_monitor.is_healthy() is True
            assert edge_runtimes["client3"].health_monitor.is_healthy() is True
            assert client.get(f"http://127.0.0.1:{gw_ports['client2']}/iot/status").status_code == 200
            assert client.get(f"http://127.0.0.1:{gw_ports['client3']}/iot/status").status_code == 200

            _close_sockets(slow_socks_c1)
            _close_sockets(slow_socks_c2)
            _close_sockets(slow_socks_c3)

            # 9. Recover client1 -> HEALTHY & synced to Model v2
            rec = client.post(f"{base_url}/api/retrain/recover/client1").json()
            assert rec["status"] == "HEALTHY"
            assert rec["model_version"] == 2
            assert client.get(f"http://127.0.0.1:{gw_ports['client1']}/iot/status").status_code == 200

            # 10. Verify sequential 5 -> 6 expansion (Unknown Attack #2: Credential Brute Force on client1)
            for i in range(18):
                client.post(
                    f"http://127.0.0.1:{gw_ports['client1']}/iot/login",
                    json={"username": "admin", "password": f"bad_{i}"},
                )
            deadline = time.time() + 18.0
            inc2 = None
            while time.time() < deadline:
                incs = client.get(f"{base_url}/api/incidents").json()["incidents"]
                if len(incs) >= 2:
                    inc2 = incs[0]
                    break
                time.sleep(0.5)
            assert inc2 is not None and inc2["incident_id"] == "INC-002"
            assert inc2["mitre_matches"][0]["mitre_id"] == "T1110"

            # The brute force is over once its 5 s 401 window drains (the account lock stays set
            # until recover, but it does not count as attack load)
            _wait_until_gateway_calm(edge_runtimes["client1"])
            events3 = _label_and_wait(
                client, base_url, "INC-002", {"class_name": "BruteForce", "mitigation_family": "bruteforce"}
            )
            assert events3[-1]["event"] == "done", f"Auto-train v3 failed: {events3[-1]}"
            retrain_v3 = events3[-1]["data"]["train"]
            assert retrain_v3["gate_passed"] is True, f"Validation Gate v3 failed: {retrain_v3}"
            assert retrain_v3["target_version"] == 3
            assert len(retrain_v3["class_names"]) == 6
            assert set(retrain_v3["class_names"]) >= {"Normal", "DDoS", "DoS", "Reconnaissance", "Slowloris", "BruteForce"}

            # Recover client1 so all 3 clients are HEALTHY before Mode 1 Flower FedAvg
            client.post(f"{base_url}/api/retrain/recover/client1")

            # 11. Mode 1 Flower FedAvg across healthy clients (wait briefly for Flower gRPC registration)
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if len(srv_state.flower.get_connected_flower_clients()) >= 2:
                    break
                time.sleep(0.3)
            fl_res = client.post(
                f"{base_url}/api/cli/fl-round",
                json={"rounds": 1, "local_epochs": 1},
            ).json()
            assert len(fl_res["rounds"]) == 1
            assert fl_res["rounds"][0]["global_acc"] >= 80.0

            # 12. Export thesis report tables (CSV & JSON from relational DB)
            exp = client.post(
                f"{base_url}/api/cli/export-report",
                json={"output_dir": str(tmp_path / "reports")},
            ).json()
            for fpath in exp["files"].values():
                assert Path(fpath).exists()

    finally:
        _close_sockets(slow_socks_c1)
        _close_sockets(slow_socks_c2)
        _close_sockets(slow_socks_c3)
        # Signal edge Flower workers not to reconnect, then stop Flower gRPC Server so streams unwind immediately
        for rt in edge_runtimes.values():
            rt.flower_worker.stop()
        srv_state.flower.stop()
        for er in edge_runners:
            er.stop()
        srv_runner.stop()
