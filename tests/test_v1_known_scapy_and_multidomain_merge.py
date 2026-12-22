"""Verification suite for the 3 agreed Kali-to-Server enhancements:
1. Known Attack (`Reconnaissance` via rapid TCP connect / non-HTTP probes) detected In-Distribution at Model v1 + Surgical Mitigation.
2. Optional Scapy L3/L4 SYN Sniffer (`nmap -sS` -> Reconnaissance, `hping3 -S` -> DoS, multi-src SYN -> DDoS) + graceful fallback.
3. Cross-Domain Multi-Incident Aggregation & Batch Close (`INC-001` + `INC-002` same MITRE family merged for the
   Edge Clients' Federated FCIL & closed on Deploy; the Cloud itself never trains).
"""
from __future__ import annotations

import asyncio
import random
from pathlib import Path
from typing import List

import httpx
import pytest
import torch

from data_pipeline.csv_to_graphs import load_dataset_manifest, prepare_data_pipeline
from edge_client.iot_gateway import IoTGateway
from edge_client.scapy_sniffer import OptionalScapySniffer, TCP_ACK, TCP_RST, TCP_SYN
from server.state import ServerState
from shared.anonymizer import SubgraphAnonymizer
from shared.config import (
    BASE_CLASS_NAMES,
    BASE_MODEL_PATH,
    DEFAULT_CSV_PATH,
    STAGED_GRAPHS_DIR,
    STATE_NORMAL_CON,
    STATE_SLOWLORIS_HALFOPEN,
)
from shared.flow_extractor import FlowRecord, LiveFlowGraphExtractor
from shared.gat_model import load_model_checkpoint
from shared.ood_engine import DualSpaceOODEngine
from shared.schemas import (
    ClientRegistrationPayload,
    ClientStatus,
    GatewayTelemetry,
    IncidentReportPayload,
    LabelIncidentRequest,
    OODContext,
    RetrainRequest,
    RetrainResult,
    TriggerType,
)
from shared.xai_engine import compute_attention_rollout, eval_subgraph_metrics, extract_important_subgraph


def _ensure_staged_and_merged_ood():
    manifest = load_dataset_manifest(STAGED_GRAPHS_DIR)
    if manifest is None:
        assert DEFAULT_CSV_PATH.exists()
        manifest = prepare_data_pipeline(csv_path=DEFAULT_CSV_PATH, num_clients=3)
    model, _ = load_model_checkpoint(BASE_MODEL_PATH, device="cpu")
    payloads = []
    for i in (1, 2, 3):
        gs = torch.load(STAGED_GRAPHS_DIR / f"client_{i}_graphs.pt", map_location="cpu", weights_only=False)
        train_gs = [g for g in gs if getattr(g, "split", "train") == "train"]
        payloads.append(DualSpaceOODEngine().fit_from_graphs(model, train_gs, BASE_CLASS_NAMES))
    merged_ood = DualSpaceOODEngine.merge_payloads(payloads)
    return manifest, model, merged_ood


def _benign_bg_flows(subnet: str = "10.0.1", count: int = 24) -> List[FlowRecord]:
    rng = random.Random(42)
    return [
        FlowRecord(
            saddr=f"{subnet}.{rng.randint(10, 16)}",
            daddr=f"{subnet}.1",
            proto="tcp" if i % 2 == 0 else "udp",
            stddev=0.02,
            n_in_conn_src=14.0,
            min_dur=0.05,
            state_number=STATE_NORMAL_CON,
            mean_dur=0.15,
            n_in_conn_dst=8.0,
            drate=4.0,
            srate=5.0,
            max_dur=0.25,
            is_anomalous_hint=False,
        )
        for i in range(count)
    ]


def test_v1_known_reconnaissance_tcp_scan_and_surgical_mitigation():
    manifest, model, merged_ood = _ensure_staged_and_merged_ood()
    c1 = manifest["clients"]["client1"]
    extractor = LiveFlowGraphExtractor(
        scaler_mean=c1["scaler_mean"],
        scaler_scale=c1["scaler_scale"],
        proto_map=manifest["proto_mapping"],
    )
    extractor.add_flows(_benign_bg_flows("10.0.1", count=26))

    async def _run():
        captured: List[FlowRecord] = []

        def _on_flow(rec: FlowRecord) -> None:
            captured.append(rec)
            extractor.add_flow(rec)

        gw = IoTGateway("client1", "smart_home", port=0, flow_callback=_on_flow)
        port = await gw.start()
        try:
            # 1. Rapid empty TCP connect-close probes (`nmap -sT` pattern) + non-HTTP banner probes (`nmap -sV`)
            for i in range(10):
                r, w = await asyncio.open_connection("127.0.0.1", port)
                if i % 3 == 0:
                    w.write(b"HELP\r\n")
                    await w.drain()
                w.close()
                try:
                    await w.wait_closed()
                except Exception:
                    pass
            await asyncio.sleep(0.25)

            recon_flows = [f for f in captured if f.is_anomalous_hint]
            assert len(recon_flows) >= 10, f"Expected >=10 recon flows, got {len(recon_flows)}"

            # 2. Verify BotnetGAT v1 classifies the mixed live window as In-Distribution `Reconnaissance`!
            g = extractor.build_graph(_benign_bg_flows("10.0.1", 24) + recon_flows[:14])
            pred_id, pred_name, conf, ood_ctx = merged_ood.score_graph(model, g)
            assert pred_name == "Reconnaissance", f"Expected Reconnaissance, got {pred_name} (conf={conf})"
            assert ood_ctx.is_ood is False, f"Reconnaissance should be In-Distribution at v1: {ood_ctx.ood_reason}"
            assert conf >= 0.90

            # 3. Activate Surgical `recon` mitigation -> drops repeated empty probes while valid HTTP /iot/status stays 200 OK!
            gw.add_mitigation("127.0.0.1", "Reconnaissance", confidence=conf)
            assert gw.mitigation_rules["127.0.0.1"].mitigation_family == "recon"
            prev_mit = gw.mitigated_total

            for _ in range(4):
                _, w = await asyncio.open_connection("127.0.0.1", port)
                w.close()
                try:
                    await w.wait_closed()
                except Exception:
                    pass
            await asyncio.sleep(0.15)
            assert gw.mitigated_total >= prev_mit + 3

            async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
                resp = await client.get(f"http://127.0.0.1:{port}/iot/status")
                assert resp.status_code == 200
        finally:
            await gw.stop()

    asyncio.run(_run())


def test_optional_scapy_sniffer_l3_l4_classification_and_fallback():
    manifest, model, merged_ood = _ensure_staged_and_merged_ood()
    c1 = manifest["clients"]["client1"]
    ext = LiveFlowGraphExtractor(
        scaler_mean=c1["scaler_mean"],
        scaler_scale=c1["scaler_scale"],
        proto_map=manifest["proto_mapping"],
    )

    # 1. Stealth SYN Scan (`nmap -sS`: SYN + RST burst) -> Base `Reconnaissance` In-Distribution at v1
    recon_flows: List[FlowRecord] = []
    sniffer_recon = OptionalScapySniffer(
        "client1", "10.0.1.1", 9001, flow_callback=recon_flows.append
    )
    t = 1000.0
    # Normal established HTTP client (SYN then ACK) must NOT trigger
    assert sniffer_recon.process_tcp_packet_meta("192.168.56.50", TCP_SYN, 9001, now=t) is None
    assert sniffer_recon.process_tcp_packet_meta("192.168.56.50", TCP_ACK, 9001, now=t + 0.01) is None
    assert len(recon_flows) == 0

    for i in range(18):
        t += 0.05
        sniffer_recon.process_tcp_packet_meta("192.168.56.101", TCP_SYN, 9001, now=t)
        if i % 2 == 0:
            sniffer_recon.process_tcp_packet_meta("192.168.56.101", TCP_RST, 9001, now=t + 0.005)
    assert len(recon_flows) >= 12
    g_recon = ext.build_graph(_benign_bg_flows("10.0.1", 24) + recon_flows[:14])
    _, pred_r, conf_r, ctx_r = merged_ood.score_graph(model, g_recon)
    assert pred_r == "Reconnaissance" and ctx_r.is_ood is False and conf_r >= 0.90

    # 2. Single-source TCP SYN Flood (`hping3 -S`) -> Base `DoS` In-Distribution at v1
    dos_flows: List[FlowRecord] = []
    sniffer_dos = OptionalScapySniffer("client1", "10.0.1.1", 9001, flow_callback=dos_flows.append)
    t = 2000.0
    for _ in range(36):
        t += 0.05
        sniffer_dos.process_tcp_packet_meta("192.168.56.102", TCP_SYN, 9001, now=t)
    dos_only = [f for f in dos_flows if f.state_number > 3.0]
    assert len(dos_only) >= 12
    g_dos = ext.build_graph(_benign_bg_flows("10.0.1", 24) + dos_only[:14])
    _, pred_d, conf_d, ctx_d = merged_ood.score_graph(model, g_dos)
    assert pred_d == "DoS" and ctx_d.is_ood is False and conf_d >= 0.90

    # 3. Multi-source TCP SYN Flood (`hping3 -S --rand-source`) -> Base `DDoS` In-Distribution at v1
    ddos_flows: List[FlowRecord] = []
    sniffer_ddos = OptionalScapySniffer("client1", "10.0.1.1", 9001, flow_callback=ddos_flows.append)
    t = 3000.0
    for i in range(42):
        t += 0.05
        sniffer_ddos.process_tcp_packet_meta(f"198.51.100.{10 + (i % 16)}", TCP_SYN, 9001, now=t)
    ddos_only = [f for f in ddos_flows if f.state_number > 3.0]
    assert len(ddos_only) >= 12
    g_ddos = ext.build_graph(_benign_bg_flows("10.0.1", 24) + ddos_only[:14])
    _, pred_dd, conf_dd, ctx_dd = merged_ood.score_graph(model, g_ddos)
    assert pred_dd == "DDoS" and ctx_dd.is_ood is False and conf_dd >= 0.85

    # 4. Graceful fallback when starting on an invalid/missing interface (must NEVER crash Edge Client!)
    sniffer_bad = OptionalScapySniffer(
        "client1", "10.0.1.1", 9001, iface="NON_EXISTENT_INTERFACE_XYZ_999"
    )
    ok = sniffer_bad.start()
    assert ok is False
    assert sniffer_bad.active is False
    assert "fallback_disabled" in sniffer_bad.status_message
    sniffer_bad.stop()


def test_multidomain_incident_aggregation_and_batch_close(tmp_path: Path, monkeypatch):
    manifest, model, _ = _ensure_staged_and_merged_ood()
    db_url = f"sqlite:///{(tmp_path / 'merge_test.db').as_posix()}"
    st = ServerState(
        database_url=db_url,
        models_dir=tmp_path / "models",
        staged_dir=STAGED_GRAPHS_DIR,
        base_model_path=BASE_MODEL_PATH,
        enable_flower=False,
        allow_sqlite_fallback=False,
    )

    # Register all 3 clients as HEALTHY
    for cid, dom, ui_p, gw_p in (
        ("client1", "smart_home", 8001, 9001),
        ("client2", "smart_factory", 8002, 9002),
        ("client3", "smart_hospital", 8003, 9003),
    ):
        st.registry.register_client(
            ClientRegistrationPayload(
                client_id=cid,
                domain=dom,
                display_name=dom,
                ui_port=ui_p,
                gateway_port=gw_p,
                status=ClientStatus.HEALTHY,
            )
        )

    def _make_slowloris_report(cid: str, dom: str, subnet: str, attacker_ip: str) -> IncidentReportPayload:
        cmeta = manifest["clients"][cid]
        ext = LiveFlowGraphExtractor(
            scaler_mean=cmeta["scaler_mean"],
            scaler_scale=cmeta["scaler_scale"],
            proto_map=manifest["proto_mapping"],
        )
        anon = SubgraphAnonymizer(cid, storage_root=tmp_path / "salts" / cid)
        slow_flows = [
            FlowRecord(
                saddr=attacker_ip,
                daddr=f"{subnet}.1",
                proto="tcp",
                stddev=3.2,
                n_in_conn_src=78.0,
                min_dur=3.5,
                state_number=STATE_SLOWLORIS_HALFOPEN,
                mean_dur=9.5,
                n_in_conn_dst=84.0,
                drate=0.0,
                srate=0.22,
                max_dur=13.5,
                is_anomalous_hint=True,
            )
            for _ in range(14)
        ]
        g = ext.build_graph(_benign_bg_flows(subnet, 24) + slow_flows)
        scores, lat_ms = compute_attention_rollout(model, g)
        metrics = eval_subgraph_metrics(model, g, scores, target_cls=1)
        anon_view = anon.anonymize_subgraph_view(g, scores, metrics, latency_ms=lat_ms)
        pruned, _ = extract_important_subgraph(g, scores, threshold=0.40)
        ser_graphs = [
            anon.serialize_pruned_graph(pruned, original_edge_count=g.num_edges, add_dp_noise=True)
            for _ in range(6)
        ]
        audit = anon.build_privacy_audit(ser_graphs, transfer_type="SUBGRAPH_ONLY_INCIDENT")
        return IncidentReportPayload(
            client_id=cid,
            domain=dom,
            trigger_type=TriggerType.SERVICE_EXHAUSTION,
            model_version=1,
            impact_telemetry=GatewayTelemetry(
                conn_pool_active=24,
                conn_pool_max=24,
                conn_pool_pct=100.0,
                conn_pool_high_secs=4.2,
                http_503_count=5,
                http_503_rate=80.0,
            ),
            ood_context=OODContext(
                is_ood=True,
                cosine_distance=0.42,
                cosine_threshold=0.20,
                behavior_distance=5.4,
                behavior_threshold=2.5,
                nearest_class_id=1,
                nearest_class_name="DDoS",
                confidence=0.61,
                ood_reason="behavioral_L2_exceeded",
            ),
            anonymized_xai_subgraph=anon_view,
            anonymized_graphs=ser_graphs,
            privacy_audit=audit,
        )

    # Multi-victim Slowloris hits BOTH client1 (smart_home) AND client2 (smart_factory) before patch!
    r1 = st.ingest_incident_report(_make_slowloris_report("client1", "smart_home", "10.0.1", "192.168.56.101"))
    r2 = st.ingest_incident_report(_make_slowloris_report("client2", "smart_factory", "10.0.2", "192.168.56.101"))
    assert r1["incident_id"] == "INC-001"
    assert r2["incident_id"] == "INC-002"
    assert st.registry.get_client("client1")["status"] == "AFFECTED_ISOLATED"
    assert st.registry.get_client("client2")["status"] == "AFFECTED_ISOLATED"
    assert st.registry.get_client("client3")["status"] == "HEALTHY"

    # SOC labels ONLY INC-001 -> Server automatically aggregates INC-002 subgraphs too!
    st.label_incident("INC-001", LabelIncidentRequest(class_name="Slowloris", mitigation_family="slowloris"))

    # Cloud never trains: without Flower gRPC there is no Edge Client to train, so retrain is refused.
    with pytest.raises(RuntimeError, match="Edge Client"):
        st.retrain_incident("INC-001", RetrainRequest(epochs=12))

    # A victim still under attack load refuses to train: the run is closed ABORTED, never left RUNNING
    def _victim_under_load(**kw):
        raise RuntimeError("Client bị tấn công client1 (SERVICE_EXHAUSTION) vẫn đang chịu tải tấn công")

    monkeypatch.setattr(st, "enable_flower", True)
    monkeypatch.setattr(st.flower, "running", True)
    monkeypatch.setattr(st.flower, "run_fcil_retrain_rounds", _victim_under_load)
    with pytest.raises(RuntimeError, match="chịu tải"):
        st.retrain_incident("INC-001", RetrainRequest(epochs=12))
    aborted = st.list_retrain_runs()[0]
    assert aborted["status"] == "ABORTED" and "chịu tải" in aborted["gate_details"]
    assert aborted["finished_at"] is not None
    assert st.get_incident("INC-001")["status"] != "RETRAINED"
    assert st.is_auto_train_running() is False

    # Stand-in for the Edge Clients' Federated FCIL rounds (the real rounds run in the e2e test).
    captured = {}

    def _fake_fcil_rounds(**kw):
        captured.update(kw)
        ckpt = tmp_path / "models" / f"botnet_gat_v{kw['target_version']}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(Path(BASE_MODEL_PATH).read_bytes())
        res = RetrainResult(
            incident_id=kw["incident_id"],
            run_id=kw["run_id"],
            target_version=kw["target_version"],
            class_names=list(kw["current_class_names"]) + [kw["assigned_label"]],
            epochs_run=kw["epochs"],
            final_loss=0.1,
            base_4cls_acc=97.0,
            new_cls_acc=100.0,
            overall_acc=97.5,
            gate_passed=True,
            gate_details="PASSED [stub Edge FCIL]",
            checkpoint_path=str(ckpt),
            checkpoint_sha256="0" * 64,
            participating_clients=list(kw["victim_client_ids"]),
            fl_rounds_run=kw["fl_rounds"],
        )
        return res, None, [], kw["prior_store"]

    monkeypatch.setattr(st, "enable_flower", True)
    monkeypatch.setattr(st.flower, "running", True)
    monkeypatch.setattr(st.flower, "run_fcil_retrain_rounds", _fake_fcil_rounds)
    ret = st.retrain_incident("INC-001", RetrainRequest(epochs=12))
    monkeypatch.setattr(st, "enable_flower", False)
    monkeypatch.setattr(st.flower, "running", False)

    # Both victim domains train on the merged subgraphs (6 + 6 anonymized graphs)
    assert captured["victim_client_ids"] == ["client1", "client2"]
    assert len(captured["anonymized_graphs"]) == 12
    assert captured["assigned_label"] == "Slowloris"
    assert ret.gate_passed is True, f"Validation Gate failed: {ret.gate_details}"
    assert ret.merged_incident_ids == ["INC-001", "INC-002"]
    assert "Multi-domain merged: INC-001, INC-002" in ret.gate_details
    assert st.get_incident("INC-001")["status"] == "RETRAINED"
    assert st.get_incident("INC-002")["status"] == "RETRAINED"
    assert st.get_incident("INC-002")["assigned_label"] == "Slowloris"

    # Targeted Deploy (--only-healthy) skips client1 & client2 and batch-closes BOTH INC-001 & INC-002 as DEPLOYED!
    dep = asyncio.run(st.deploy_model(version=2, only_healthy=True))
    by_cid = {o.client_id: o.action for o in dep.outcomes}
    assert by_cid["client1"] == "SKIP"
    assert by_cid["client2"] == "SKIP"
    assert set(dep.closed_incident_ids) == {"INC-001", "INC-002"}
    assert st.get_incident("INC-001")["status"] == "DEPLOYED"
    assert st.get_incident("INC-002")["status"] == "DEPLOYED"


def test_xai_rollout_high_fidelity_privacy_split_and_unblock_alert_levels(tmp_path: Path):
    """Verify multi-edge XAI rollout achieves high Fidelity+, clean directed Vietnamese subgraph,
    strict Cloud vs Edge privacy split, and 2-tier alert levels with 1-click IP unblock."""
    from shared.anonymizer import count_raw_ip_leaks
    from shared.config import STATE_RECON_SCAN

    manifest, model, _ = _ensure_staged_and_merged_ood()
    c2 = manifest["clients"]["client2"]
    ext = LiveFlowGraphExtractor(
        scaler_mean=c2["scaler_mean"],
        scaler_scale=c2["scaler_scale"],
        proto_map=manifest["proto_mapping"],
    )
    anon = SubgraphAnonymizer("client2", storage_root=tmp_path / "salts" / "client2")

    # Build a realistic mixed live graph: 24 benign internal sensors + 14 Reconnaissance attack flows from Kali
    kali_ip = "172.16.40.13"
    atk_flows = [
        FlowRecord(
            saddr=kali_ip,
            daddr="10.0.2.1",
            proto="tcp",
            stddev=0.002,
            n_in_conn_src=76.0,
            min_dur=0.005,
            state_number=STATE_RECON_SCAN,
            mean_dur=0.012,
            n_in_conn_dst=86.0,
            drate=12.0,
            srate=82.0,
            max_dur=0.02,
            is_anomalous_hint=True,
        )
        for _ in range(14)
    ]
    g = ext.build_graph(_benign_bg_flows("10.0.2", 24) + atk_flows)
    scores, lat_ms = compute_attention_rollout(model, g)
    metrics = eval_subgraph_metrics(model, g, scores, target_cls=3)

    # 1. Standard Yuan et al. Fidelity+ (high) and Fidelity- (low) + clean Sparsity
    assert metrics["fidelity_plus"] >= 0.70, f"Low standard Fidelity+: {metrics}"
    assert metrics["fidelity_minus"] <= 0.25, f"High standard Fidelity-: {metrics}"
    assert 30.0 <= metrics["sparsity"] <= 80.0, f"Unexpected Sparsity: {metrics}"

    # 2. Cloud view (include_local_masked_ip=False): 0 IP leakage, aggregated directed arrow, Vietnamese explanation
    sub_cloud = anon.anonymize_subgraph_view(
        g,
        scores,
        metrics,
        method="Attention_Rollout",
        latency_ms=lat_ms,
        predicted_class="Reconnaissance",
        confidence=0.986,
        domain="smart_factory",
        include_local_masked_ip=False,
        scaler_mean=ext.scaler_mean,
        scaler_scale=ext.scaler_scale,
    )
    cloud_json = sub_cloud.model_dump_json()
    assert count_raw_ip_leaks(cloud_json) == []
    assert "172.16" not in cloud_json
    assert all(n.display_label is None for n in sub_cloud.nodes)
    suspects_c = [n for n in sub_cloud.nodes if n.role == "suspect_src"]
    assert len(suspects_c) == 1, f"Expected exactly 1 red attacker node, got {suspects_c}"
    imp_edges = [e for e in sub_cloud.edges if e.is_important]
    assert len(imp_edges) >= 1 and imp_edges[0].flow_count == 14
    assert "14 luồng" in imp_edges[0].summary_tag
    assert "BotnetGAT nhận diện Reconnaissance" in sub_cloud.explanation_vi
    assert len(sub_cloud.top_features) >= 1

    # 3. Edge local view (include_local_masked_ip=True): shows masked Kali IP & Gateway name alongside HMAC
    sub_local = anon.anonymize_subgraph_view(
        g,
        scores,
        metrics,
        method="Attention_Rollout",
        latency_ms=lat_ms,
        predicted_class="Reconnaissance",
        confidence=0.986,
        domain="smart_factory",
        include_local_masked_ip=True,
        scaler_mean=ext.scaler_mean,
        scaler_scale=ext.scaler_scale,
    )
    suspect_local = next(n for n in sub_local.nodes if n.role == "suspect_src")
    hub_local = next(n for n in sub_local.nodes if n.role == "target_hub")
    assert suspect_local.display_label == "172.16.***.13"
    assert hub_local.display_label == "Gateway Smart Factory"

    # 3b. Majority-attack window (>50% attack edges: 22 Slowloris + 13 benign sensors) MUST NOT invert XAI!
    slow_22 = [
        FlowRecord(
            saddr=kali_ip,
            daddr="10.0.2.1",
            proto="tcp",
            stddev=1.8,
            n_in_conn_src=30.0,
            min_dur=0.8,
            state_number=STATE_SLOWLORIS_HALFOPEN,
            mean_dur=6.2,
            n_in_conn_dst=30.0,
            drate=0.1,
            srate=0.4,
            max_dur=11.0,
            is_anomalous_hint=True,
        )
        for _ in range(22)
    ]
    g_maj = ext.build_graph(_benign_bg_flows("10.0.2", 13) + slow_22)
    sc_maj, lat_maj = compute_attention_rollout(model, g_maj)
    met_maj = eval_subgraph_metrics(model, g_maj, sc_maj, target_cls=1)
    sub_maj = anon.anonymize_subgraph_view(
        g_maj,
        sc_maj,
        met_maj,
        method="Attention_Rollout",
        latency_ms=lat_maj,
        predicted_class="Slowloris",
        confidence=0.987,
        domain="smart_factory",
        include_local_masked_ip=True,
        scaler_mean=ext.scaler_mean,
        scaler_scale=ext.scaler_scale,
    )
    suspects_maj = [n for n in sub_maj.nodes if n.role == "suspect_src"]
    assert len(suspects_maj) == 1 and suspects_maj[0].display_label == "172.16.***.13", (
        f"Majority-attack window inverted XAI: {suspects_maj}"
    )
    imp_maj = [e for e in sub_maj.edges if e.is_important]
    assert len(imp_maj) == 1 and imp_maj[0].flow_count == 22, f"Unexpected important edges: {imp_maj}"

    # 4. 2-Tier Alert Levels (HEALTHY -> UNDER_ATTACK -> DEFENDING -> HEALTHY after 1-click unblock)
    gw = IoTGateway("client2", "smart_factory", port=0)
    assert gw.get_telemetry("HEALTHY").alert_level == "HEALTHY"
    assert gw.get_telemetry("AFFECTED_ISOLATED").alert_level == "ISOLATED"

    gw.add_mitigation(kali_ip, "Slowloris", confidence=0.986, mitigation_family="slowloris")
    tel_atk = gw.get_telemetry("HEALTHY")
    assert tel_atk.alert_level == "UNDER_ATTACK"
    assert tel_atk.last_attack_class == "Slowloris"
    assert tel_atk.last_attack_source_masked == "172.16.***.13"

    # Simulate 30 seconds elapsed since last attack packet -> transitions to DEFENDING (amber) while still blocked
    gw._last_attack_ts -= 30.0
    tel_def = gw.get_telemetry("HEALTHY")
    assert tel_def.alert_level == "DEFENDING"
    assert len(tel_def.active_mitigations) == 1

    # 1-click unblock by masked IP (`172.16.***.13`) -> immediately clears blocklist and returns to HEALTHY!
    ub = gw.remove_mitigation("172.16.***.13")
    assert ub["removed"] == ["172.16.***.13"]
    assert ub["remaining_count"] == 0
    assert gw.get_telemetry("HEALTHY").alert_level == "HEALTHY"

