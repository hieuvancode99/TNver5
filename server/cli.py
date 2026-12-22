"""TNver5 SOC Terminal CLI (`socctl` / `python -m server.cli`) powered by Typer + Rich."""
from __future__ import annotations

import json
import os
from typing import Optional

import httpx
import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from data_pipeline.csv_to_graphs import prepare_data_pipeline
from shared.config import DEFAULT_CSV_PATH, FCIL_DEFAULT_EPOCHS, FCIL_DEFAULT_FL_ROUNDS, SERVER_PORT

app = typer.Typer(
    name="socctl",
    help="TNver5 SOC Terminal CLI — Cloud: investigate & label incidents | Edge Clients: self-train & auto-update",
    no_args_is_help=True,
)
console = Console()


def _server_url(server: Optional[str] = None) -> str:
    return (server or os.getenv("TNVER5_SERVER_URL") or f"http://127.0.0.1:{SERVER_PORT}").rstrip("/")


def _hint(cmd: str) -> None:
    console.print(Panel(f"[bold cyan]Next suggested step:[/] [white]{cmd}[/]", border_style="cyan", expand=False))


def _api_request(method: str, path: str, server: Optional[str] = None, json_body=None, timeout: float = 120.0):
    url = f"{_server_url(server)}{path}"
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.request(method, url, json=json_body)
            if resp.status_code >= 400:
                detail = resp.text
                try:
                    detail = resp.json().get("detail", detail)
                except Exception:
                    pass
                console.print(f"[bold red]Server Error ({resp.status_code}):[/] {detail}")
                raise typer.Exit(code=1)
            return resp.json()
    except httpx.ConnectError:
        console.print(
            f"[bold red]Cannot connect to Cloud Server at {_server_url(server)}.[/]\n"
            "Start the system first with `socctl up` (or `.\\scripts\\start_all.ps1`)."
        )
        raise typer.Exit(code=1)


@app.command("prepare-data")
def prepare_data(
    csv: str = typer.Option(str(DEFAULT_CSV_PATH), "--csv", help="Path to raw UNSW IoT Botnet CSV"),
    clients: int = typer.Option(3, "--clients", help="Number of Edge Clients to partition for"),
    server: Optional[str] = typer.Option(None, "--server", help="Cloud Server URL"),
):
    """Read raw CSV -> clean -> standardize (no leakage) -> build 3-Client PyG graphs + Base Replay -> verify 4-class model."""
    console.print(Panel("[bold]Phase 1: CSV -> 3-Client Graph Pipeline & Base Model Verification[/]", style="blue"))

    with console.status("[bold green]Processing CSV and building PyTorch Geometric graphs...[/]"):
        manifest = prepare_data_pipeline(
            csv_path=csv,
            num_clients=clients,
            progress_cb=lambda msg: console.print(f"  [dim]•[/] {msg}"),
        )

    # Notify running server if alive
    try:
        with httpx.Client(timeout=3.0, trust_env=False) as client:
            client.post(f"{_server_url(server)}/api/cli/reload-manifest")
    except Exception:
        pass

    tbl = Table(title="Staged Client Graph Bundles (data/staged_graphs/)", box=box.ROUNDED)
    tbl.add_column("Client ID", style="cyan bold")
    tbl.add_column("Domain", style="magenta")
    tbl.add_column("Total Graphs", justify="right")
    tbl.add_column("Train / Test", justify="right")
    tbl.add_column("Base 4-Cls Acc", justify="right", style="green bold")
    tbl.add_column("SHA-256 (prefix)", style="dim")

    eval_map = manifest.get("base_model_verification", {}).get("per_client_test", {})
    for cid, info in manifest["clients"].items():
        acc_str = f"{eval_map[cid]['accuracy']:.2f}%" if cid in eval_map else "N/A"
        tbl.add_row(
            cid,
            str(info["domain"]),
            str(info["total_graphs"]),
            f"{info['train_graphs']} / {info['test_graphs']}",
            acc_str,
            info["sha256"][:16],
        )
    console.print(tbl)

    g_eval = manifest.get("base_model_verification", {}).get("global_test", {})
    r_eval = manifest.get("base_model_verification", {}).get("server_replay_val", {})
    if g_eval:
        console.print(
            Panel(
                f"[bold green]fed_gat_global_model_4cls.pth Verified![/]\n"
                f"Global Test (240 graphs): [bold]{g_eval['accuracy']:.2f}% Acc[/] | "
                f"Macro F1: [bold]{g_eval['macro_f1']:.2f}%[/]\n"
                f"Server Base Replay Val ({r_eval.get('num_graphs', 0)} graphs): "
                f"[bold]{r_eval.get('accuracy', 0):.2f}% Acc[/] | "
                f"SHA-256: [dim]{manifest['server_base_replay']['sha256'][:16]}[/]",
                border_style="green",
            )
        )
    _hint("socctl distribute-data")


@app.command("distribute-data")
def distribute_data(server: Optional[str] = typer.Option(None, "--server")):
    """Push staged graphs to client1, client2, client3 and aggregate 128-dim Base Class Prototypes."""
    with console.status("[bold green]Distributing graph packages to 3 Edge Clients & calibrating prototypes...[/]"):
        res = _api_request("POST", "/api/cli/distribute-data", server=server, timeout=90.0)

    tbl = Table(title="Graph Distribution & Prototype Registration", box=box.ROUNDED)
    tbl.add_column("Client ID", style="cyan bold")
    tbl.add_column("Status")
    tbl.add_column("Local Graphs (Train / Test)", justify="right")
    tbl.add_column("SHA-256", style="dim")

    for cid, info in res.get("clients", {}).items():
        if info.get("ok"):
            tbl.add_row(
                cid,
                "[bold green]PROVISIONED[/]",
                f"{info.get('total', 0)} ({info.get('train', 0)} / {info.get('test', 0)})",
                str(info.get("sha256", ""))[:16],
            )
        else:
            tbl.add_row(cid, f"[bold red]FAILED[/] ({info.get('error', '')})", "-", "-")
    console.print(tbl)
    console.print(
        f"Global Prototype Bank Ready: [bold green]{res.get('global_prototypes_ready')}[/] "
        f"| Classes: {res.get('prototype_classes')}"
    )
    _hint("socctl clients   (or run M10 XAI evaluation: socctl benchmark-xai --samples 12)")


@app.command("benchmark-xai")
def benchmark_xai(
    samples: int = typer.Option(12, "--samples", help="Known attack test graphs per client"),
    edge_threads: int = typer.Option(1, "--edge-threads", help="CPU thread limit simulating Edge device"),
    gnn_epochs: int = typer.Option(120, "--gnn-epochs", help="Dual-Objective GNNExplainer optimization epochs"),
    server: Optional[str] = typer.Option(None, "--server"),
):
    """[M10 Benchmark] Evaluate Fidelity+/Fidelity-/Sparsity/HitRate & compare Edge vs Cloud XAI Latency."""
    with console.status(
        f"[bold cyan]Running M10 XAI Benchmark across 3 Edge Clients ({samples} graphs/client, Edge={edge_threads}T vs Cloud)...[/]"
    ):
        res = _api_request(
            "POST",
            "/api/cli/benchmark-xai",
            server=server,
            json_body={"samples": samples, "edge_threads": edge_threads, "gnn_epochs": gnn_epochs},
            timeout=240.0,
        )

    tbl = Table(
        title=f"M10 Graph XAI Benchmark ({res['run_batch_id']} | Edge={res['edge_threads']}T vs Cloud={res['cloud_threads']}T)",
        box=box.ROUNDED,
    )
    tbl.add_column("Client / Domain", style="cyan")
    tbl.add_column("Method", style="bold")
    tbl.add_column("Fidelity+ (↑)", justify="right", style="green")
    tbl.add_column("Fidelity- (↓)", justify="right")
    tbl.add_column("Sparsity%", justify="right")
    tbl.add_column("HitRate%", justify="right")
    tbl.add_column("Edge (ms)", justify="right", style="yellow")
    tbl.add_column("Cloud Comp (ms)", justify="right", style="blue")
    tbl.add_column("Cloud E2E (ms)", justify="right", style="magenta")

    for r in res.get("rows", []):
        tbl.add_row(
            f"{r['client_id']} ({r['domain']})",
            r["method"],
            f"{r['fidelity_plus']:.4f}",
            f"{r['fidelity_minus']:.4f}",
            f"{r['sparsity']:.1f}%",
            f"{r['hit_rate']:.1f}%",
            f"{r['edge_latency_ms']:.1f}",
            f"{r['cloud_compute_ms']:.1f}",
            f"{r['cloud_e2e_ms']:.1f}",
        )
    console.print(tbl)
    _hint("Open Cloud Console :8000/benchmark and :8000/xai to view live charts & per-domain subgraphs!")


@app.command("clients")
def list_clients(server: Optional[str] = typer.Option(None, "--server")):
    """Display live health, model version, local graphs, and Gateway metrics for all 3 Edge Clients."""
    data = _api_request("GET", "/api/cli/clients", server=server)
    ov = data["overview"]

    tbl = Table(
        title=f"TNver5 3-Client Fleet | Global v{ov['global_model_version']} ({', '.join(ov['global_class_names'])}) | DB: {ov['db_backend']}",
        box=box.ROUNDED,
    )
    tbl.add_column("Client", style="cyan bold")
    tbl.add_column("Domain", style="magenta")
    tbl.add_column("Status")
    tbl.add_column("Model", justify="center")
    tbl.add_column("Graphs", justify="right")
    tbl.add_column("Pool%", justify="right")
    tbl.add_column("503 / 423", justify="right")
    tbl.add_column("UDP Drop%", justify="right")
    tbl.add_column("CPU%", justify="right")
    tbl.add_column("Mitigated", justify="right", style="green")

    for c in data["clients"]:
        st_val = c["status"]
        st_badge = (
            "[bold green]HEALTHY[/]"
            if st_val == "HEALTHY"
            else ("[bold red]AFFECTED_ISOLATED[/]" if st_val == "AFFECTED_ISOLATED" else f"[yellow]{st_val}[/]")
        )
        t = c.get("telemetry", {})
        locked = "LOCK" if t.get("account_locked") else "OK"
        tbl.add_row(
            c["client_id"],
            c["domain"],
            st_badge,
            f"v{c['model_version']} ({len(c.get('class_names', []))} cls)",
            str(c.get("local_graph_count", 0)),
            f"{t.get('conn_pool_pct', 0):.0f}%",
            f"{t.get('http_503_count', 0)} / {locked}",
            f"{t.get('telemetry_drop_pct', 0):.1f}%",
            f"{t.get('cpu_load_pct', 0):.0f}%",
            str(t.get("mitigated_total", 0)),
        )
    console.print(tbl)


@app.command("incidents")
def list_incidents(server: Optional[str] = typer.Option(None, "--server")):
    """List received unknown-attack Incident Reports from Edge Clients."""
    data = _api_request("GET", "/api/cli/incidents", server=server)
    incs = data.get("incidents", [])
    if not incs:
        console.print("[yellow]No incidents reported yet. System is HEALTHY.[/]")
        return

    tbl = Table(title="Incident Reports (Anonymized Subgraph-Only Privacy)", box=box.ROUNDED)
    tbl.add_column("Incident ID", style="bold red")
    tbl.add_column("Victim Client", style="cyan")
    tbl.add_column("Trigger Type", style="yellow")
    tbl.add_column("Status", style="bold")
    tbl.add_column("Assigned Label", style="green")
    tbl.add_column("Top MITRE Match")
    tbl.add_column("Pruned% / RawIPs", justify="right")

    for inc in incs:
        top_m = inc["mitre_matches"][0] if inc.get("mitre_matches") else {}
        mitre_str = f"{top_m.get('attack_name', '-')} [{top_m.get('mitre_id', '-')}] ({top_m.get('match_score', 0)*100:.0f}%)" if top_m else "-"
        pa = inc.get("privacy_audit", {})
        tbl.add_row(
            inc["incident_id"],
            f"{inc['client_id']} ({inc['domain']})",
            inc["trigger_type"],
            inc["status"],
            inc.get("assigned_label") or "-",
            mitre_str,
            f"{pa.get('edges_pruned_pct', 0):.1f}% / {pa.get('raw_ips_leaked', 0)}",
        )
    console.print(tbl)
    _hint(f"socctl inspect {incs[0]['incident_id']}")


@app.command("inspect")
def inspect_incident(
    inc_id: str = typer.Argument("latest", help="Incident ID (e.g. INC-001) or 'latest'"),
    server: Optional[str] = typer.Option(None, "--server"),
):
    """Display RCA causal chain, Graph XAI summary, Subgraph-Only Privacy audit, and MITRE ATT&CK ranking."""
    inc = _api_request("GET", f"/api/cli/incidents/{inc_id}/inspect", server=server)
    rca = inc.get("rca_report") or {}
    pa = inc.get("privacy_audit") or {}
    xai = rca.get("xai_summary") or {}

    console.print(
        Panel(
            f"[bold red]{inc['incident_id']}[/] | Victim: [cyan]{inc['client_id']} ({inc['domain']})[/] | "
            f"Trigger: [yellow]{inc['trigger_type']}[/] | Status: [bold]{inc['status']}[/]\n\n"
            f"[bold]Root Cause Summary:[/]\n{rca.get('root_cause_summary', '-')}\n\n"
            + "\n".join(f"  {step}" for step in rca.get("causal_chain", [])),
            title="Root Cause Analysis (RCA)",
            border_style="red",
        )
    )

    console.print(
        Panel(
            f"Transfer Mode: [bold cyan]{pa.get('transfer_type', 'SUBGRAPH_ONLY_INCIDENT')}[/]\n"
            f"XAI Data Minimization: [bold green]{pa.get('edges_pruned_pct', 0):.1f}%[/] benign internal edges pruned "
            f"({pa.get('edges_exported', 0)}/{pa.get('edges_original', 0)} edges exported across {inc.get('num_anonymized_graphs', 0)} subgraphs)\n"
            f"HMAC-SHA256 Node Hashing: [bold green]ENABLED[/] | DP Noise σ: [bold]{pa.get('dp_sigma', 0.05)}[/] | "
            f"Raw IPs Leaked: [bold green]{pa.get('raw_ips_leaked', 0)}[/] | Payload Leaked: [bold green]{pa.get('payload_bytes_leaked', 0)} B[/]\n"
            f"XAI Metrics ({xai.get('method', '-') }): Fidelity+={xai.get('fidelity_plus', 0):.3f} | "
            f"Fidelity-={xai.get('fidelity_minus', 0):.3f} | Sparsity={xai.get('sparsity', 0):.1f}% | "
            f"Suspect Hashed Nodes={', '.join(xai.get('top_suspect_nodes', []))}",
            title="Subgraph-Only Privacy & Graph XAI Audit",
            border_style="green",
        )
    )

    # Feature Z-score table
    z_tbl = Table(title="Top Anomalous Edge Features (Z-Score vs Normal Baseline)", box=box.SIMPLE_HEAVY)
    z_tbl.add_column("Feature", style="cyan")
    z_tbl.add_column("Incident Mean", justify="right")
    z_tbl.add_column("Normal Mean", justify="right")
    z_tbl.add_column("Z-Score", justify="right", style="bold yellow")
    for z in (rca.get("feature_zscores") or [])[:6]:
        z_tbl.add_row(z["feature"], f"{z['incident_mean']:+.3f}", f"{z['normal_mean']:+.3f}", f"{z['z_score']:+.2f}σ")
    console.print(z_tbl)

    # MITRE ATT&CK Match Ranking
    m_tbl = Table(title="MITRE ATT&CK Threat Intelligence Matching", box=box.ROUNDED)
    m_tbl.add_column("Attack Profile", style="bold")
    m_tbl.add_column("MITRE ID", style="magenta")
    m_tbl.add_column("Feat Sim", justify="right")
    m_tbl.add_column("Impact Sim", justify="right")
    m_tbl.add_column("MatchScore", justify="right", style="bold green")
    m_tbl.add_column("Suggested Action")
    for m in rca.get("mitre_matches", []):
        m_tbl.add_row(
            m["attack_name"],
            m["mitre_id"],
            f"{m['feature_similarity']:.3f}",
            f"{m['impact_similarity']:.3f}",
            f"{m['match_score'] * 100:.1f}%",
            m["suggested_action"],
        )
    console.print(m_tbl)

    rec_name = rca.get("recommended_class_name", "Slowloris")
    _hint(f"socctl label {inc['incident_id']} --name {rec_name}")


@app.command("label")
def label_incident(
    inc_id: str = typer.Argument("latest", help="Incident ID (e.g. INC-001) or 'latest'"),
    name: Optional[str] = typer.Option(None, "--name", help="New class name (expands Global Schema K -> K+1)"),
    existing_class: Optional[str] = typer.Option(None, "--existing-class", help="Merge variant into existing class"),
    mitigation_family: Optional[str] = typer.Option(None, "--mitigation-family", help="Optional mitigation profile override"),
    fl_rounds: int = typer.Option(FCIL_DEFAULT_FL_ROUNDS, "--fl-rounds", help="Flower FL rounds the Edge Clients train for"),
    epochs: int = typer.Option(FCIL_DEFAULT_EPOCHS, "--epochs", help="Total local epochs budget split across FL rounds"),
    server: Optional[str] = typer.Option(None, "--server"),
):
    """Assign a label on the Cloud; the Edge Clients then train by themselves and auto-update.

    Flow: Cloud label -> new (expanded) weights sent to clients -> each client trains locally
    (Flower FCIL) -> Cloud FedAvg + Validation Gate (no Cloud training) -> newest version is
    rolled out automatically to every HEALTHY client (isolated victims are skipped).
    """
    url = f"{_server_url(server)}/api/cli/incidents/{inc_id}/label-stream"
    body = {
        "class_name": name,
        "existing_class": existing_class,
        "mitigation_family": mitigation_family,
        "fl_rounds": fl_rounds,
        "epochs": epochs,
    }
    final = None
    try:
        with httpx.Client(timeout=None, trust_env=False) as client:
            with client.stream("POST", url, json=body) as resp:
                if resp.status_code >= 400:
                    detail = resp.read().decode()
                    try:
                        detail = json.loads(detail).get("detail", detail)
                    except Exception:
                        pass
                    console.print(f"[bold red]Label failed ({resp.status_code}):[/] {detail}")
                    raise typer.Exit(code=1)
                for line in resp.iter_lines():
                    if not line:
                        continue
                    msg = json.loads(line)
                    ev = msg.get("event")
                    d = msg.get("data") or {}
                    if ev == "labeled":
                        console.print(
                            Panel(
                                f"[bold green]Incident {d['incident_id']} labeled on Cloud[/]\n"
                                f"Assigned Class: [bold cyan]{d['assigned_label']}[/] ({d['label_mode']}) | "
                                f"Mitigation Family: [yellow]{d.get('mitigation_family') or 'generic'}[/]\n"
                                "[dim]Cloud does not train: new weights are now sent to the Edge Clients.[/]",
                                border_style="green",
                            )
                        )
                    elif ev == "client_training":
                        console.print(
                            f"[bold cyan]Edge Clients self-training -> v{d.get('target_version')}[/] "
                            f"(Flower FCIL, {fl_rounds} rounds). Live convergence table: Edge UI :8001/:8002/:8003"
                        )
                    elif ev == "round":
                        console.print(
                            f"  Round [bold]{d['epoch']:02d}/{d['total_epochs']:02d}[/] | "
                            f"Client avg loss: [yellow]{d['loss']:.4f}[/] | "
                            f"Gate check (Cloud, read-only): Base 4-Cls [green]{d['base_4cls_acc']:.2f}%[/] | "
                            f"New Class [cyan]{d['new_cls_acc']:.2f}%[/]"
                        )
                    elif ev == "rollout":
                        console.print(f"[bold cyan]Validation Gate PASSED -> auto rollout v{d.get('version')} to HEALTHY clients...[/]")
                    elif ev == "done":
                        final = d
                    elif ev == "error":
                        console.print(f"[bold red]Edge training pipeline error:[/] {msg.get('detail')}")
                        raise typer.Exit(code=1)
    except httpx.ConnectError:
        console.print(f"[bold red]Cannot connect to Cloud Server at {_server_url(server)}.[/]")
        raise typer.Exit(code=1)

    if not final:
        return
    tr = final.get("train") or {}
    passed = bool(tr.get("gate_passed"))
    style = "green" if passed else "red"
    participants = ", ".join(tr.get("participating_clients") or []) or "-"
    merged = tr.get("merged_incident_ids") or [final.get("incident_id")]
    console.print(
        Panel(
            f"Validation Gate: [bold {style}]{tr.get('gate_details', '-')}[/]\n"
            f"Model: [bold]v{tr.get('target_version')}[/] | Schema: {tr.get('class_names')}\n"
            f"Trained on Edge Clients: [green]{participants}[/] | Incidents covered: [cyan]{', '.join(merged)}[/]\n"
            f"SHA-256: [dim]{tr.get('checkpoint_sha256') or '-'}[/]",
            title="Edge Federated Training Result",
            border_style=style,
        )
    )
    dep = final.get("deploy") or {}
    for o in dep.get("outcomes", []):
        if o["action"] == "SKIP":
            console.print(f"  [bold yellow][SKIP][/] {o['client_id']} ({o['status']}) — {o['reason']}")
        elif o["action"] == "PUSH":
            console.print(
                f"  [bold green][UPDATED][/] {o['client_id']} ({o['domain']}) -> [bold]v{o['model_version']}[/] | "
                f"FedEval Acc: [green]{(o.get('fedeval_accuracy') or 0):.2f}%[/] | "
                f"Macro F1: {(o.get('fedeval_macro_f1') or 0):.2f}% ({o['transport']})"
            )
        else:
            console.print(f"  [bold red][FAIL][/] {o['client_id']} — {o['reason']}")
    skipped = [o["client_id"] for o in dep.get("outcomes", []) if o["action"] == "SKIP"]
    if skipped:
        _hint(" && ".join(f"socctl recover {cid}" for cid in skipped) + "   (victim syncs to the newest version)")
    elif passed:
        _hint("socctl clients")


@app.command("recover")
def recover_client(
    client_id: str = typer.Argument(..., help="Victim client ID to recover (e.g. client1)"),
    server: Optional[str] = typer.Option(None, "--server"),
):
    """Cleanly recover isolated victim client back to HEALTHY and sync to latest Global Model."""
    res = _api_request("POST", f"/api/cli/recover/{client_id}", server=server, timeout=60.0)
    console.print(
        Panel(
            f"[bold green]Recovered {res['client_id']} ({res['domain']}) -> HEALTHY[/]\n"
            f"Synced Model Version: [bold]v{res['model_version']}[/] | Schema: {res['class_names']}",
            border_style="green",
        )
    )
    _hint("socctl clients")


@app.command("unblock")
def unblock_ip(
    client_id: str = typer.Argument("all", help="Client ID (client1/client2/client3) or 'all'"),
    ip: Optional[str] = typer.Option(None, "--ip", help="Specific raw or masked IP (e.g. 172.16.***.13); omit to clear all"),
    server: Optional[str] = typer.Option(None, "--server"),
):
    """Unblock an IP (or clear Active Mitigation Blocklist) on one Edge Client or all clients."""
    res = _api_request(
        "POST",
        f"/api/cli/unblock/{client_id}",
        server=server,
        json_body={"target": ip},
        timeout=20.0,
    )
    tbl = Table(title=f"Active Mitigation Unblock ({client_id})", box=box.ROUNDED)
    tbl.add_column("Client", style="cyan")
    tbl.add_column("Status")
    tbl.add_column("Unblocked IPs", style="green")
    tbl.add_column("Remaining", justify="right")
    for cid, info in res.get("results", {}).items():
        if info.get("ok"):
            removed = ", ".join(info.get("removed") or []) or "(none)"
            tbl.add_row(cid, "[green]OK[/]", removed, str(info.get("remaining_count", 0)))
        else:
            tbl.add_row(cid, f"[red]{info.get('error', 'FAIL')}[/]", "-", "-")
    console.print(tbl)


@app.command("fl-round")
def fl_round(
    rounds: int = typer.Option(2, "--rounds", help="Number of Flower FedAvg rounds"),
    local_epochs: int = typer.Option(2, "--local-epochs", help="Local epochs per healthy client"),
    server: Optional[str] = typer.Option(None, "--server"),
):
    """[Mode 1] Run standard Flower FedAvg rounds across HEALTHY clients (0 B raw traffic exported)."""
    with console.status(f"[bold green]Running {rounds} Flower FedAvg round(s) across HEALTHY clients...[/]"):
        res = _api_request(
            "POST",
            "/api/cli/fl-round",
            server=server,
            json_body={"rounds": rounds, "local_epochs": local_epochs},
            timeout=180.0,
        )

    tbl = Table(title=f"Flower FedAvg Results -> New Global Model v{res['new_version']}", box=box.ROUNDED)
    tbl.add_column("Round", justify="center")
    tbl.add_column("Participants", style="green")
    tbl.add_column("Skipped", style="yellow")
    tbl.add_column("Avg Loss", justify="right")
    tbl.add_column("FedEval Acc", justify="right", style="bold green")
    tbl.add_column("Macro F1", justify="right")

    for r in res.get("rounds", []):
        tbl.add_row(
            str(r["round_number"]),
            ", ".join(r["participating_clients"]),
            ", ".join(r["skipped_clients"]) or "-",
            f"{r['avg_loss']:.4f}",
            f"{r['global_acc']:.2f}%",
            f"{r['macro_f1']:.2f}%",
        )
    console.print(tbl)


@app.command("export-report")
def export_report(
    out: Optional[str] = typer.Option(None, "--out", help="Output directory for CSV/JSON thesis tables"),
    server: Optional[str] = typer.Option(None, "--server"),
):
    """Export PostgreSQL monitoring metrics (XAI Benchmark, Privacy Audits, FL Rounds, Incidents) to CSV & JSON."""
    res = _api_request("POST", "/api/cli/export-report", server=server, json_body={"output_dir": out})
    lines = [f"  • [cyan]{k}[/]: {v}" for k, v in res.get("files", {}).items()]
    console.print(Panel("\n".join(lines), title=f"Exported Reports -> {res['output_dir']}", border_style="green"))


@app.command("reset")
def reset_system(server: Optional[str] = typer.Option(None, "--server")):
    """Reset Cloud Server, PostgreSQL runtime tables, and all 3 Edge Clients back to Base 4-Class v1."""
    res = _api_request("POST", "/api/cli/reset", server=server, timeout=60.0)
    console.print(
        Panel(
            f"[bold green]System reset to Base 4-Class v1 (HEALTHY)[/]\n"
            f"Clients synced: {list(res.get('clients', {}).keys())}",
            border_style="green",
        )
    )
    _hint("socctl distribute-data")


@app.command("up")
def start_all_services(
    server_host: str = typer.Option("127.0.0.1", "--server-host", help="Cloud Server host address for Edge Clients."),
    mitigation_mode: str = typer.Option("surgical", "--mitigation-mode", help="Mitigation mode: surgical or strict_ip_drop."),
    scapy: bool = typer.Option(True, "--scapy/--no-scapy", help="Enable L3/L4 Scapy SYN monitor (auto-fallback if non-Admin/no Npcap)."),
    scapy_iface: str = typer.Option("", "--scapy-iface", help="Optional network interface for Scapy sniffer."),
    skip_postgres: bool = typer.Option(False, "--skip-postgres", help="Skip starting Docker PostgreSQL 16."),
    skip_firewall: bool = typer.Option(False, "--skip-firewall", help="Skip Windows Firewall rule check for TCP/UDP 9001-9003."),
    skip_sync: bool = typer.Option(False, "--skip-sync", help="Skip waiting for clients and auto prepare/distribute-data."),
    restart: bool = typer.Option(False, "--restart", help="Stop any running TNver5 services first before starting."),
    wait_timeout: int = typer.Option(60, "--wait-timeout", help="Seconds to wait for all 3 Edge Clients to connect."),
):
    """Start PostgreSQL, Cloud Server, 3 Edge Clients, and auto-sync data in one command."""
    import shutil
    import subprocess
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent
    start_script = project_root / "scripts" / "start_all.ps1"
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        console.print("[bold red]PowerShell (pwsh/powershell) not found on PATH.[/]")
        raise typer.Exit(code=1)

    cmd = [
        shell,
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(start_script),
        "-ServerHost",
        server_host,
        "-MitigationMode",
        mitigation_mode,
        "-WaitTimeoutSec",
        str(wait_timeout),
    ]
    if not scapy:
        cmd.append("-DisableScapy")
    if scapy_iface:
        cmd.extend(["-ScapyIface", scapy_iface])
    if skip_postgres:
        cmd.append("-SkipPostgres")
    if skip_firewall:
        cmd.append("-SkipFirewall")
    if skip_sync:
        cmd.append("-SkipSync")
    if restart:
        cmd.append("-Restart")

    raise typer.Exit(code=subprocess.call(cmd, cwd=str(project_root)))


@app.command("down")
def stop_all_services(
    stop_postgres: bool = typer.Option(False, "--stop-postgres", help="Also stop the Docker PostgreSQL 16 container."),
):
    """Stop the TNver5 Cloud Server and all 3 Edge Clients cleanly."""
    import shutil
    import subprocess
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent
    stop_script = project_root / "scripts" / "stop_all.ps1"
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        console.print("[bold red]PowerShell (pwsh/powershell) not found on PATH.[/]")
        raise typer.Exit(code=1)

    cmd = [shell, "-ExecutionPolicy", "Bypass", "-File", str(stop_script)]
    if stop_postgres:
        cmd.append("-StopPostgres")

    raise typer.Exit(code=subprocess.call(cmd, cwd=str(project_root)))


if __name__ == "__main__":
    app()
