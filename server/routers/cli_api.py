"""Router 9: SOC Terminal CLI Control API (/api/cli/*) invoked by `socctl`."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from shared.schemas import DeployRequest, FLRoundRequest, LabelIncidentRequest, RetrainRequest

router = APIRouter(prefix="/api/cli", tags=["SOC CLI Control"])


class PrepareDataCLIRequest(BaseModel):
    csv_path: Optional[str] = None
    num_clients: int = 3


class BenchmarkCLIRequest(BaseModel):
    samples: int = 12
    edge_threads: int = 1
    gnn_epochs: int = 120


class ExportCLIRequest(BaseModel):
    output_dir: Optional[str] = None


class UnblockCLIRequest(BaseModel):
    target: Optional[str] = None


@router.post("/prepare-data")
async def cli_prepare_data(req: PrepareDataCLIRequest, request: Request):
    st = request.app.state.server_state
    try:
        return await asyncio.to_thread(st.run_prepare_data, req.csv_path, req.num_clients)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/reload-manifest")
async def cli_reload_manifest(request: Request):
    st = request.app.state.server_state
    st.analyzer.reload_manifest()
    return {"ok": True}


@router.post("/distribute-data")
async def cli_distribute_data(request: Request):
    st = request.app.state.server_state
    try:
        return await st.distribute_data_to_clients()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/benchmark-xai")
async def cli_benchmark_xai(req: BenchmarkCLIRequest, request: Request):
    st = request.app.state.server_state
    try:
        res = await st.run_xai_benchmark(
            samples=req.samples,
            edge_threads=req.edge_threads,
            gnn_epochs=req.gnn_epochs,
        )
        return res.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/clients")
async def cli_list_clients(request: Request):
    st = request.app.state.server_state
    return {
        "overview": st.get_overview_state(),
        "clients": st.registry.list_clients(),
    }


@router.get("/incidents")
async def cli_list_incidents(request: Request):
    st = request.app.state.server_state
    return {"incidents": st.list_incidents()}


@router.get("/incidents/{incident_id}/inspect")
async def cli_inspect_incident(incident_id: str, request: Request):
    st = request.app.state.server_state
    target = None if incident_id.lower() == "latest" else incident_id
    try:
        return st.get_incident(target)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/incidents/{incident_id}/label")
async def cli_label_incident(incident_id: str, req: LabelIncidentRequest, request: Request):
    st = request.app.state.server_state
    target = None if incident_id.lower() == "latest" else incident_id
    try:
        return st.label_incident(target, req)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/incidents/{incident_id}/retrain")
async def cli_retrain_incident(incident_id: str, req: RetrainRequest, request: Request):
    st = request.app.state.server_state
    target = None if incident_id.lower() == "latest" else incident_id
    try:
        res = await asyncio.to_thread(st.retrain_incident, target, req)
        return res.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/incidents/{incident_id}/retrain-stream")
async def cli_retrain_stream(incident_id: str, req: RetrainRequest, request: Request):
    """Stream NDJSON epoch-by-epoch PyTorch progress live to `socctl retrain`."""
    st = request.app.state.server_state
    target = None if incident_id.lower() == "latest" else incident_id
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def _on_epoch(metric):
        loop.call_soon_threadsafe(
            q.put_nowait, {"event": "epoch", "data": metric.model_dump()}
        )

    async def _runner():
        try:
            res = await asyncio.to_thread(st.retrain_incident, target, req, _on_epoch)
            await q.put({"event": "done", "data": res.model_dump()})
        except Exception as exc:
            await q.put({"event": "error", "detail": str(exc)})

    asyncio.create_task(_runner())

    async def _gen():
        while True:
            item = await q.get()
            yield json.dumps(item) + "\n"
            if item["event"] in ("done", "error"):
                break

    return StreamingResponse(_gen(), media_type="application/x-ndjson")


@router.post("/deploy")
async def cli_deploy(req: DeployRequest, request: Request):
    st = request.app.state.server_state
    try:
        res = await st.deploy_model(req.version, only_healthy=req.only_healthy)
        return res.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/recover/{client_id}")
async def cli_recover(client_id: str, request: Request):
    st = request.app.state.server_state
    try:
        return await st.recover_client(client_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/unblock/{client_id}")
async def cli_unblock(client_id: str, req: UnblockCLIRequest, request: Request):
    st = request.app.state.server_state
    try:
        return await st.unblock_client_mitigations(client_id, target=req.target)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/fl-round")
async def cli_fl_round(req: FLRoundRequest, request: Request):
    st = request.app.state.server_state
    try:
        return await asyncio.to_thread(st.run_fl_rounds, req.rounds, req.local_epochs)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/export-report")
async def cli_export_report(req: ExportCLIRequest, request: Request):
    st = request.app.state.server_state
    out = Path(req.output_dir) if req.output_dir else None
    try:
        return await asyncio.to_thread(st.export_report, out)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/reset")
async def cli_reset(request: Request):
    st = request.app.state.server_state
    try:
        return await st.reset_system()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
