"""Router 5: Interactive Server Model Retraining & Rollout Studio (/retrain & /api/retrain).

Shares the exact same backend service layer as `socctl label / retrain / deploy / recover`.
Zero fake-attack or dry-run endpoints exist here — only genuine PyTorch retraining on real Edge incidents.
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request

from shared.schemas import DeployRequest, LabelIncidentRequest, RetrainRequest

router = APIRouter(tags=["Model Retraining Studio"])


@router.get("/api/retrain/state")
async def get_retrain_studio_state(request: Request):
    st = request.app.state.server_state
    return {
        "overview": st.get_overview_state(),
        "incidents": st.list_incidents(),
        "retrain_runs": st.list_retrain_runs(),
        "model_versions": st.list_model_versions(),
        "clients": st.registry.list_clients(),
        "retrain_in_progress": st._retrain_in_progress,
        "live_progress": st._live_retrain_progress,
    }


@router.post("/api/retrain/incidents/{incident_id}/label")
async def studio_label_incident(incident_id: str, req: LabelIncidentRequest, request: Request):
    st = request.app.state.server_state
    try:
        return st.label_incident(incident_id, req)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/api/retrain/incidents/{incident_id}/start")
async def studio_start_retrain(incident_id: str, req: RetrainRequest, request: Request):
    st = request.app.state.server_state
    try:
        res = await asyncio.to_thread(st.retrain_incident, incident_id, req)
        return res.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/api/retrain/deploy")
async def studio_deploy_model(req: DeployRequest, request: Request):
    st = request.app.state.server_state
    try:
        res = await st.deploy_model(req.version, only_healthy=req.only_healthy)
        return res.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/api/retrain/recover/{client_id}")
async def studio_recover_client(client_id: str, request: Request):
    st = request.app.state.server_state
    try:
        return await st.recover_client(client_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
