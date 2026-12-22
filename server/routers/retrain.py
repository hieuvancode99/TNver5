"""Router 5: Incident Investigation & Labeling Studio (/retrain page & /api/retrain/*).

The Cloud only investigates incidents and assigns labels. Saving a label automatically sends the
new (expanded) weights to the Edge Clients, which train locally (Flower FCIL); the Cloud then runs
the read-only Validation Gate and rolls the newest version out to every HEALTHY client.
There is no Cloud training endpoint and no manual deploy button. Shares the same backend as
`socctl inspect / label / recover`.
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from shared.config import FCIL_DEFAULT_EPOCHS, FCIL_DEFAULT_FL_ROUNDS
from shared.schemas import LabelIncidentRequest, RetrainRequest

router = APIRouter(tags=["Incident Investigation & Labeling"])
logger = logging.getLogger("tnver5.labeling")


class LabelAndTrainRequest(LabelIncidentRequest):
    """Label payload + optional Edge-training knobs (defaults are the thesis settings)."""

    auto_train: bool = True
    fl_rounds: int = FCIL_DEFAULT_FL_ROUNDS
    epochs: int = FCIL_DEFAULT_EPOCHS


@router.get("/api/retrain/state")
async def get_labeling_studio_state(request: Request):
    st = request.app.state.server_state
    return {
        "overview": st.get_overview_state(),
        "incidents": st.list_incidents(),
        "retrain_runs": st.list_retrain_runs(),
        "model_versions": st.list_model_versions(),
        "clients": st.registry.list_clients(),
        "auto_train_running": st.is_auto_train_running(),
        "auto_train_job": st._auto_train_job,
    }


@router.get("/api/retrain/incidents/{incident_id}")
async def get_incident_detail(incident_id: str, request: Request):
    st = request.app.state.server_state
    target = None if incident_id.lower() == "latest" else incident_id
    try:
        return st.get_incident(target)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


async def _run_pipeline_in_background(st, incident_id: str, train_req: RetrainRequest) -> None:
    try:
        await st.run_auto_train_pipeline(incident_id, train_req)
    except Exception as exc:  # state already records FAILED + broadcasts it
        logger.warning("Auto Edge-training pipeline for %s failed: %s", incident_id, exc)


@router.post("/api/retrain/incidents/{incident_id}/label")
async def studio_label_incident(incident_id: str, req: LabelAndTrainRequest, request: Request):
    st = request.app.state.server_state
    if req.auto_train and st.is_auto_train_running():
        raise HTTPException(
            status_code=409,
            detail="Các Client đang tự train cho một nhãn khác, hãy chờ phiên đó hoàn tất.",
        )
    try:
        train_req = RetrainRequest(fl_rounds=req.fl_rounds, epochs=req.epochs)
        out = st.label_incident(
            incident_id,
            LabelIncidentRequest(
                class_name=req.class_name,
                existing_class=req.existing_class,
                mitigation_family=req.mitigation_family,
            ),
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if req.auto_train:
        asyncio.create_task(_run_pipeline_in_background(st, out["incident_id"], train_req))
        out["auto_train"] = "STARTED"
    else:
        out["auto_train"] = "SKIPPED"
    return out


@router.post("/api/retrain/recover/{client_id}")
async def studio_recover_client(client_id: str, request: Request):
    st = request.app.state.server_state
    try:
        return await st.recover_client(client_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
