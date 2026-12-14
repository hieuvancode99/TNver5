"""Router 4: Incident Reporting, RCA & MITRE ATT&CK Threat Intelligence (/incidents & /api/incidents)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from shared.schemas import IncidentReportPayload

router = APIRouter(tags=["Incidents & RCA"])


@router.post("/api/incidents/report")
async def receive_incident_report(payload: IncidentReportPayload, request: Request):
    st = request.app.state.server_state
    try:
        return st.ingest_incident_report(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/api/incidents")
async def list_incidents(request: Request):
    st = request.app.state.server_state
    return {"incidents": st.list_incidents()}


@router.get("/api/incidents/{incident_id}")
async def get_incident_detail(incident_id: str, request: Request):
    st = request.app.state.server_state
    try:
        return st.get_incident(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
