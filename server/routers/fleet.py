"""Router 1: Fleet Health, Edge Telemetry Heartbeats & Live Alert Stream (/fleet & /api/fleet)."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import desc, select

from server.db_models import AlertEventRecord
from shared.schemas import (
    AlertTelemetryEvent,
    ClientHeartbeatPayload,
    ClientRegistrationPayload,
    PrototypeBankPayload,
)

router = APIRouter(tags=["Fleet Monitoring"])


@router.get("/api/fleet/state")
async def get_fleet_state(request: Request):
    st = request.app.state.server_state
    with st.db.session() as s:
        alerts = s.scalars(
            select(AlertEventRecord).order_by(desc(AlertEventRecord.id)).limit(50)
        ).all()
        alert_list = [
            {
                "id": a.id,
                "client_id": a.client_id,
                "domain": a.domain,
                "event_type": a.event_type,
                "predicted_class": a.predicted_class,
                "is_ood": a.is_ood,
                "mitigated": a.mitigated,
                "confidence": a.confidence,
                "details": a.details,
                "created_at": a.created_at.isoformat() if a.created_at else "",
            }
            for a in alerts
        ]
    return {
        "overview": st.get_overview_state(),
        "clients": st.registry.list_clients(),
        "alerts": alert_list,
    }


@router.post("/api/clients/register")
async def register_client(payload: ClientRegistrationPayload, request: Request):
    st = request.app.state.server_state
    client_info = st.registry.register_client(payload)
    g_proto = st.registry.get_global_prototypes()
    await st.ws.broadcast_dashboard("client_update", client_info)
    return {
        "ok": True,
        "client": client_info,
        "global_prototypes": g_proto.model_dump() if g_proto else None,
    }


@router.post("/api/clients/{client_id}/heartbeat")
async def client_heartbeat(client_id: str, payload: ClientHeartbeatPayload, request: Request):
    st = request.app.state.server_state
    client_info = st.registry.update_heartbeat(payload)
    await st.ws.broadcast_dashboard("client_heartbeat", client_info)
    # Tell the Edge the newest published global version so a HEALTHY client that missed a
    # rollout (offline / reconnecting) automatically pulls the latest weights by itself.
    latest_mv = st.get_latest_model_version()
    return {
        "ok": True,
        "latest_model_version": int(latest_mv.version),
        "sync_allowed": not st.is_auto_train_running(),
    }


@router.post("/api/clients/{client_id}/prototypes")
async def register_prototypes(client_id: str, payload: PrototypeBankPayload, request: Request):
    st = request.app.state.server_state
    try:
        merged = st.registry.register_client_prototypes(client_id, payload)
        await st.ws.broadcast_dashboard(
            "prototypes_updated",
            {"client_id": client_id, "classes": merged.class_names},
        )
        return {"ok": True, "global_prototypes": merged.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class UnblockClientRequest(BaseModel):
    target: Optional[str] = None


@router.post("/api/fleet/clients/{client_id}/unblock")
async def fleet_unblock_client(client_id: str, req: UnblockClientRequest, request: Request):
    st = request.app.state.server_state
    try:
        return await st.unblock_client_mitigations(client_id, target=req.target)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/api/clients/alert")
async def ingest_alert(payload: AlertTelemetryEvent, request: Request):
    st = request.app.state.server_state
    return st.ingest_alert_event(payload)
