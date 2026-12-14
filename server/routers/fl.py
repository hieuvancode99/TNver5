"""Router 6: Federated Learning History & Model Lineage Registry (/fl & /api/fl)."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from sqlalchemy import desc, select

from server.db_models import FLRoundRecordModel

router = APIRouter(tags=["Federated Learning & Models"])


@router.get("/api/fl/state")
async def get_fl_state(request: Request):
    st = request.app.state.server_state
    with st.db.session() as s:
        fl_rows = s.scalars(
            select(FLRoundRecordModel).order_by(desc(FLRoundRecordModel.id)).limit(50)
        ).all()
        rounds = [
            {
                "id": r.id,
                "round_number": r.round_number,
                "model_version": r.model_version,
                "participating_clients": list(r.participating_clients or []),
                "skipped_clients": list(r.skipped_clients or []),
                "avg_loss": r.avg_loss,
                "global_acc": r.global_acc,
                "macro_f1": r.macro_f1,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in fl_rows
        ]
    connected_fl = sorted(st.flower.get_connected_flower_clients().keys()) if st.flower.running else []
    return {
        "flower_running": st.flower.running,
        "flower_port": st.flower.port,
        "flower_connected_clients": connected_fl,
        "model_versions": st.list_model_versions(),
        "fl_rounds": rounds,
    }


@router.get("/api/models/{version}/download")
async def download_model_checkpoint(version: int, request: Request):
    st = request.app.state.server_state
    mv = st.get_model_version(version)
    if mv is None:
        raise HTTPException(status_code=404, detail=f"Model version v{version} not found.")
    path = Path(mv.checkpoint_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint missing on disk: {path}")
    return FileResponse(
        str(path),
        media_type="application/octet-stream",
        filename=path.name,
    )
