"""Router 2: Multi-Domain XAI Subgraph Viewer (/xai & /api/xai)."""
from __future__ import annotations

from fastapi import APIRouter, Request
from sqlalchemy import desc, select

from server.db_models import XAISubgraphRecord

router = APIRouter(tags=["Multi-Domain XAI"])


@router.get("/api/xai/subgraphs")
async def get_xai_subgraphs(request: Request, limit: int = 24):
    st = request.app.state.server_state
    latest_by_client = st.registry.get_latest_domain_subgraphs()
    with st.db.session() as s:
        rows = s.scalars(
            select(XAISubgraphRecord).order_by(desc(XAISubgraphRecord.id)).limit(limit)
        ).all()
        history = [
            {
                "id": r.id,
                "client_id": r.client_id,
                "domain": r.domain,
                "source_kind": r.source_kind,
                "predicted_class": r.predicted_class,
                "method": r.method,
                "fidelity_plus": r.fidelity_plus,
                "fidelity_minus": r.fidelity_minus,
                "sparsity": r.sparsity,
                "hit_rate": r.hit_rate,
                "latency_ms": r.latency_ms,
                "subgraph": r.subgraph_json,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ]
    return {
        "latest_by_client": latest_by_client,
        "history": history,
    }
