"""Router 7: M10 XAI Fidelity/Sparsity/HitRate & Edge-vs-Cloud Latency Benchmark (/benchmark)."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from sqlalchemy import desc, select

from server.db_models import XAIBenchmarkRecord

router = APIRouter(tags=["M10 XAI Benchmark"])


class CloudExplainRequest(BaseModel):
    graph: Dict[str, Any]  # anonymized SerializedGraph (no raw IPs)
    method: str
    target_cls: Optional[int] = None
    gnn_epochs: int = 120


@router.post("/api/benchmark/cloud-explain")
async def cloud_explain(req: CloudExplainRequest, request: Request):
    """Cloud side of the measured Edge -> Cloud explanation round trip.

    The Edge uploads one anonymized graph over the real network; the Cloud deserializes it,
    runs the requested XAI method on all CPU threads and returns its own compute time.
    """
    st = request.app.state.server_state
    try:
        return await asyncio.to_thread(
            st.cloud_explain_for_benchmark,
            req.graph,
            req.method,
            req.target_cls,
            req.gnn_epochs,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/api/benchmark/results")
async def get_benchmark_results(request: Request):
    st = request.app.state.server_state
    with st.db.session() as s:
        rows = s.scalars(
            select(XAIBenchmarkRecord).order_by(desc(XAIBenchmarkRecord.id)).limit(60)
        ).all()
        items = [
            {
                "id": r.id,
                "run_batch_id": r.run_batch_id,
                "client_id": r.client_id,
                "domain": r.domain,
                "method": r.method,
                "samples": r.samples,
                "edge_threads": r.edge_threads,
                "cloud_threads": r.cloud_threads,
                "fidelity_plus": r.fidelity_plus,
                "fidelity_minus": r.fidelity_minus,
                "sparsity": r.sparsity,
                "hit_rate": r.hit_rate,
                "edge_latency_ms": r.edge_latency_ms,
                "cloud_compute_ms": r.cloud_compute_ms,
                "cloud_e2e_ms": r.cloud_e2e_ms,
                "network_overhead_ms": r.network_overhead_ms,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ]
    latest_batch_id = items[0]["run_batch_id"] if items else None
    latest_rows = [x for x in items if x["run_batch_id"] == latest_batch_id] if latest_batch_id else []
    return {
        "latest_batch_id": latest_batch_id,
        "latest_rows": latest_rows,
        "history": items,
    }
