"""Router 3: Cross-Domain Privacy Boundary & Subgraph-Only Privacy Audit (/privacy & /api/privacy)."""
from __future__ import annotations

from fastapi import APIRouter, Request
from sqlalchemy import desc, select

from server.db_models import PrivacyAuditRecord

router = APIRouter(tags=["Privacy Audit"])


@router.get("/api/privacy/audits")
async def get_privacy_audits(request: Request, limit: int = 50):
    st = request.app.state.server_state
    with st.db.session() as s:
        rows = s.scalars(
            select(PrivacyAuditRecord).order_by(desc(PrivacyAuditRecord.id)).limit(limit)
        ).all()
        items = [
            {
                "id": r.id,
                "client_id": r.client_id,
                "domain": r.domain,
                "transfer_type": r.transfer_type,
                "edges_original": r.edges_original,
                "edges_exported": r.edges_exported,
                "edges_pruned_pct": r.edges_pruned_pct,
                "dp_sigma": r.dp_sigma,
                "raw_ips_leaked": r.raw_ips_leaked,
                "payload_bytes_leaked": r.payload_bytes_leaked,
                "notes": r.notes,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ]
    overview = st.get_overview_state()
    return {
        "summary": overview["privacy_summary"],
        "boundary_policy": {
            "received_by_cloud": [
                "Federated GAT model weight updates (FedAvg / Flower gRPC)",
                "128-dim GAT + 10-dim behavioral class prototypes",
                "Subgraph-Only XAI pruned attack subgraphs (HMAC-SHA256 node hashes + DP σ=0.05)",
                "Aggregated Gateway health counters (pool %, 503/423/drop counts)",
            ],
            "never_leaves_edge": [
                "Raw PCAP / network packet payloads (0 bytes)",
                "Real source/destination IPv4/IPv6 addresses (0 leaked)",
                "Edge HMAC-SHA256 secret salt (.hmac_salt)",
                "Benign internal Smart Home / Factory / Hospital normal graphs",
            ],
        },
        "audits": items,
    }
