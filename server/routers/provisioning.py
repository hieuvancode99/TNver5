"""Router 8: Staged CSV-to-Graph Provisioning API (/api/provisioning/*)."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from data_pipeline.csv_to_graphs import load_dataset_manifest

router = APIRouter(tags=["Graph Provisioning"])


@router.get("/api/provisioning/manifest")
async def get_provisioning_manifest(request: Request):
    st = request.app.state.server_state
    manifest = load_dataset_manifest(st.staged_dir)
    if manifest is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset manifest not found. Run `socctl prepare-data` first.",
        )
    return manifest


@router.get("/api/provisioning/graphs/{client_id}")
async def download_client_graphs(client_id: str, request: Request):
    st = request.app.state.server_state
    manifest = load_dataset_manifest(st.staged_dir)
    if manifest is None:
        raise HTTPException(
            status_code=404,
            detail="Staged graphs not prepared. Run `socctl prepare-data` first.",
        )
    c_meta = manifest.get("clients", {}).get(client_id)
    if not c_meta:
        raise HTTPException(status_code=404, detail=f"No staged graph package for {client_id}")
    path = Path(c_meta["graph_file"])
    if not path.exists() and c_meta.get("filename"):
        path = Path(st.staged_dir) / str(c_meta["filename"])
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Staged graph file missing: {path}")
    return FileResponse(
        str(path),
        media_type="application/octet-stream",
        filename=path.name,
    )
