"""TNver5 Cloud Monitoring Server (:8000 FastAPI + :8080 Flower gRPC + PostgreSQL 16).

The Cloud investigates & labels incidents only; all model training runs on the Edge Clients.

Hosts 7 Microservice-Style Console Pages:
  - /fleet      (Read-Only: 3-Domain Fleet Health, Gateway Telemetry & Live Alerts)
  - /xai        (Read-Only: Multi-Domain XAI Subgraph Viewer)
  - /privacy    (Read-Only: Cross-Domain Privacy Boundary & Subgraph-Only Audit)
  - /incidents  (Read-Only: Incident RCA, Feature Z-Scores & MITRE ATT&CK Matches)
  - /retrain    (Interactive: Investigate incident RCA/XAI/MITRE -> Label -> Edge Clients self-train -> auto rollout -> Recover)
  - /fl         (Read-Only: Flower gRPC :8080, FedAvg Rounds & Model Lineage)
  - /benchmark  (Read-Only: M10 XAI Fidelity/Sparsity/HitRate & Edge-vs-Cloud Latency)
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from server.routers import (
    benchmark,
    cli_api,
    fl,
    fleet,
    incidents,
    privacy,
    provisioning,
    retrain,
    xai,
)
from server.state import ServerState
from shared.config import FLOWER_HOST, FLOWER_PORT, SERVER_HOST, SERVER_PORT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("tnver5.server")

SERVER_STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_server_app(state: Optional[ServerState] = None) -> FastAPI:
    srv_state = state or ServerState()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        srv_state.start(loop)
        logger.info(
            "TNver5 Cloud Server started | DB=%s | Flower gRPC=%s:%d",
            srv_state.db.backend_name,
            srv_state.flower.host,
            srv_state.flower.port,
        )
        try:
            yield
        finally:
            srv_state.stop()

    app = FastAPI(
        title="TNver5 Cloud Monitoring & Labeling Server (M10 Federated GAT + Graph XAI)",
        lifespan=lifespan,
    )
    app.state.server_state = srv_state

    @app.middleware("http")
    async def disable_static_cache(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/") or request.url.path in (
            "/fleet",
            "/xai",
            "/privacy",
            "/incidents",
            "/retrain",
            "/fl",
            "/benchmark",
        ):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

    # Register all 9 modular microservice-style routers
    app.include_router(fleet.router)
    app.include_router(xai.router)
    app.include_router(privacy.router)
    app.include_router(incidents.router)
    app.include_router(retrain.router)
    app.include_router(fl.router)
    app.include_router(benchmark.router)
    app.include_router(provisioning.router)
    app.include_router(cli_api.router)

    if SERVER_STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(SERVER_STATIC_DIR)), name="static")

    # Shared overview API
    @app.get("/api/dashboard/state")
    async def dashboard_overview():
        return srv_state.get_overview_state()

    # 7 Microservice Console HTML Routes
    @app.get("/")
    async def root_redirect():
        return RedirectResponse(url="/fleet")

    def _serve_page(filename: str):
        p = SERVER_STATIC_DIR / filename
        if p.exists():
            return FileResponse(str(p))
        return {"page": filename, "status": "static_not_built_yet"}

    @app.get("/fleet")
    async def page_fleet():
        return _serve_page("fleet.html")

    @app.get("/xai")
    async def page_xai():
        return _serve_page("xai.html")

    @app.get("/privacy")
    async def page_privacy():
        return _serve_page("privacy.html")

    @app.get("/incidents")
    async def page_incidents():
        return _serve_page("incidents.html")

    @app.get("/retrain")
    async def page_retrain():
        return _serve_page("retrain.html")

    @app.get("/fl")
    async def page_fl():
        return _serve_page("fl.html")

    @app.get("/benchmark")
    async def page_benchmark():
        return _serve_page("benchmark.html")

    # WebSocket 1: Read-Only Dashboard telemetry stream
    @app.websocket("/ws/dashboard")
    async def ws_dashboard(ws: WebSocket):
        await srv_state.ws.connect_dashboard(ws)
        try:
            await ws.send_text(
                json.dumps({"type": "overview", "data": srv_state.get_overview_state()}, default=str)
            )
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            srv_state.ws.disconnect_dashboard(ws)

    # WebSocket 2: Edge Client Management Control Channel
    @app.websocket("/ws/client/{client_id}")
    async def ws_edge_client(client_id: str, ws: WebSocket):
        await srv_state.ws.connect_edge(client_id, ws)
        logger.info("Edge client %s connected to management WS", client_id)
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                srv_state.ws.handle_edge_reply(msg)
        except WebSocketDisconnect:
            pass
        finally:
            srv_state.ws.disconnect_edge(client_id, ws)
            logger.info("Edge client %s disconnected from management WS", client_id)

    return app


def main() -> None:
    app = create_server_app()
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, log_level="info")


if __name__ == "__main__":
    main()
