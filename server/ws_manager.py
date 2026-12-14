"""WebSocket Hub separating Read-Only Dashboard broadcasts from Edge Client control channels."""
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Dict, List, Optional, Set

from fastapi import WebSocket


class WebSocketManager:
    """Manages /ws/dashboard (Read-Only telemetry) and /ws/client/{client_id} (RPC management)."""

    def __init__(self) -> None:
        self.dashboard_sockets: Set[WebSocket] = set()
        self.edge_sockets: Dict[str, WebSocket] = {}
        self._pending_rpc: Dict[str, asyncio.Future] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect_dashboard(self, ws: WebSocket) -> None:
        await ws.accept()
        self.dashboard_sockets.add(ws)

    def disconnect_dashboard(self, ws: WebSocket) -> None:
        self.dashboard_sockets.discard(ws)

    async def broadcast_dashboard(self, event_type: str, data: Any) -> None:
        if not self.dashboard_sockets:
            return
        payload = json.dumps({"type": event_type, "data": data}, default=str)
        dead: List[WebSocket] = []
        for ws in list(self.dashboard_sockets):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.dashboard_sockets.discard(ws)

    def broadcast_from_thread(self, event_type: str, data: Any) -> None:
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self.broadcast_dashboard(event_type, data), self._loop
            )

    async def connect_edge(self, client_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self.edge_sockets[client_id] = ws

    def disconnect_edge(self, client_id: str, ws: WebSocket) -> None:
        if self.edge_sockets.get(client_id) is ws:
            self.edge_sockets.pop(client_id, None)

    def handle_edge_reply(self, message: Dict[str, Any]) -> None:
        req_id = message.get("req_id")
        if req_id and req_id in self._pending_rpc:
            fut = self._pending_rpc.pop(req_id)
            if not fut.done():
                fut.set_result(message)

    def is_edge_connected(self, client_id: str) -> bool:
        return client_id in self.edge_sockets

    async def send_edge_command(
        self,
        client_id: str,
        command: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: float = 45.0,
    ) -> Dict[str, Any]:
        ws = self.edge_sockets.get(client_id)
        if ws is None:
            raise RuntimeError(f"Edge client {client_id} is not connected to Server WS.")

        req_id = uuid.uuid4().hex[:12]
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending_rpc[req_id] = fut

        msg = {"req_id": req_id, "command": command}
        if params:
            msg.update(params)

        try:
            await ws.send_text(json.dumps(msg, default=str))
            reply = await asyncio.wait_for(fut, timeout=timeout)
            if not reply.get("ok", False):
                raise RuntimeError(reply.get("error", f"Command {command} failed on {client_id}"))
            return reply.get("data", {})
        except Exception:
            self._pending_rpc.pop(req_id, None)
            raise
