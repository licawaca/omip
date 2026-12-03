"""WebSocket ``/ws`` 首帧 Token 鉴权与实时任务事件广播。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from ..config import mask_secret
from ..logging_setup import get_logger
from .app import ServerState

log = get_logger("server.ws")


def register_ws(app: FastAPI, state: ServerState) -> None:
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        # 严格禁止依赖 URL Query 明文 Token：统一要求连接后首帧 JSON 鉴权
        await websocket.accept()
        try:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
            msg = json.loads(raw)
        except Exception:
            await websocket.close(code=4001, reason="auth timeout or invalid payload")
            return

        if (
            not isinstance(msg, dict)
            or msg.get("type") != "auth"
            or not state.verify_token(str(msg.get("token") or ""))
        ):
            await websocket.close(code=4001, reason="unauthorized")
            return

        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=512)

        def _enqueue_payload(payload: dict[str, Any]) -> None:
            if out_q.full():
                try:
                    out_q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                out_q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

        def _on_event(payload: dict[str, Any]) -> None:
            try:
                loop.call_soon_threadsafe(_enqueue_payload, payload)
            except RuntimeError:
                pass

        unsub = state.runner.subscribe(_on_event)
        try:
            # 推送认证成功与当前任务队列快照
            await websocket.send_json({
                "type": "auth_ok",
                "tasks": [t.to_dict() for t in state.runner.list_tasks()],
            })

            async def _sender() -> None:
                while True:
                    ev = await out_q.get()
                    await websocket.send_json(ev)

            async def _receiver() -> None:
                while True:
                    txt = await websocket.receive_text()
                    if txt.strip() == "ping":
                        _enqueue_payload({"type": "pong"})

            sender_task = asyncio.create_task(_sender())
            receiver_task = asyncio.create_task(_receiver())
            done, pending = await asyncio.wait(
                {sender_task, receiver_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            for d in done:
                exc = d.exception()
                if exc and not isinstance(exc, WebSocketDisconnect):
                    log.debug("WS 协程结束：%s", mask_secret(str(exc)))
        except WebSocketDisconnect:
            pass
        finally:
            unsub()
