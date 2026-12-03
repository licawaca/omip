"""omip 本地 FastAPI + WebSocket AI 后端服务。"""

from __future__ import annotations

from .app import ServerState, create_app

__all__ = ["ServerState", "create_app"]
