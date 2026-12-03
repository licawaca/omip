"""FastAPI 应用构造、精确 CORS 白名单、Token 鉴权与工作台内存状态。"""

from __future__ import annotations

import hashlib
import hmac
import mimetypes
import os
import pathlib
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from ..config import (
    APP_NAME,
    APP_VERSION,
    OUTPUT_DIR,
    ensure_dirs,
    mask_secret,
)
from ..core.midi_project import MidiProject
from ..core.model_manager import ModelManager, default_model_manager
from ..core.postprocess import PostprocessParams
from ..core.separation import Stem
from ..core.task_runner import TaskRunner
from ..logging_setup import get_logger

log = get_logger("server")

ALLOWED_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://tauri.localhost",
    "https://tauri.localhost",
)


@dataclass
class SongEntry:
    id: str
    path: pathlib.Path
    name: str
    duration: float = 0.0
    sample_rate: int = 44100
    channels: int = 2
    media_id: str = ""
    bpm_detected: float | None = None
    bpm_confidence: float = 0.0
    bpm_alternatives: list[float] = field(default_factory=list)
    bpm_user: float | None = None
    stems: list[Stem] = field(default_factory=list)
    sep_model: str = ""
    raw_project: MidiProject | None = None
    processed_project: MidiProject | None = None
    raw_midi_path: pathlib.Path | None = None
    processed_midi_path: pathlib.Path | None = None
    rendered_wav_path: pathlib.Path | None = None
    rendered_media_id: str = ""
    postprocess_params: PostprocessParams = field(default_factory=PostprocessParams)
    transcribe_engine: str = ""
    transcribe_source: str = "original"
    status: str = "imported"

    def to_summary(self, state: "ServerState") -> dict[str, Any]:
        return {
            "id": self.id,
            "path": str(self.path),
            "name": self.name,
            "duration": self.duration,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "media_url": state.sign_media_url(self.media_id) if self.media_id else "",
            "bpm_detected": self.bpm_detected,
            "bpm_confidence": self.bpm_confidence,
            "bpm_alternatives": list(self.bpm_alternatives),
            "bpm_user": self.bpm_user,
            "sep_model": self.sep_model,
            "stems": [
                {
                    "key": s.key,
                    "name": s.name,
                    "path": str(s.path),
                    "duration": s.duration,
                    "sample_rate": s.sample_rate,
                    "channels": s.channels,
                    "peak_rms": s.peak_rms,
                    "media_url": state.sign_media_url(state.register_media(s.path)),
                }
                for s in self.stems
            ],
            "has_midi": self.processed_project is not None or self.raw_project is not None,
            "note_count": (
                self.processed_project.note_count
                if self.processed_project is not None
                else (self.raw_project.note_count if self.raw_project is not None else 0)
            ),
            "rendered_url": state.sign_media_url(self.rendered_media_id) if self.rendered_media_id else "",
            "transcribe_engine": self.transcribe_engine,
            "transcribe_source": self.transcribe_source,
            "status": self.status,
        }


class ServerState:
    """线程安全的服务器运行时状态（歌曲、媒体路径、TaskRunner、模型管理器）。"""

    def __init__(
        self,
        *,
        token: str | None = None,
        task_runner: TaskRunner | None = None,
        model_manager: ModelManager | None = None,
        shutdown_cb: Callable[[], None] | None = None,
    ) -> None:
        self.token = (token or secrets.token_urlsafe(32)).strip()
        self.media_hmac_secret = secrets.token_bytes(32)
        self.mm = model_manager or default_model_manager()
        self.runner = task_runner or TaskRunner(self.mm)
        self.shutdown_cb = shutdown_cb
        self._lock = threading.RLock()
        self.songs: dict[str, SongEntry] = {}
        self.song_order: list[str] = []
        self._media_paths: dict[str, pathlib.Path] = {}
        self._path_to_media: dict[str, str] = {}
        self._media_versions: dict[str, int] = {}
        self._media_signed_cache: dict[tuple[str, int, int], tuple[int, str]] = {}
        self.prepared_update_installer: pathlib.Path | None = None
        self.latest_update_info: Any = None

    def verify_token(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate.strip(), self.token)

    def register_media(self, path: pathlib.Path, *, bump_version: bool = False) -> str:
        resolved = str(pathlib.Path(path).resolve())
        with self._lock:
            existing = self._path_to_media.get(resolved)
            if existing:
                if bump_version:
                    self._media_versions[existing] = self._media_versions.get(existing, 1) + 1
                return existing
            mid = uuid.uuid4().hex[:16]
            self._media_paths[mid] = pathlib.Path(resolved)
            self._path_to_media[resolved] = mid
            self._media_versions[mid] = 1
            return mid

    def resolve_media(self, media_id: str) -> pathlib.Path | None:
        with self._lock:
            return self._media_paths.get(media_id)

    def sign_media_url(self, media_id: str, ttl_seconds: int = 43200) -> str:
        if not media_id:
            return ""
        ttl = max(1, int(ttl_seconds))
        refresh_margin = max(1, min(1800, ttl // 4))
        now = int(time.time())
        with self._lock:
            ver = self._media_versions.get(media_id, 1)
            cache_key = (media_id, ver, ttl)
            cached = self._media_signed_cache.get(cache_key)
            if cached is not None:
                cached_exp, cached_url = cached
                if cached_exp - now > refresh_margin:
                    return cached_url
            exp = now + ttl
            msg = f"{media_id}:{exp}".encode("ascii")
            sig = hmac.new(self.media_hmac_secret, msg, hashlib.sha256).hexdigest()[:32]
            url = f"/api/media/{media_id}?exp={exp}&sig={sig}&v={ver}"
            self._media_signed_cache[cache_key] = (exp, url)
            return url

    def verify_media_sig(self, media_id: str, exp: int | None, sig: str | None) -> bool:
        if exp is None or not sig:
            return False
        if int(exp) < int(time.time()):
            return False
        msg = f"{media_id}:{int(exp)}".encode("ascii")
        expected = hmac.new(self.media_hmac_secret, msg, hashlib.sha256).hexdigest()[:32]
        return hmac.compare_digest(sig.strip(), expected)


def _extract_token(
    authorization: str | None = Header(default=None),
    x_omip_token: str | None = Header(default=None),
) -> str | None:
    if x_omip_token:
        return x_omip_token
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def require_auth(state: ServerState):
    def _dep(
        authorization: str | None = Header(default=None),
        x_omip_token: str | None = Header(default=None),
    ) -> None:
        tok = _extract_token(authorization, x_omip_token)
        if not state.verify_token(tok):
            raise HTTPException(status_code=401, detail="未授权访问：缺少或无效的会话 Token")

    return _dep


MAX_OPEN_RANGE_CHUNK = 2 * 1024 * 1024


def _parse_range_header(
    range_header: str,
    file_size: int,
    *,
    cap_open_end: int | None = MAX_OPEN_RANGE_CHUNK,
) -> tuple[int, int]:
    """解析 HTTP Range 请求头（``bytes=start-end`` / ``bytes=start-`` / ``bytes=-suffix``）。"""
    spec = range_header.strip()
    if not spec.lower().startswith("bytes="):
        raise ValueError("仅支持 bytes Range")
    part = spec[6:].split(",", 1)[0].strip()
    if "-" not in part:
        raise ValueError("Range 格式无效")
    start_s, end_s = part.split("-", 1)
    if start_s == "":
        suffix = int(end_s)
        if suffix <= 0:
            raise ValueError("Range 后缀长度无效")
        start = max(0, file_size - suffix)
        end = max(0, file_size - 1)
    else:
        start = int(start_s)
        if end_s:
            end = int(end_s)
        elif cap_open_end is not None and cap_open_end > 0:
            end = min(max(0, file_size - 1), start + int(cap_open_end) - 1)
        else:
            end = max(0, file_size - 1)
    if start < 0 or start >= file_size or end < start:
        raise IndexError("Range 越界")
    end = min(end, file_size - 1)
    return start, end


def _iter_file_range(path: pathlib.Path, start: int, end: int, chunk_size: int = 65536):
    remaining = end - start + 1
    with path.open("rb") as fh:
        fh.seek(start)
        while remaining > 0:
            chunk = fh.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def create_app(
    *,
    token: str | None = None,
    task_runner: TaskRunner | None = None,
    model_manager: ModelManager | None = None,
    shutdown_cb: Callable[[], None] | None = None,
) -> FastAPI:
    ensure_dirs()
    state = ServerState(
        token=token,
        task_runner=task_runner,
        model_manager=model_manager,
        shutdown_cb=shutdown_cb,
    )

    app = FastAPI(title=APP_NAME, version=APP_VERSION, docs_url=None, redoc_url=None)
    app.state.omip = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_CORS_ORIGINS),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Omip-Token", "Range"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    @app.exception_handler(Exception)
    async def _safe_exc_handler(_req: Request, exc: Exception) -> JSONResponse:
        log.error("后端接口异常：%s", mask_secret(str(exc)), exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": mask_secret(f"{type(exc).__name__}: {exc}")},
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "app": APP_NAME, "version": APP_VERSION}

    @app.get("/api/media/{media_id}")
    def stream_media(
        media_id: str,
        request: Request,
        exp: int | None = Query(default=None),
        sig: str | None = Query(default=None),
        authorization: str | None = Header(default=None),
        x_omip_token: str | None = Header(default=None),
    ):
        tok = _extract_token(authorization, x_omip_token)
        if not (state.verify_token(tok) or state.verify_media_sig(media_id, exp, sig)):
            raise HTTPException(status_code=401, detail="媒体访问未授权")

        path = state.resolve_media(media_id)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="媒体文件不存在")

        file_size = path.stat().st_size
        mime, _ = mimetypes.guess_type(str(path))
        media_type = mime or "application/octet-stream"
        range_hdr = request.headers.get("range")
        if range_hdr and file_size > 0:
            try:
                start, end = _parse_range_header(range_hdr, file_size)
            except ValueError as exc:
                raise HTTPException(status_code=416, detail=str(exc)) from exc
            except IndexError as exc:
                return JSONResponse(
                    status_code=416,
                    headers={"Content-Range": f"bytes */{file_size}"},
                    content={"detail": str(exc)},
                )
            length = end - start + 1
            headers = {
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
                "Cache-Control": "private, max-age=3600",
            }
            return StreamingResponse(
                _iter_file_range(path, start, end),
                status_code=206,
                media_type=media_type,
                headers=headers,
            )

        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
            "Cache-Control": "private, max-age=3600",
        }
        return StreamingResponse(
            _iter_file_range(path, 0, max(0, file_size - 1)) if file_size > 0 else iter(()),
            status_code=200,
            media_type=media_type,
            headers=headers,
        )

    from .routes import register_routes  # noqa: PLC0415
    from .ws import register_ws  # noqa: PLC0415

    register_routes(app, state)
    register_ws(app, state)

    if os.environ.get("OMIP_NO_PREWARM") != "1":
        from ..core.playback import prewarm_default_soundfont  # noqa: PLC0415

        threading.Thread(
            target=prewarm_default_soundfont,
            name="omip-sf-prewarm",
            daemon=True,
        ).start()
    return app
