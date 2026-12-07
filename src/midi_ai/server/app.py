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
from typing import Any, Callable, Iterable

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
from .session_store import default_session_path, restore_session, save_session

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
    sep_dereverb: bool = False
    dereverb_wav_path: pathlib.Path | None = None
    raw_project: MidiProject | None = None
    processed_project: MidiProject | None = None
    edited_project: MidiProject | None = None
    raw_midi_path: pathlib.Path | None = None
    processed_midi_path: pathlib.Path | None = None
    edited_midi_path: pathlib.Path | None = None
    has_manual_edits: bool = False
    is_midi_only: bool = False
    deleted: bool = False
    rendered_wav_path: pathlib.Path | None = None
    rendered_media_id: str = ""
    rendered_wav_by_mode: dict[str, pathlib.Path] = field(default_factory=dict)
    rendered_media_by_mode: dict[str, str] = field(default_factory=dict)
    _pending_stale_wavs: list[pathlib.Path] = field(default_factory=list)
    midi_revision: int = 0
    rendered_sf_sig: str = ""
    backing_wav_path: pathlib.Path | None = None
    backing_media_id: str = ""
    hand_render_mode: str = "both"
    spectrogram_cache: dict[str, Any] | None = None
    radar_cache: dict[str, Any] | None = None
    postprocess_params: PostprocessParams = field(default_factory=PostprocessParams)
    transcribe_engine: str = ""
    transcribe_source: str = "original"
    status: str = "imported"

    @property
    def active_project(self) -> MidiProject | None:
        if self.has_manual_edits and self.edited_project is not None:
            return self.edited_project
        return self.processed_project or self.raw_project

    def all_rendered_wav_paths(self) -> list[pathlib.Path]:
        seen: set[str] = set()
        out: list[pathlib.Path] = []
        for cand in [self.rendered_wav_path, *self.rendered_wav_by_mode.values(), *self._pending_stale_wavs]:
            if cand is None:
                continue
            key = str(cand)
            if key not in seen:
                seen.add(key)
                out.append(cand)
        return out

    def invalidate_hand_renders(
        self,
        bump_revision: bool = True,
        *,
        defer_unlink: bool = False,
    ) -> list[pathlib.Path]:
        stale = self.all_rendered_wav_paths()
        self.rendered_wav_by_mode.clear()
        self.rendered_media_by_mode.clear()
        self.rendered_sf_sig = ""
        if bump_revision:
            self.midi_revision += 1
        if defer_unlink:
            self._pending_stale_wavs = list(stale)
            return []
        self._pending_stale_wavs.clear()
        self.rendered_wav_path = None
        self.rendered_media_id = ""
        return stale

    def set_mode_render(
        self,
        mode: str,
        wav_path: pathlib.Path,
        media_id: str,
        sf_sig: str = "",
    ) -> list[pathlib.Path]:
        norm_mode = mode if mode in ("both", "right", "left") else "both"
        to_clean: list[pathlib.Path] = []
        prev = self.rendered_wav_by_mode.get(norm_mode)
        if prev is None and self.hand_render_mode == norm_mode:
            prev = self.rendered_wav_path
        if prev is not None and prev != wav_path:
            to_clean.append(prev)
        for p in self._pending_stale_wavs:
            if p != wav_path and p not in to_clean and p not in self.rendered_wav_by_mode.values():
                to_clean.append(p)
        self._pending_stale_wavs.clear()
        self.rendered_wav_by_mode[norm_mode] = wav_path
        self.rendered_media_by_mode[norm_mode] = media_id
        self.rendered_wav_path = wav_path
        self.rendered_media_id = media_id
        self.hand_render_mode = norm_mode
        if sf_sig:
            self.rendered_sf_sig = sf_sig
        return to_clean

    def to_summary(self, state: "ServerState") -> dict[str, Any]:
        proj = self.active_project
        has_piano_stem = any(s.key.lower() == "piano" for s in self.stems) and len(self.stems) > 1
        has_hand_split = bool(
            proj is not None
            and any(n.hand in ("L", "R") for tr in proj.tracks if not tr.is_drum for n in tr.notes)
        )
        first_ts = (
            proj.time_signatures[0]
            if (proj is not None and getattr(proj, "time_signatures", None))
            else None
        )
        ts_str = f"{first_ts.numerator}/{first_ts.denominator}" if first_ts else "4/4"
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
            "sep_dereverb": bool(self.sep_dereverb),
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
            "has_midi": proj is not None,
            "note_count": proj.note_count if proj is not None else 0,
            "has_manual_edits": self.has_manual_edits,
            "is_midi_only": self.is_midi_only,
            "rendered_url": state.sign_media_url(self.rendered_media_id) if self.rendered_media_id else "",
            "backing_url": state.sign_media_url(self.backing_media_id) if self.backing_media_id else "",
            "has_piano_stem": has_piano_stem,
            "hand_render_mode": self.hand_render_mode,
            "has_hand_split": has_hand_split,
            "chord_count": len(getattr(proj, "chords", []) or []) if proj is not None else 0,
            "time_signature": ts_str,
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
        persist_session: bool = False,
        session_path: pathlib.Path | None = None,
    ) -> None:
        self.token = (token or secrets.token_urlsafe(32)).strip()
        self.media_hmac_secret = secrets.token_bytes(32)
        self.mm = model_manager or default_model_manager()
        self.runner = task_runner or TaskRunner(self.mm)
        self.shutdown_cb = shutdown_cb
        self.persist_session = bool(persist_session)
        self.session_path = pathlib.Path(session_path) if session_path else default_session_path()
        self._lock = threading.RLock()
        self.songs: dict[str, SongEntry] = {}
        self.song_order: list[str] = []
        self._media_paths: dict[str, pathlib.Path] = {}
        self._path_to_media: dict[str, str] = {}
        self._media_versions: dict[str, int] = {}
        self._media_signed_cache: dict[tuple[str, int, int], tuple[int, str]] = {}
        self.prepared_update_installer: pathlib.Path | None = None
        self.latest_update_info: Any = None

    def save_session(self) -> None:
        if self.persist_session:
            save_session(self, self.session_path)

    def restore_session(self) -> int:
        if not self.persist_session:
            return 0
        return restore_session(self, self.session_path)

    def unregister_media_paths(self, paths: Iterable[pathlib.Path | None]) -> None:
        targets: list[str] = []
        for p in paths:
            if p is None:
                continue
            try:
                targets.append(str(pathlib.Path(p).resolve()))
            except OSError:
                continue
        if not targets:
            return
        with self._lock:
            still_referenced: set[str] = set()
            for entry in self.songs.values():
                if entry.deleted:
                    continue
                for candidate in (
                    entry.path,
                    entry.rendered_wav_path,
                    entry.backing_wav_path,
                    *(st.path for st in entry.stems),
                ):
                    if candidate is None:
                        continue
                    try:
                        still_referenced.add(str(pathlib.Path(candidate).resolve()))
                    except OSError:
                        pass
            for resolved in targets:
                if resolved in still_referenced:
                    continue
                mid = self._path_to_media.pop(resolved, None)
                if mid:
                    self._media_paths.pop(mid, None)
                    self._media_versions.pop(mid, None)
                    stale_keys = [k for k in self._media_signed_cache if k[0] == mid]
                    for k in stale_keys:
                        self._media_signed_cache.pop(k, None)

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
    persist_session: bool = False,
    session_path: pathlib.Path | None = None,
) -> FastAPI:
    ensure_dirs()
    state = ServerState(
        token=token,
        task_runner=task_runner,
        model_manager=model_manager,
        shutdown_cb=shutdown_cb,
        persist_session=persist_session,
        session_path=session_path,
    )
    if persist_session:
        state.restore_session()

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
    async def _safe_exc_handler(req: Request, exc: Exception) -> JSONResponse:
        log.error("后端接口异常：%s", mask_secret(str(exc)), exc_info=True)
        resp = JSONResponse(
            status_code=500,
            content={"detail": mask_secret(f"{type(exc).__name__}: {exc}")},
        )
        # 未捕获异常由 ServerErrorMiddleware 处理，位置在 CORSMiddleware 之外，
        # 不会自动带上跨域头；缺了它 WebView 侧 fetch 只会看到 "Failed to fetch"
        # 而看不到真实 detail，这里手动补齐允许来源的 CORS 响应头。
        origin = (req.headers.get("origin") or "").strip()
        if origin and origin in ALLOWED_CORS_ORIGINS:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Credentials"] = "true"
            resp.headers["Access-Control-Expose-Headers"] = "Content-Range, Accept-Ranges, Content-Length"
            resp.headers["Vary"] = "Origin"
        return resp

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
