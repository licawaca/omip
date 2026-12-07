"""FastAPI 全量 REST 路由（工作台、分离、转写、后处理、渲染、导出、模型中心、设置、更新器）。"""

from __future__ import annotations

import copy
import gc
import os
import pathlib
import platform
import shutil
import tempfile
import threading
import time
import uuid
import wave
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from ..config import (
    APP_VERSION,
    DEFAULT_SOUNDFONT,
    MODEL_DOWNLOAD_SOURCES,
    MODEL_MIN_TIER,
    MODEL_QUALITY_TIERS,
    MODEL_WEIGHT_RELATIVE,
    SEPARATION_MODEL_SHORT_LABELS,
    SEPARATION_MODELS,
    _resolve_model_key,
    auto_check_update_enabled,
    default_advanced_transcribe_params,
    default_device_pref,
    default_language,
    default_separation_model,
    default_transcription_engine,
    delete_hf_token,
    disable_animations_enabled,
    find_model_weight,
    highlight_repaired_notes_enabled,
    load_app_settings,
    mask_secret,
    model_partial_bytes,
    model_required_files,
    model_root_dir,
    model_total_size,
    resolve_soundfont,
    save_hf_token,
    set_advanced_transcribe_params,
    set_auto_check_update,
    set_default_device_pref,
    set_default_language,
    set_default_separation_model,
    set_default_transcription_engine,
    set_disable_animations,
    set_highlight_repaired_notes,
    set_model_root_dir,
    set_update_source_url,
    set_user_output_dir,
    update_app_settings,
    update_source_url,
    user_output_dir,
)
from ..core.audio import _resolve_ffmpeg, decode_float, probe_audio, waveform_peaks
from ..core.audio_advisor import build_song_recommendation, diagnose_audio_for_recommendation
from ..core.beat_and_chords import analyze_musical_structure
from ..core.bpm import detect_bpm
from ..core.cache import clean_cache, format_size, scan_cache
from ..core.eta_estimator import (
    estimate_duration_range,
    get_device_bucket,
    load_eta_calibration,
    record_eta_sample,
)
from ..core.ffmpeg_installer import ffmpeg_status, install_ffmpeg_lgpl
from ..core.gpu import (
    detect_legacy_amd_gpu,
    empty_cache,
    gpu_stats,
    hardware_tier_summary,
    probe_vulkan_available,
    recommend_vram_tier,
    recommended_bundle,
    system_memory_info,
)
from ..core.hand_separation import filter_project_by_hand
from ..core.midi_project import (
    ChordEvent,
    MidiControlChange,
    MidiNote,
    MidiProject,
    MidiTrack,
    TempoEvent,
    TimeSignatureEvent,
    export_midi,
)
from ..core.model_download import download_model
from ..core.musicxml_export import build_musicxml, export_musicxml
from ..core.piano_engines.ensemble_pro import ensemble_ultra_status
from ..core.piano_engines.muscriptor_engine import (
    DEFAULT_INSTRUMENTS as MUSCRIPTOR_DEFAULT_INSTRUMENTS,
    _is_muscriptor_package_installed,
    get_muscriptor_instrument_options,
    get_muscriptor_status,
    install_muscriptor_runtime,
    test_muscriptor_connectivity,
)
from ..core.piano_engines.muscriptor_gguf_engine import (
    MuScriptorGgufTranscriber,
    clear_song_gguf_checkpoints,
    get_muscriptor_gguf_status,
)
from ..core.pitch_radar import analyze_pitch_radar, compute_piano_spectrogram
from ..core.playable_arrange import PlayableArrangeParams, arrange_playable, preset_params
from ..core.playback import MIDI_RENDER_VERSION, MidiRenderer, validate_soundfont
from ..core.postprocess import PostprocessParams, parse_quantize_grid, process_project
from ..core.separation import (
    allowed_transcribe_sources,
    analyze_stems_for_piano,
    dereverb_audio,
    mix_stems_to_wav,
    recommended_transcribe_source,
    separate_audio,
    stem_model_note,
)
from ..core.task_runner import TaskConflict
from ..core.transcription import TranscribeParams, available_transcribers, get_transcriber
from ..core.updater import (
    UpdaterError,
    check_for_updates,
    download_and_verify_update,
    is_dev_git_checkout,
)
from ..logging_setup import get_logger
from .app import ServerState, SongEntry, require_auth
from .session_store import save_project_meta

log = get_logger("server.routes")


class ImportSongsReq(BaseModel):
    paths: list[str] = Field(min_length=1)


class BpmReq(BaseModel):
    bpm: float | None = None
    detect: bool = False


class SeparateReq(BaseModel):
    model_key: str | None = None
    device: str = "auto"
    dereverb: bool = False
    low_vram_safe: bool = False


class TranscribeReq(BaseModel):
    engine: str = "ensemble_pro"
    source: str = "original"
    device: str = "auto"
    segment_hop: float = 8.0
    muscriptor_instruments: list[str] | None = Field(default_factory=lambda: ["acoustic_piano"])
    gguf_variant: str = "medium"
    gguf_resume: bool = True
    dereverb: bool = False
    low_vram_safe: bool = False


class BatchProcessReq(BaseModel):
    song_ids: list[str] = Field(min_length=1)
    mode: str = "separate_and_transcribe"  # "separate" | "transcribe" | "separate_and_transcribe"
    sep_model: str | None = None
    engine: str = "ensemble_pro"
    source: str = "auto"
    device: str = "auto"
    muscriptor_instruments: list[str] | None = Field(default_factory=lambda: ["acoustic_piano"])
    gguf_variant: str = "medium"
    gguf_resume: bool = True
    dereverb: bool = False
    run_musical_analysis: bool = False
    overwrite_manual_edits: bool = False
    low_vram_safe: bool = False
    auto_per_song: bool = False


class PostprocessReq(BaseModel):
    remove_short: bool = True
    min_note_duration: float = 0.010
    merge_overlaps: bool = True
    merge_gap: float = 0.0
    normalize_velocity: bool = True
    target_velocity: int = 96
    velocity_floor: int = 16
    quantize: bool = False
    quantize_grid: float | str = "1/16"
    min_pitch: int = 0
    max_pitch: int = 127
    prune_ghost_tracks: bool = True
    base: str = "raw"


class MidiNoteInput(BaseModel):
    start: float
    end: float
    pitch: int
    velocity: int = 80
    votes: int = 0
    confidence: float = 1.0
    hand: str = ""
    finger: int = 0


class MidiCCInput(BaseModel):
    time: float
    number: int
    value: int


class MidiTrackInput(BaseModel):
    name: str = "Track 1"
    program: int = 0
    is_drum: bool = False
    source: str = ""
    color: str = "#5b9dff"
    notes: list[MidiNoteInput] = Field(default_factory=list)
    control_changes: list[MidiCCInput] = Field(default_factory=list)


class UpdateMidiReq(BaseModel):
    tempo: float | None = None
    ticks_per_beat: int | None = None
    tracks: list[MidiTrackInput]
    render: bool = True


class TranscribeRegionReq(BaseModel):
    start_sec: float
    end_sec: float
    engine: str = "ensemble_pro"
    source: str = "auto"
    device: str = "auto"
    pad_sec: float = 1.5
    track_index: int = 0
    low_vram_safe: bool = False


class RenderReq(BaseModel):
    soundfont: str | None = None
    hand_mode: str = "both"
    force: bool = False


class ExportMidiReq(BaseModel):
    out_path: str
    merged: bool = False
    split_hands_tracks: bool = False


class AnalyzeMusicalReq(BaseModel):
    use_beat_this: bool = True
    device: str = "auto"
    split_bias: float = 0.0
    max_hand_span: int = 12


class PracticeBackingReq(BaseModel):
    exclude_stems: list[str] = Field(default_factory=lambda: ["piano"])


class PlayableArrangeReq(BaseModel):
    preset: str = "comfort_88"
    min_pitch: int | None = None
    max_pitch: int | None = None
    max_hand_span: int | None = None
    max_polyphony_per_hand: int | None = None
    keep_melody_bass_skeleton: bool | None = None
    simplify_trills_ms: float | None = None
    preserve_pedal: bool | None = None
    out_path: str = ""
    split_hands_tracks: bool = False


class ExportMusicXmlReq(BaseModel):
    out_path: str


class ExportStemReq(BaseModel):
    stem_key: str
    out_path: str


class HfTokenReq(BaseModel):
    token: str


class TestMuscriptorReq(BaseModel):
    token: str | None = None
    model_key: str | None = None
    repo_id: str | None = None


class SettingsUpdateReq(BaseModel):
    model_dir: str | None = None
    output_dir: str | None = None
    device: str | None = None
    separation_model: str | None = None
    transcription_engine: str | None = None
    update_source_url: str | None = None
    auto_check_update: bool | None = None
    disable_animations: bool | None = None
    highlight_repaired_notes: bool | None = None
    language: str | None = None
    theme: str | None = None
    soundfont: str | None = None
    advanced_transcribe: dict[str, Any] | None = None


class SoundfontValidateReq(BaseModel):
    path: str = ""


class CacheCleanReq(BaseModel):
    categories: list[str] | None = None


def _detect_cpu_name() -> str:
    """获取简洁的 CPU 型号名称（优先读 Windows 注册表 ProcessorNameString）。"""
    if os.name == "nt":
        try:
            import winreg  # noqa: PLC0415

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                cleaned = " ".join(str(val or "").split())
                if cleaned:
                    return cleaned
        except OSError:
            pass
    return " ".join((platform.processor() or platform.machine() or "CPU").split())


def _get_song(state: ServerState, song_id: str) -> SongEntry:
    with state._lock:
        song = state.songs.get(song_id)
    if song is None:
        raise HTTPException(status_code=404, detail=f"曲目不存在：{song_id}")
    return song


def _serialize_project(proj: MidiProject) -> dict[str, Any]:
    return {
        "name": proj.name,
        "tempo": proj.tempo,
        "ticks_per_beat": proj.ticks_per_beat,
        "duration": proj.duration,
        "note_count": proj.note_count,
        "tempo_map": [
            {"time": round(float(e.time), 4), "bpm": round(float(e.bpm), 2)}
            for e in getattr(proj, "tempo_map", []) or []
        ],
        "time_signatures": [
            {
                "time": round(float(e.time), 4),
                "numerator": int(e.numerator),
                "denominator": int(e.denominator),
            }
            for e in getattr(proj, "time_signatures", []) or []
        ],
        "beats": [round(float(b), 4) for b in getattr(proj, "beats", []) or []],
        "downbeats": [round(float(d), 4) for d in getattr(proj, "downbeats", []) or []],
        "chords": [
            {
                "start": round(float(c.start), 4),
                "end": round(float(c.end), 4),
                "symbol": c.symbol,
                "root": c.root,
                "quality": c.quality,
                "bass": c.bass,
            }
            for c in getattr(proj, "chords", []) or []
        ],
        "tracks": [
            {
                "name": tr.name,
                "program": tr.program,
                "is_drum": tr.is_drum,
                "source": tr.source,
                "color": tr.color,
                "notes": [
                    {
                        "start": n.start,
                        "end": n.end,
                        "pitch": n.pitch,
                        "velocity": n.velocity,
                        "votes": int(getattr(n, "votes", 0)),
                        "confidence": round(float(getattr(n, "confidence", 1.0)), 3),
                        "hand": str(getattr(n, "hand", "") or ""),
                        "finger": int(getattr(n, "finger", 0) or 0),
                    }
                    for n in tr.notes
                ],
                "control_changes": [
                    {
                        "time": cc.time,
                        "number": cc.number,
                        "value": cc.value,
                    }
                    for cc in tr.control_changes
                ],
            }
            for tr in proj.tracks
        ],
    }


def _validate_export_path(raw_path: str, allowed_exts: tuple[str, ...]) -> pathlib.Path:
    """校验导出路径合法性，禁止空路径、NUL 字节、系统受保护目录与非法扩展名。"""
    cleaned = str(raw_path or "").strip()
    if not cleaned or "\x00" in cleaned:
        raise HTTPException(status_code=422, detail="导出路径不能为空或包含非法字符")
    target = pathlib.Path(cleaned).expanduser()
    try:
        resolved = target.resolve()
    except OSError:
        resolved = target
    lower_res = str(resolved).lower()
    if os.name == "nt":
        win_dir = str(os.environ.get("WINDIR", r"C:\Windows")).lower()
        sys_roots = (win_dir, r"c:\windows", r"c:\program files", r"c:\program files (x86)")
        if any(lower_res == r or lower_res.startswith(r + "\\") for r in sys_roots):
            raise HTTPException(status_code=403, detail="禁止向系统受保护目录写出导出文件")
    if allowed_exts:
        suf = resolved.suffix.lower()
        if suf not in allowed_exts:
            raise HTTPException(
                status_code=422,
                detail=f"导出文件扩展名不匹配（要求 {', '.join(allowed_exts)}）",
            )
    return resolved


def _build_arrange_params(req: PlayableArrangeReq) -> PlayableArrangeParams:
    base = preset_params(req.preset)
    return PlayableArrangeParams(
        preset=req.preset,
        min_pitch=base.min_pitch if req.min_pitch is None else int(req.min_pitch),
        max_pitch=base.max_pitch if req.max_pitch is None else int(req.max_pitch),
        max_hand_span=base.max_hand_span if req.max_hand_span is None else int(req.max_hand_span),
        max_polyphony_per_hand=(
            base.max_polyphony_per_hand
            if req.max_polyphony_per_hand is None
            else int(req.max_polyphony_per_hand)
        ),
        keep_melody_bass_skeleton=(
            base.keep_melody_bass_skeleton
            if req.keep_melody_bass_skeleton is None
            else bool(req.keep_melody_bass_skeleton)
        ),
        simplify_trills_ms=(
            base.simplify_trills_ms
            if req.simplify_trills_ms is None
            else float(req.simplify_trills_ms)
        ),
        preserve_pedal=(
            base.preserve_pedal if req.preserve_pedal is None else bool(req.preserve_pedal)
        ),
    )


def register_routes(app: FastAPI, state: ServerState) -> None:
    auth = Depends(require_auth(state))
    download_stops: dict[str, threading.Event] = {}

    @app.get("/api/system/info", dependencies=[auth])
    def system_info() -> dict[str, Any]:
        stats = gpu_stats()
        tier = recommend_vram_tier("auto")
        vulkan_ok = probe_vulkan_available()
        gpu_payload = {
            "available": stats.available,
            "backend": stats.backend,
            "name": stats.name,
            "total_mib": stats.total_mib,
            "used_mib": stats.used_mib,
            "torch_allocated_mib": stats.torch_allocated_mib,
            "torch_reserved_mib": stats.torch_reserved_mib,
            "summary": hardware_tier_summary("auto", info=tier),
            "tier": tier,
            "legacy_amd_gpu": (detect_legacy_amd_gpu() if not stats.available else ""),
            "vulkan_available": vulkan_ok,
        }
        return {
            "version": APP_VERSION,
            "cpu_name": _detect_cpu_name(),
            "ram": system_memory_info(),
            "device_bucket": get_device_bucket(gpu_payload),
            "eta_calibration": load_eta_calibration(),
            "gpu": gpu_payload,
            "bundle": recommended_bundle(tier["tier"]),
            "transcribers": [
                {"key": k, "name": n, "tier": MODEL_QUALITY_TIERS.get(k, "B")}
                for k, n in available_transcribers()
            ],
            "separation_models": [
                {
                    "key": k,
                    "label": lbl,
                    "short_label": SEPARATION_MODEL_SHORT_LABELS.get(k, lbl),
                    "backend": b,
                    "min_tier": mt,
                    "tier": MODEL_QUALITY_TIERS.get(k, "B"),
                }
                for k, lbl, b, mt in SEPARATION_MODELS
            ],
            "muscriptor_instruments": get_muscriptor_instrument_options(),
            "ffmpeg": ffmpeg_status(),
            "muscriptor_gguf": get_muscriptor_gguf_status(),
            "ensemble_ultra": ensemble_ultra_status(),
            "is_dev_git": is_dev_git_checkout(),
        }

    # ── 曲目与工作台 ────────────────────────────────────────────────────────
    def _resolve_song_audio_source(song: SongEntry, requested_source: str = "auto") -> pathlib.Path | None:
        if song.is_midi_only or not song.path.is_file():
            return None
        src_key = requested_source if requested_source and requested_source != "auto" else (song.transcribe_source or "original")
        if src_key == "original" or not song.stems:
            return song.path
        stem_map = {s.key: s for s in song.stems}
        if src_key == "piano+other" and "piano" in stem_map and "other" in stem_map:
            mix_p = user_output_dir() / "stems" / song.id / "_piano_plus_other.wav"
            if mix_p.is_file():
                return mix_p
        if src_key in stem_map and stem_map[src_key].path.is_file():
            return stem_map[src_key].path
        return song.path

    def _soundfont_signature(sf: pathlib.Path | None) -> str:
        if sf is None or not sf.is_file():
            return "default"
        try:
            st = sf.stat()
            return f"{sf.resolve()}::{st.st_size}::{st.st_mtime_ns}"
        except OSError:
            return str(sf)

    def _safe_cleanup_old_preview(old_wav: pathlib.Path | None, new_wav: pathlib.Path | None) -> None:
        if old_wav is None or old_wav == new_wav:
            return
        state.unregister_media_paths([old_wav])
        try:
            old_wav.unlink(missing_ok=True)
        except OSError:
            pass

    def _cleanup_wav_list(paths: list[pathlib.Path], keep: set[pathlib.Path] | None = None) -> None:
        keep_set = {str(p) for p in (keep or set())}
        to_unreg = [p for p in paths if p is not None and str(p) not in keep_set]
        if not to_unreg:
            return
        state.unregister_media_paths(to_unreg)
        for p in to_unreg:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def _submit_preview_render(
        song: SongEntry,
        proj: MidiProject,
        *,
        label_prefix: str = "渲染试听",
        replace_existing: bool = True,
    ) -> dict[str, Any] | None:
        sf = resolve_soundfont(None)
        if sf is None or not sf.is_file():
            return None
        sf_sig = _soundfont_signature(sf)
        with state._lock:
            hand_mode = song.hand_render_mode if song.hand_render_mode in ("both", "right", "left") else "both"
            expected_rev = int(song.midi_revision)
        out_base = user_output_dir()
        wav_out = out_base / f"{song.id}_preview_r{expected_rev}_{MIDI_RENDER_VERSION}_{hand_mode}_{uuid.uuid4().hex[:6]}.wav"
        snapshot = filter_project_by_hand(proj, hand_mode)

        def _render_job(ctx):
            renderer = MidiRenderer(soundfont_path=sf)
            renderer.render_project(
                snapshot,
                wav_out,
                progress_cb=ctx.update_progress,
                cancel_cb=ctx.is_cancelled,
                force=True,
            )
            with state._lock:
                if song.deleted or song.id not in state.songs or int(song.midi_revision) != expected_rev:
                    try:
                        wav_out.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return {"cancelled": True}
                mid = state.register_media(wav_out, bump_version=True)
                to_clean = song.set_mode_render(hand_mode, wav_out, mid, sf_sig)
            _cleanup_wav_list(to_clean, keep={wav_out})
            state.save_session()
            return {
                "song_id": song.id,
                "hand_mode": hand_mode,
                "wav_path": str(wav_out),
                "media_url": state.sign_media_url(mid),
                "stats": renderer.last_render_stats,
            }

        try:
            task = state.runner.submit(
                "render",
                f"{label_prefix}：{song.name}",
                _render_job,
                key=f"{song.id}:render",
                meta={"song_id": song.id, "operation": "render", "hand_mode": hand_mode},
                replace_existing=replace_existing,
            )
            return task.to_dict()
        except TaskConflict:
            return None

    @app.post("/api/songs/import", dependencies=[auth])
    def import_songs(req: ImportSongsReq) -> dict[str, Any]:
        added: list[dict[str, Any]] = []
        skipped: list[str] = []
        errors: list[dict[str, str]] = []
        with state._lock:
            existing_norm = {
                str(s.path.resolve()).lower()
                for s in state.songs.values()
                if not s.deleted
            }
        seen_batch: set[str] = set()

        for raw_p in req.paths:
            p = pathlib.Path(raw_p)
            if not p.is_file():
                errors.append({"path": str(raw_p), "error": "文件不存在或无法读取"})
                continue
            try:
                norm = str(p.resolve()).lower()
            except OSError:
                norm = str(p).lower()
            if norm in existing_norm or norm in seen_batch:
                skipped.append(str(p))
                continue
            seen_batch.add(norm)

            ext = p.suffix.lower()
            if ext in (".mid", ".midi"):
                try:
                    loaded_proj = MidiProject.load(p)
                except Exception as exc:  # noqa: BLE001
                    errors.append({"path": str(p), "error": f"MIDI 解析失败：{exc}"})
                    continue
                sid = uuid.uuid4().hex[:10]
                raw_cp = copy.deepcopy(loaded_proj)
                proc_cp = copy.deepcopy(loaded_proj)
                entry = SongEntry(
                    id=sid,
                    path=p,
                    name=p.stem,
                    duration=max(1.0, float(loaded_proj.duration)),
                    sample_rate=44100,
                    channels=2,
                    media_id="",
                    bpm_detected=round(float(loaded_proj.tempo or 120.0), 1),
                    bpm_confidence=1.0,
                    raw_project=raw_cp,
                    processed_project=proc_cp,
                    raw_midi_path=p,
                    transcribe_engine="imported_midi",
                    transcribe_source="midi",
                    is_midi_only=True,
                    status="transcribed",
                )
                with state._lock:
                    state.songs[sid] = entry
                    state.song_order.append(sid)
                _submit_preview_render(entry, proc_cp, label_prefix="渲染导入 MIDI")
                added.append(entry.to_summary(state))
                continue

            try:
                info = probe_audio(p)
            except Exception as exc:  # noqa: BLE001
                errors.append({"path": str(p), "error": str(exc)})
                continue
            sid = uuid.uuid4().hex[:10]
            mid = state.register_media(p)
            entry = SongEntry(
                id=sid,
                path=p,
                name=p.stem,
                duration=float(info.duration),
                sample_rate=int(info.sample_rate or 44100),
                channels=int(info.channels or 2),
                media_id=mid,
            )
            with state._lock:
                state.songs[sid] = entry
                state.song_order.append(sid)
            added.append(entry.to_summary(state))

        if added:
            state.save_session()
        return {"songs": added, "skipped": skipped, "errors": errors}

    @app.get("/api/songs", dependencies=[auth])
    def list_songs() -> dict[str, Any]:
        with state._lock:
            entries = [state.songs[sid] for sid in state.song_order if sid in state.songs and not state.songs[sid].deleted]
        return {"songs": [entry.to_summary(state) for entry in entries]}

    @app.delete("/api/songs/{song_id}", dependencies=[auth])
    def delete_song(song_id: str) -> dict[str, Any]:
        state.runner.cancel_by_song(song_id)
        cleanup_paths: list[pathlib.Path | None] = []
        with state._lock:
            song = state.songs.get(song_id)
            if song is None:
                raise HTTPException(status_code=404, detail="曲目不存在")
            song.deleted = True
            cleanup_paths.append(song.path)
            cleanup_paths.extend(song.all_rendered_wav_paths())
            cleanup_paths.append(song.backing_wav_path)
            cleanup_paths.extend(st.path for st in song.stems)
            state.songs.pop(song_id, None)
            state.song_order = [s for s in state.song_order if s != song_id]
        state.unregister_media_paths(cleanup_paths)
        state.save_session()
        return {"ok": True}

    @app.post("/api/songs/batch", dependencies=[auth])
    def start_batch_process(req: BatchProcessReq) -> dict[str, Any]:
        mode = req.mode if req.mode in ("separate", "transcribe", "separate_and_transcribe") else "separate_and_transcribe"
        ordered_ids = [sid for sid in req.song_ids if sid in state.songs and not state.songs[sid].deleted]
        if not ordered_ids:
            raise HTTPException(status_code=400, detail="没有有效的可处理曲目")

        sep_key = req.sep_model or default_separation_model()
        eff_device = default_device_pref() if req.device == "auto" else req.device
        req_instruments = (
            tuple(MUSCRIPTOR_DEFAULT_INSTRUMENTS)
            if req.muscriptor_instruments is None
            else tuple(str(x).strip() for x in req.muscriptor_instruments if str(x).strip())
        )

        def _pick_batch_audio(song: SongEntry) -> tuple[pathlib.Path, str]:
            if req.source == "original" or not song.stems:
                return song.path, "original"
            stem_map = {s.key: s for s in song.stems}
            if req.source == "auto":
                rec = recommended_transcribe_source(song.stems)
            else:
                rec = req.source
            if rec == "piano+other" and "piano" in stem_map and "other" in stem_map:
                mix_out = user_output_dir() / "stems" / song.id / "_piano_plus_other.wav"
                return mix_stems_to_wav([stem_map["piano"].path, stem_map["other"].path], mix_out), "piano+other"
            if rec in stem_map and stem_map[rec].path.is_file():
                return stem_map[rec].path, rec
            return song.path, "original"

        def _current_bucket(req_dev: str) -> str:
            eff_dev = default_device_pref() if req_dev == "auto" else req_dev
            if eff_dev == "cpu":
                return "vulkan" if probe_vulkan_available() else "cpu"
            stats = gpu_stats()
            tier_d = recommend_vram_tier("auto")
            return get_device_bucket({
                "available": stats.available,
                "backend": stats.backend,
                "tier": tier_d,
                "vulkan_available": probe_vulkan_available(),
            })

        def _job(ctx):
            total = len(ordered_ids)
            succeeded: list[str] = []
            skipped_manual_ids: list[str] = []
            errors: list[dict[str, str]] = []
            batch_bucket = _current_bucket(req.device)

            for idx, sid in enumerate(ordered_ids):
                ctx.check_cancel()
                with state._lock:
                    song = state.songs.get(sid)
                if song is None or song.deleted or song.is_midi_only:
                    continue

                base_frac = idx / total
                span = 1.0 / total
                ctx.update_progress(base_frac, f"队列 {idx + 1}/{total}：{song.name}")

                per_song_direct_orig = False
                per_song_dereverb = bool(req.dereverb)
                if req.auto_per_song and song.path.is_file():
                    try:
                        diag = diagnose_audio_for_recommendation(song.path)
                        scene = str(diag.get("scene") or "pop_mix")
                        if scene == "solo_piano":
                            per_song_direct_orig = True
                            per_song_dereverb = False
                        elif scene == "live_reverb":
                            per_song_dereverb = True
                    except Exception as diag_exc:  # noqa: BLE001
                        log.debug("批量智能体检失败 (%s)，按默认参数处理：%s", song.name, diag_exc)

                try:
                    # 1) 分轨（串行驻留，结束释放显存）
                    if mode in ("separate", "separate_and_transcribe") and not per_song_direct_orig:
                        out_dir = user_output_dir() / "stems" / song.id
                        dereverb_dir = user_output_dir() / "dereverb" / song.id
                        sep_weight = 0.45 if mode == "separate_and_transcribe" else 1.0
                        sep_t0 = time.monotonic()
                        stems = separate_audio(
                            song.path,
                            out_dir,
                            model_key=sep_key,
                            device=eff_device,
                            progress_cb=lambda f, s, _b=base_frac, _sp=span, _w=sep_weight: ctx.update_progress(
                                _b + _sp * _w * max(0.0, min(1.0, float(f))),
                                f"[{idx + 1}/{total}] {song.name} · {s}",
                            ),
                            cancel_cb=ctx.is_cancelled,
                            model_manager=state.mm,
                            dereverb=per_song_dereverb,
                            dereverb_dir=dereverb_dir,
                            low_vram_safe=bool(req.low_vram_safe),
                        )
                        record_eta_sample(sep_key, batch_bucket, time.monotonic() - sep_t0, float(song.duration or 0.0))
                        latest_dry = (
                            max(dereverb_dir.glob("*_dry.wav"), key=lambda p: p.stat().st_mtime, default=None)
                            if (per_song_dereverb and dereverb_dir.is_dir())
                            else None
                        )
                        with state._lock:
                            if song.deleted or song.id not in state.songs:
                                continue
                            song.stems = stems
                            for st in stems:
                                state.register_media(st.path, bump_version=True)
                            song.sep_model = sep_key
                            song.sep_dereverb = per_song_dereverb
                            if latest_dry is not None:
                                song.dereverb_wav_path = latest_dry
                            song.spectrogram_cache = None
                            song.status = "separated"
                        state.mm.unload_all()
                        empty_cache()

                    # 2) 转写
                    if mode in ("transcribe", "separate_and_transcribe"):
                        ctx.check_cancel()
                        if song.has_manual_edits and not req.overwrite_manual_edits:
                            skipped_manual_ids.append(sid)
                            ctx.log(f"批量跳过「{song.name}」：已包含手工修音（保护未覆盖）", level="info")
                            continue
                        if per_song_direct_orig:
                            in_audio, used_src = song.path, "original"
                        else:
                            in_audio, used_src = _pick_batch_audio(song)
                        need_dereverb_tr = per_song_dereverb and (
                            used_src == "original" or not song.sep_dereverb
                        )
                        tr_offset = 0.45 if mode == "separate_and_transcribe" else 0.0
                        tr_weight = 0.45 if mode == "separate_and_transcribe" else 0.88
                        if need_dereverb_tr:
                            dereverb_dir = user_output_dir() / "dereverb" / song.id
                            pre_w = tr_weight * 0.28
                            dry_wav = dereverb_audio(
                                in_audio,
                                dereverb_dir,
                                device=eff_device,
                                progress_cb=lambda f, s, _b=base_frac, _sp=span, _off=tr_offset, _pw=pre_w: ctx.update_progress(
                                    _b + _sp * (_off + _pw * max(0.0, min(1.0, float(f)))),
                                    f"[{idx + 1}/{total}] {song.name} · [去混响] {s}",
                                ),
                                cancel_cb=ctx.is_cancelled,
                                model_manager=state.mm,
                                low_vram_safe=bool(req.low_vram_safe),
                            )
                            state.mm.unload("dereverb_mel_band_roformer")
                            empty_cache()
                            in_audio = dry_wav
                            with state._lock:
                                song.dereverb_wav_path = dry_wav
                            tr_offset = tr_offset + pre_w
                            tr_weight = tr_weight - pre_w
                        out_base = user_output_dir()
                        raw_mid = out_base / f"{song.id}_{req.engine}_raw.mid"
                        proc_mid = out_base / f"{song.id}_{req.engine}.mid"
                        adv = default_advanced_transcribe_params()
                        params = TranscribeParams(
                            device=eff_device,
                            segment_size=float(adv.get("segment_size", 16.0)),
                            segment_hop=float(adv.get("segment_hop", 8.0)),
                            discard_second_half=bool(adv.get("discard_second_half", False)),
                            merge_incomplete=bool(adv.get("merge_incomplete", True)),
                            onset_threshold=float(adv.get("onset_threshold", 0.5)),
                            frame_threshold=float(adv.get("frame_threshold", 0.3)),
                            minimum_note_length=float(adv.get("minimum_note_length", 60.0)),
                            muscriptor_instruments=req_instruments,
                            gguf_variant=req.gguf_variant,
                            gguf_resume=req.gguf_resume,
                        )
                        if req.low_vram_safe:
                            state.mm.unload_all()
                            gc.collect()
                            empty_cache()
                        transcriber = get_transcriber(req.engine, state.mm)

                        def _prog_tr(f: float, s: str, _b=base_frac, _sp=span, _off=tr_offset, _w=tr_weight) -> None:
                            ctx.update_progress(
                                _b + _sp * (_off + _w * max(0.0, min(1.0, float(f)))),
                                f"[{idx + 1}/{total}] {song.name} · {s}",
                            )

                        tr_t0 = time.monotonic()
                        raw_proj = transcriber.transcribe(
                            in_audio,
                            raw_mid,
                            params,
                            progress_cb=_prog_tr,
                            cancel_cb=ctx.is_cancelled,
                        )
                        record_eta_sample(req.engine, batch_bucket, time.monotonic() - tr_t0, float(song.duration or 0.0))
                        if song.bpm_user:
                            raw_proj.tempo = song.bpm_user
                        eff_tempo = float(song.bpm_user or raw_proj.tempo or song.bpm_detected or 120.0)
                        proc_proj = process_project(raw_proj, song.postprocess_params, tempo=eff_tempo)
                        if req.run_musical_analysis:
                            proc_proj, _ = analyze_musical_structure(
                                proc_proj,
                                audio_path=in_audio if in_audio.is_file() else song.path,
                            )
                        proc_proj.save(proc_mid)
                        save_project_meta(raw_proj, raw_mid)
                        save_project_meta(proc_proj, proc_mid)

                        with state._lock:
                            if song.deleted or song.id not in state.songs:
                                continue
                            stale_wavs = song.invalidate_hand_renders(bump_revision=True)
                            cur_rev = int(song.midi_revision)
                            cur_mode = "both"
                            song.hand_render_mode = cur_mode
                            song.raw_project = raw_proj
                            song.processed_project = proc_proj
                            song.edited_project = None
                            song.raw_midi_path = raw_mid
                            song.processed_midi_path = proc_mid
                            song.edited_midi_path = None
                            song.has_manual_edits = False
                            song.radar_cache = None
                            song.spectrogram_cache = None
                            song.transcribe_engine = req.engine
                            song.transcribe_source = used_src
                            song.status = "transcribed"
                        _cleanup_wav_list(stale_wavs)

                        sf = resolve_soundfont(None)
                        if sf is not None and sf.is_file():
                            sf_sig = _soundfont_signature(sf)
                            wav_out = out_base / f"{song.id}_preview_r{cur_rev}_{MIDI_RENDER_VERSION}_{cur_mode}_{uuid.uuid4().hex[:6]}.wav"
                            try:
                                renderer = MidiRenderer(soundfont_path=sf)
                                snap = filter_project_by_hand(proc_proj, cur_mode)
                                renderer.render_project(snap, wav_out, cancel_cb=ctx.is_cancelled, force=True)
                                with state._lock:
                                    if not song.deleted and song.id in state.songs and int(song.midi_revision) == cur_rev:
                                        mid = state.register_media(wav_out, bump_version=True)
                                        to_clean = song.set_mode_render(cur_mode, wav_out, mid, sf_sig)
                                        _cleanup_wav_list(to_clean, keep={wav_out})
                            except Exception as render_exc:
                                log.warning("批量渲染试听跳过 (%s)：%s", song.name, render_exc)

                        state.mm.unload_all()
                        empty_cache()

                    succeeded.append(sid)
                    state.save_session()
                except Exception as exc:
                    if exc.__class__.__name__ == "TaskCancelled":
                        raise
                    err_txt = str(exc)
                    errors.append({"song_id": sid, "name": song.name, "error": err_txt})
                    ctx.log(f"批量处理 {song.name} 失败（已跳过继续）：{err_txt}", level="warning")

            ctx.update_progress(1.0, f"批量队列完成：成功 {len(succeeded)}/{total}")
            return {
                "total": total,
                "succeeded_ids": succeeded,
                "succeeded": len(succeeded),
                "skipped_manual_ids": skipped_manual_ids,
                "errors": errors,
            }

        try:
            task = state.runner.submit(
                "batch",
                f"批量队列 ({len(ordered_ids)} 首)",
                _job,
                key="batch:queue",
                meta={"operation": "batch", "mode": mode, "count": len(ordered_ids)},
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.get("/api/songs/{song_id}/waveform", dependencies=[auth])
    def song_waveform(song_id: str, buckets: int = 1200) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if song.is_midi_only or not song.path.is_file():
            return {"song_id": song_id, "peaks": []}
        peaks = waveform_peaks(song.path, buckets=max(100, min(4000, buckets)))
        return {"song_id": song_id, "peaks": peaks.tolist()}

    @app.get("/api/songs/{song_id}/stems/waveform", dependencies=[auth])
    def song_stems_waveform(song_id: str, keys: str = "", buckets: int = 320) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if not song.stems:
            return {"song_id": song_id, "keys": [], "duration": song.duration, "peaks": []}
        req_keys = [k.strip() for k in (keys or "").split(",") if k.strip()]
        stem_map = {s.key: s for s in song.stems}
        chosen = [stem_map[k] for k in req_keys if k in stem_map]
        if not chosen and not req_keys:
            chosen = list(song.stems)
        if not chosen:
            return {"song_id": song_id, "keys": [], "duration": song.duration, "peaks": []}

        import numpy as np  # noqa: PLC0415

        b = max(64, min(1600, int(buckets)))
        if len(chosen) == 1:
            arr = waveform_peaks(chosen[0].path, buckets=b)
        else:
            acc = np.zeros((b, 2), dtype=np.float32)
            valid = 0
            for st in chosen:
                try:
                    p = waveform_peaks(st.path, buckets=b)
                    if p.shape == (b, 2):
                        acc += p
                        valid += 1
                except Exception:
                    continue
            arr = np.clip(acc / max(1.0, valid ** 0.6), -1.0, 1.0) if valid > 0 else acc
        return {
            "song_id": song_id,
            "keys": [s.key for s in chosen],
            "duration": max((s.duration for s in chosen), default=song.duration),
            "peaks": arr.tolist(),
        }

    @app.get("/api/songs/{song_id}/recommend", dependencies=[auth])
    def recommend_song_plan(song_id: str) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if song.is_midi_only or not song.path.is_file():
            return {"song_id": song_id, "is_midi_only": True}
        diag = diagnose_audio_for_recommendation(song.path)
        stats = gpu_stats()
        tier_info = recommend_vram_tier("auto")
        vulkan_ok = probe_vulkan_available()
        ram_info = system_memory_info()
        ms_status = get_muscriptor_status()
        gguf_status = get_muscriptor_gguf_status()
        ready_models: set[str] = set()
        for m_key in MODEL_DOWNLOAD_SOURCES:
            ok, _ = model_total_size(m_key)
            if ok:
                ready_models.add(m_key)
        gguf_variants: set[str] = set()
        if gguf_status.get("binary_found"):
            for var in ("small", "medium", "large"):
                if f"muscriptor_gguf_{var}" in ready_models:
                    gguf_variants.add(var)
        ms_native_ready = bool(
            ms_status.get("package_installed")
            and ("muscriptor_medium" in ready_models or "muscriptor_large" in ready_models)
        )
        rec = build_song_recommendation(
            diag,
            hardware_tier=str(tier_info.get("tier") or "cpu"),
            gpu_backend=str(stats.backend if stats.available else "cpu"),
            vulkan_available=vulkan_ok,
            ram_free_gib=float(ram_info.get("free_gib") or 0.0),
            ready_models=ready_models,
            gguf_ready_variants=gguf_variants,
            muscriptor_native_ready=ms_native_ready,
        )
        bucket = get_device_bucket({
            "available": stats.available,
            "backend": stats.backend,
            "tier": tier_info,
            "vulkan_available": vulkan_ok,
        })
        cal = load_eta_calibration()
        for plan_key in ("hardware_match", "best_quality"):
            plan = rec[plan_key]
            tot_min = 0
            tot_max = 0
            calibrated = False
            if plan["workflow_mode"] == "stem_first":
                sep_eta = estimate_duration_range(
                    plan["sep_model"],
                    float(song.duration or 0.0),
                    bucket,
                    dereverb=bool(plan["dereverb"]),
                    calibration=cal,
                )
                tot_min += sep_eta["min_sec"]
                tot_max += sep_eta["max_sec"]
                calibrated = calibrated or bool(sep_eta["calibrated"])
            tr_key = (
                f"muscriptor_gguf_{plan['gguf_variant']}"
                if plan["transcribe_engine"] == "muscriptor_gguf"
                else plan["transcribe_engine"]
            )
            tr_eta = estimate_duration_range(
                tr_key,
                float(song.duration or 0.0),
                bucket,
                dereverb=(bool(plan["dereverb"]) and plan["workflow_mode"] == "direct_orig"),
                calibration=cal,
            )
            tot_min += tr_eta["min_sec"]
            tot_max += tr_eta["max_sec"]
            plan["eta"] = {
                "min_sec": tot_min,
                "max_sec": tot_max,
                "calibrated": bool(calibrated or tr_eta["calibrated"]),
            }
        return {"song_id": song_id, "is_midi_only": False, **rec}

    @app.get("/api/songs/{song_id}/sources", dependencies=[auth])
    def song_sources(song_id: str) -> dict[str, Any]:
        song = _get_song(state, song_id)
        allowed = allowed_transcribe_sources(song.stems)
        diag = analyze_stems_for_piano(song.stems)
        if diag.recommended_source in allowed and diag.recommended_source != "original":
            rec_stem = diag.recommended_source
        elif diag.kind in ("solo_piano", "piano_empty") and "piano+other" in allowed:
            rec_stem = "piano+other"
        else:
            rec_stem = next((x for x in allowed if x != "original"), "original")
        return {
            "allowed": allowed,
            "recommended": recommended_transcribe_source(song.stems),
            "note": stem_model_note(song.sep_model or default_separation_model(), song.stems),
            "diagnosis": {
                "kind": diag.kind,
                "piano_share": round(diag.piano_share, 4),
                "other_share": round(diag.other_share, 4),
                "non_po_share": round(diag.non_po_share, 4),
                "other_in_po_share": round(diag.other_in_po_share, 4),
                "recommended_stem_source": rec_stem,
                "summary": diag.summary,
            },
        }

    @app.post("/api/songs/{song_id}/bpm", dependencies=[auth])
    def update_bpm(song_id: str, req: BpmReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if req.detect and not song.is_midi_only:
            est = detect_bpm(song.path)
            with state._lock:
                song.bpm_detected = est.bpm
                song.bpm_confidence = est.confidence
                song.bpm_alternatives = list(est.alternatives)
        if req.bpm is not None:
            bpm_val = max(20.0, min(400.0, float(req.bpm)))
            with state._lock:
                song.bpm_user = bpm_val
                if song.edited_project is not None:
                    song.edited_project.tempo = bpm_val
                if song.processed_project is not None:
                    song.processed_project.tempo = bpm_val
                if song.raw_project is not None:
                    song.raw_project.tempo = bpm_val
        state.save_session()
        return song.to_summary(state)

    @app.post("/api/songs/{song_id}/separate", dependencies=[auth])
    def start_separate(song_id: str, req: SeparateReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if song.is_midi_only:
            raise HTTPException(status_code=400, detail="纯 MIDI 导入文件不支持音频分轨")
        model_key = req.model_key or default_separation_model()
        eff_device = default_device_pref() if req.device == "auto" else req.device

        def _job(ctx):
            out_dir = user_output_dir() / "stems" / song.id
            dereverb_dir = user_output_dir() / "dereverb" / song.id
            t0 = time.monotonic()
            stems = separate_audio(
                song.path,
                out_dir,
                model_key=model_key,
                device=eff_device,
                progress_cb=ctx.update_progress,
                cancel_cb=ctx.is_cancelled,
                model_manager=state.mm,
                dereverb=bool(req.dereverb),
                dereverb_dir=dereverb_dir,
                low_vram_safe=bool(req.low_vram_safe),
            )
            elapsed = time.monotonic() - t0
            stats = gpu_stats()
            bucket = "cpu" if eff_device == "cpu" else get_device_bucket({
                "available": stats.available,
                "backend": stats.backend,
                "tier": recommend_vram_tier("auto"),
                "vulkan_available": probe_vulkan_available(),
            })
            if not req.dereverb and not req.low_vram_safe:
                record_eta_sample(model_key, bucket, elapsed, float(song.duration or 0.0))
            latest_dry = (
                max(dereverb_dir.glob("*_dry.wav"), key=lambda p: p.stat().st_mtime, default=None)
                if (req.dereverb and dereverb_dir.is_dir())
                else None
            )
            with state._lock:
                if song.deleted or song.id not in state.songs:
                    return {"cancelled": True}
                song.stems = stems
                for st in stems:
                    state.register_media(st.path, bump_version=True)
                song.sep_model = model_key
                song.sep_dereverb = bool(req.dereverb)
                if latest_dry is not None:
                    song.dereverb_wav_path = latest_dry
                song.spectrogram_cache = None
                song.status = "separated"
            state.save_session()
            return song.to_summary(state)

        try:
            task = state.runner.submit(
                "separate",
                f"音轨分离：{song.name}",
                _job,
                key=f"{song.id}:separate",
                meta={
                    "song_id": song.id,
                    "operation": "separate",
                    "model_key": model_key,
                    "dereverb": bool(req.dereverb),
                },
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.post("/api/songs/{song_id}/transcribe", dependencies=[auth])
    def start_transcribe(song_id: str, req: TranscribeReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if song.is_midi_only:
            raise HTTPException(status_code=400, detail="纯 MIDI 导入文件无需音频转写")
        allowed = allowed_transcribe_sources(song.stems)
        source = req.source if req.source in allowed else "original"
        req_instruments = (
            tuple(MUSCRIPTOR_DEFAULT_INSTRUMENTS)
            if req.muscriptor_instruments is None
            else tuple(str(x).strip() for x in req.muscriptor_instruments if str(x).strip())
        )

        def _resolve_input_audio() -> pathlib.Path:
            if source == "original" or not song.stems:
                return song.path
            stem_map = {s.key: s for s in song.stems}
            if source == "piano+other" and "piano" in stem_map and "other" in stem_map:
                from ..core.separation import mix_stems_to_wav  # noqa: PLC0415

                mix_out = user_output_dir() / "stems" / song.id / "_piano_plus_other.wav"
                return mix_stems_to_wav([stem_map["piano"].path, stem_map["other"].path], mix_out)
            if source in stem_map:
                return stem_map[source].path
            return song.path

        def _job(ctx):
            in_audio = _resolve_input_audio()
            out_base = user_output_dir()
            raw_mid = out_base / f"{song.id}_{req.engine}_raw.mid"
            proc_mid = out_base / f"{song.id}_{req.engine}.mid"
            adv = default_advanced_transcribe_params()
            eff_device = default_device_pref() if req.device == "auto" else req.device
            eff_hop = float(adv.get("segment_hop", req.segment_hop)) if req.segment_hop == 8.0 else float(req.segment_hop)
            need_dereverb_tr = bool(req.dereverb) and (
                source == "original" or not song.sep_dereverb
            )
            tr_base = 0.0
            tr_span = 0.86
            if need_dereverb_tr:
                dereverb_dir = out_base / "dereverb" / song.id
                dry_wav = dereverb_audio(
                    in_audio,
                    dereverb_dir,
                    device=eff_device,
                    progress_cb=lambda f, s: ctx.update_progress(
                        0.22 * max(0.0, min(1.0, float(f))), f"[去混响] {s}"
                    ),
                    cancel_cb=ctx.is_cancelled,
                    model_manager=state.mm,
                    low_vram_safe=bool(req.low_vram_safe),
                )
                state.mm.unload("dereverb_mel_band_roformer")
                empty_cache()
                in_audio = dry_wav
                with state._lock:
                    song.dereverb_wav_path = dry_wav
                tr_base = 0.22
                tr_span = 0.64

            if req.low_vram_safe:
                state.mm.unload_all()
                gc.collect()
                empty_cache()

            params = TranscribeParams(
                device=eff_device,
                segment_size=float(adv.get("segment_size", 16.0)),
                segment_hop=eff_hop,
                discard_second_half=bool(adv.get("discard_second_half", False)),
                merge_incomplete=bool(adv.get("merge_incomplete", True)),
                onset_threshold=float(adv.get("onset_threshold", 0.5)),
                frame_threshold=float(adv.get("frame_threshold", 0.3)),
                minimum_note_length=float(adv.get("minimum_note_length", 60.0)),
                muscriptor_instruments=req_instruments,
                gguf_variant=req.gguf_variant,
                gguf_resume=req.gguf_resume,
            )
            def _trans_prog(frac: float, stage: str) -> None:
                if ctx.is_cancelled():
                    return
                eff = tr_base + max(0.0, min(1.0, float(frac))) * tr_span
                ctx.update_progress(eff, stage)

            def _stream_notes_cb(payload: dict[str, Any]) -> None:
                if ctx.is_cancelled():
                    return
                ctx.emit_event(
                    {
                        "type": "transcribe_stream_notes",
                        "song_id": song.id,
                        "task_id": ctx.task.id,
                        "engine": req.engine,
                        **payload,
                    }
                )

            transcriber = get_transcriber(req.engine, state.mm)
            tr_t0 = time.monotonic()
            if isinstance(transcriber, MuScriptorGgufTranscriber):
                raw_proj = transcriber.transcribe(
                    in_audio,
                    raw_mid,
                    params,
                    progress_cb=_trans_prog,
                    cancel_cb=ctx.is_cancelled,
                    stream_cb=_stream_notes_cb,
                )
            else:
                raw_proj = transcriber.transcribe(
                    in_audio,
                    raw_mid,
                    params,
                    progress_cb=_trans_prog,
                    cancel_cb=ctx.is_cancelled,
                )
            tr_elapsed = time.monotonic() - tr_t0
            if req.low_vram_safe:
                state.mm.unload_all()
                gc.collect()
                empty_cache()
            else:
                stats = gpu_stats()
                bucket = "cpu" if eff_device == "cpu" else get_device_bucket({
                    "available": stats.available,
                    "backend": stats.backend,
                    "tier": recommend_vram_tier("auto"),
                    "vulkan_available": probe_vulkan_available(),
                })
                eta_key = f"muscriptor_gguf_{req.gguf_variant}" if req.engine == "muscriptor_gguf" else req.engine
                record_eta_sample(eta_key, bucket, tr_elapsed, float(song.duration or 0.0))
            if song.bpm_user:
                raw_proj.tempo = song.bpm_user
            eff_tempo = float(song.bpm_user or raw_proj.tempo or song.bpm_detected or 120.0)
            proc_proj = process_project(raw_proj, song.postprocess_params, tempo=eff_tempo)
            proc_proj.save(proc_mid)
            save_project_meta(raw_proj, raw_mid)
            save_project_meta(proc_proj, proc_mid)

            with state._lock:
                if song.deleted or song.id not in state.songs:
                    return {"cancelled": True}
                if song.edited_midi_path is not None:
                    try:
                        song.edited_midi_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                stale_wavs = song.invalidate_hand_renders(bump_revision=True)
                cur_rev = int(song.midi_revision)
                cur_mode = "both"
                song.hand_render_mode = cur_mode
                song.raw_project = raw_proj
                song.processed_project = proc_proj
                song.edited_project = None
                song.raw_midi_path = raw_mid
                song.processed_midi_path = proc_mid
                song.edited_midi_path = None
                song.has_manual_edits = False
                song.radar_cache = None
                song.spectrogram_cache = None
                song.transcribe_engine = req.engine
                song.transcribe_source = source
                song.status = "transcribed"
            _cleanup_wav_list(stale_wavs)

            sf = resolve_soundfont(None)
            if sf is not None and sf.is_file():
                sf_sig = _soundfont_signature(sf)
                wav_out = out_base / f"{song.id}_preview_r{cur_rev}_{MIDI_RENDER_VERSION}_{cur_mode}_{uuid.uuid4().hex[:6]}.wav"
                try:
                    ctx.update_progress(0.88, "自动渲染 MIDI 钢琴试听音频...")
                    renderer = MidiRenderer(soundfont_path=sf)
                    snap = filter_project_by_hand(proc_proj, cur_mode)
                    renderer.render_project(
                        snap,
                        wav_out,
                        progress_cb=lambda f, s: ctx.update_progress(
                            0.88 + 0.12 * max(0.0, min(1.0, float(f))), s
                        ),
                        cancel_cb=ctx.is_cancelled,
                        force=True,
                    )
                    with state._lock:
                        if song.deleted or song.id not in state.songs or int(song.midi_revision) != cur_rev:
                            try:
                                wav_out.unlink(missing_ok=True)
                            except OSError:
                                pass
                            return {"cancelled": True}
                        mid = state.register_media(wav_out, bump_version=True)
                        to_clean = song.set_mode_render(cur_mode, wav_out, mid, sf_sig)
                    _cleanup_wav_list(to_clean, keep={wav_out})
                except Exception as exc:
                    if exc.__class__.__name__ == "TaskCancelled":
                        raise
                    log.warning("转写后自动渲染 MIDI 试听跳过：%s", exc)
            state.save_session()
            return song.to_summary(state)

        try:
            task = state.runner.submit(
                "transcribe",
                f"钢琴转写：{song.name} ({req.engine})",
                _job,
                key=f"{song.id}:transcribe",
                meta={"song_id": song.id, "operation": "transcribe", "engine": req.engine},
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.get("/api/songs/{song_id}/midi", dependencies=[auth])
    def get_song_midi(song_id: str) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.active_project
        if proj is None:
            raise HTTPException(status_code=404, detail="该曲目尚未完成转写")
        return {
            "song_id": song_id,
            "engine": song.transcribe_engine,
            "source": song.transcribe_source,
            "has_manual_edits": song.has_manual_edits,
            "is_midi_only": song.is_midi_only,
            "postprocess_params": song.postprocess_params.__dict__,
            "project": _serialize_project(proj),
        }

    @app.put("/api/songs/{song_id}/midi", dependencies=[auth])
    def save_song_midi_edits(song_id: str, req: UpdateMidiReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        base_proj = song.active_project
        if base_proj is None:
            raise HTTPException(status_code=404, detail="该曲目尚无可编辑的 MIDI")
        if not req.tracks:
            raise HTTPException(status_code=422, detail="至少需要一条 MIDI 音轨")

        new_tracks: list[MidiTrack] = []
        for tr_in in req.tracks:
            notes: list[MidiNote] = []
            for n_in in tr_in.notes:
                if not (0 <= int(n_in.pitch) <= 127):
                    raise HTTPException(status_code=422, detail=f"音高越界：{n_in.pitch}")
                if not (1 <= int(n_in.velocity) <= 127):
                    raise HTTPException(status_code=422, detail=f"力度越界：{n_in.velocity}")
                if float(n_in.start) < 0.0 or float(n_in.end) <= float(n_in.start):
                    raise HTTPException(status_code=422, detail="音符起止时间非法")
                if not (0 <= int(n_in.finger) <= 5):
                    raise HTTPException(status_code=422, detail=f"指法编号越界：{n_in.finger}")
                notes.append(
                        MidiNote(
                            start=float(n_in.start),
                            end=float(n_in.end),
                            pitch=int(n_in.pitch),
                            velocity=int(n_in.velocity),
                            votes=max(0, int(n_in.votes)),
                            confidence=float(n_in.confidence),
                            hand=str(n_in.hand or ""),
                            finger=int(n_in.finger or 0),
                        )
                )
            ccs: list[MidiControlChange] = []
            for c_in in tr_in.control_changes:
                if not (0 <= int(c_in.number) <= 127) or not (0 <= int(c_in.value) <= 127):
                    raise HTTPException(status_code=422, detail="CC 控制器数值越界")
                ccs.append(
                    MidiControlChange(
                        time=max(0.0, float(c_in.time)),
                        number=int(c_in.number),
                        value=int(c_in.value),
                    )
                )
            tr = MidiTrack(
                name=tr_in.name or "Track 1",
                notes=notes,
                control_changes=ccs,
                program=max(0, min(127, int(tr_in.program))),
                is_drum=bool(tr_in.is_drum),
                source=tr_in.source or "manual_edit",
                color=(tr_in.color if (tr_in.color and tr_in.color != "#8e8e98") else "#5b9dff"),
            )
            tr.sort()
            new_tracks.append(tr)

        eff_tempo = float(req.tempo) if (req.tempo and req.tempo > 0) else float(base_proj.tempo or 120.0)
        eff_tpb = max(1, int(req.ticks_per_beat)) if req.ticks_per_beat else int(base_proj.ticks_per_beat)
        edited = MidiProject(
            tracks=new_tracks,
            tempo=eff_tempo,
            ticks_per_beat=eff_tpb,
            name=base_proj.name or song.name,
            tempo_map=[TempoEvent(e.time, e.bpm) for e in getattr(base_proj, "tempo_map", []) or []],
            time_signatures=[
                TimeSignatureEvent(e.time, e.numerator, e.denominator)
                for e in getattr(base_proj, "time_signatures", []) or []
            ],
            beats=list(getattr(base_proj, "beats", []) or []),
            downbeats=list(getattr(base_proj, "downbeats", []) or []),
            chords=[
                ChordEvent(c.start, c.end, c.symbol, c.root, c.quality, c.bass)
                for c in getattr(base_proj, "chords", []) or []
            ],
        )
        edit_mid = user_output_dir() / f"{song.id}_edited.mid"
        edited.save(edit_mid)
        save_project_meta(edited, edit_mid)

        with state._lock:
            song.invalidate_hand_renders(bump_revision=True, defer_unlink=True)
            song.edited_project = edited
            song.edited_midi_path = edit_mid
            song.has_manual_edits = True
            song.radar_cache = None

        render_task_dict = (
            _submit_preview_render(song, edited, label_prefix="刷新修音试听", replace_existing=True)
            if req.render
            else None
        )
        state.save_session()
        return {
            "song_id": song_id,
            "has_manual_edits": True,
            "note_count": edited.note_count,
            "project": _serialize_project(edited),
            "render_task": render_task_dict,
        }

    @app.post("/api/songs/{song_id}/midi/reset", dependencies=[auth])
    def reset_song_midi_edits(song_id: str) -> dict[str, Any]:
        song = _get_song(state, song_id)
        restored = song.processed_project or song.raw_project
        if restored is None:
            raise HTTPException(status_code=404, detail="该曲目无可回退的转写工程")
        with state._lock:
            old_edit_mid = song.edited_midi_path
            song.invalidate_hand_renders(bump_revision=True, defer_unlink=True)
            song.edited_project = None
            song.edited_midi_path = None
            song.has_manual_edits = False
            song.radar_cache = None
        if old_edit_mid is not None:
            try:
                old_edit_mid.unlink(missing_ok=True)
                old_edit_mid.with_name(old_edit_mid.name + ".meta.json").unlink(missing_ok=True)
            except OSError:
                pass
        render_task_dict = _submit_preview_render(song, restored, label_prefix="恢复试听", replace_existing=True)
        state.save_session()
        return {
            "song_id": song_id,
            "has_manual_edits": False,
            "note_count": restored.note_count,
            "project": _serialize_project(restored),
            "render_task": render_task_dict,
        }

    @app.get("/api/songs/{song_id}/spectrogram", dependencies=[auth])
    def get_song_spectrogram(song_id: str, source: str = Query(default="auto")) -> dict[str, Any]:
        song = _get_song(state, song_id)
        src_audio = _resolve_song_audio_source(song, source)
        if src_audio is None:
            return {"song_id": song_id, "available": False, "spectrogram": None}
        spec_key = str(src_audio.resolve())
        with state._lock:
            cached = song.spectrogram_cache
        if isinstance(cached, dict) and cached.get("source_path") == spec_key and cached.get("data"):
            return {"song_id": song_id, "available": True, "spectrogram": cached["data"]}
        spec = compute_piano_spectrogram(src_audio)
        with state._lock:
            song.spectrogram_cache = {"source_path": spec_key, "data": spec}
        return {"song_id": song_id, "available": True, "spectrogram": spec}

    @app.get("/api/songs/{song_id}/radar", dependencies=[auth])
    def get_song_radar(song_id: str, source: str = Query(default="auto")) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.active_project
        if proj is None:
            raise HTTPException(status_code=404, detail="该曲目尚未完成转写")
        with state._lock:
            if song.radar_cache is not None:
                return {"song_id": song_id, **song.radar_cache}

        spec_data: dict[str, Any] | None = None
        src_audio = _resolve_song_audio_source(song, source)
        if src_audio is not None:
            spec_key = str(src_audio.resolve())
            with state._lock:
                cached = song.spectrogram_cache
            if isinstance(cached, dict) and cached.get("source_path") == spec_key and cached.get("data"):
                spec_data = cached["data"]
            else:
                try:
                    spec_data = compute_piano_spectrogram(src_audio)
                    with state._lock:
                        song.spectrogram_cache = {"source_path": spec_key, "data": spec_data}
                except Exception as exc:  # noqa: BLE001
                    log.warning("计算雷达频谱失败，仅执行共识检测：%s", exc)

        report = analyze_pitch_radar(proj, spec_data)
        with state._lock:
            song.radar_cache = report
        return {"song_id": song_id, **report}

    @app.post("/api/songs/{song_id}/transcribe/region", dependencies=[auth])
    def transcribe_song_region(song_id: str, req: TranscribeRegionReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if song.is_midi_only:
            raise HTTPException(status_code=400, detail="纯 MIDI 导入文件不支持音频局部重扒")
        if song.active_project is None:
            raise HTTPException(status_code=404, detail="请先完成整曲转写，再执行选区局部重扒")
        start_sec = max(0.0, float(req.start_sec))
        end_sec = float(req.end_sec)
        if end_sec <= start_sec or (end_sec - start_sec) < 0.25:
            raise HTTPException(status_code=422, detail="局部重扒选区时长至少需要 0.25 秒")
        pad_sec = max(0.2, min(4.0, float(req.pad_sec)))
        src_audio = _resolve_song_audio_source(song, req.source)
        if src_audio is None or not src_audio.is_file():
            raise HTTPException(status_code=404, detail="找不到可用的源音频文件")

        def _job(ctx):
            ctx.update_progress(0.05, f"裁切 {start_sec:.1f}s–{end_sec:.1f}s 选区音频...")
            arr, sr = decode_float(src_audio, sample_rate=44100, channels=2)
            total_frames = int(arr.shape[1]) if arr.ndim == 2 else int(arr.shape[0])
            total_dur = total_frames / float(sr) if sr > 0 else 0.0
            clip_start = max(0.0, start_sec - pad_sec)
            clip_end = min(total_dur, end_sec + pad_sec)
            s_idx = max(0, int(round(clip_start * sr)))
            e_idx = min(total_frames, int(round(clip_end * sr)))
            if e_idx <= s_idx:
                raise RuntimeError("选区超出音频有效时长")

            seg = arr[:, s_idx:e_idx] if arr.ndim == 2 else arr[s_idx:e_idx]
            import numpy as np  # noqa: PLC0415

            interleaved = np.clip(seg.T if seg.ndim == 2 else seg[:, None], -1.0, 1.0)
            pcm16 = (interleaved * 32767.0).astype("<i2")

            with tempfile.TemporaryDirectory(prefix="omip_region_") as td:
                td_p = pathlib.Path(td)
                clip_wav = td_p / "region.wav"
                clip_mid = td_p / "region.mid"
                with wave.open(str(clip_wav), "wb") as wf:
                    wf.setnchannels(interleaved.shape[1])
                    wf.setsampwidth(2)
                    wf.setframerate(int(sr))
                    wf.writeframes(pcm16.tobytes())

                adv = default_advanced_transcribe_params()
                eff_device = default_device_pref() if req.device == "auto" else req.device
                params = TranscribeParams(
                    device=eff_device,
                    segment_size=float(adv.get("segment_size", 16.0)),
                    segment_hop=float(adv.get("segment_hop", 8.0)),
                    discard_second_half=bool(adv.get("discard_second_half", False)),
                    merge_incomplete=bool(adv.get("merge_incomplete", True)),
                    onset_threshold=float(adv.get("onset_threshold", 0.5)),
                    frame_threshold=float(adv.get("frame_threshold", 0.3)),
                    minimum_note_length=float(adv.get("minimum_note_length", 60.0)),
                )
                if req.low_vram_safe:
                    state.mm.unload_all()
                    gc.collect()
                    empty_cache()
                transcriber = get_transcriber(req.engine, state.mm)
                reg_t0 = time.monotonic()
                reg_proj = transcriber.transcribe(
                    clip_wav,
                    clip_mid,
                    params,
                    progress_cb=lambda f, s: ctx.update_progress(0.10 + 0.72 * max(0.0, min(1.0, float(f))), s),
                    cancel_cb=ctx.is_cancelled,
                )
                reg_elapsed = time.monotonic() - reg_t0
                if req.low_vram_safe:
                    state.mm.unload_all()
                    gc.collect()
                    empty_cache()

            new_notes: list[MidiNote] = []
            new_ccs: list[MidiControlChange] = []
            for tr in reg_proj.tracks:
                for n in tr.notes:
                    g_st = clip_start + float(n.start)
                    g_en = clip_start + float(n.end)
                    if start_sec <= g_st <= end_sec:
                        clamped_end = max(g_st + 0.02, min(end_sec + 1.2, g_en))
                        new_notes.append(
                            MidiNote(
                                start=g_st,
                                end=clamped_end,
                                pitch=n.pitch,
                                velocity=n.velocity,
                                votes=int(getattr(n, "votes", 0)),
                                confidence=float(getattr(n, "confidence", 1.0)),
                            )
                        )
                for cc in tr.control_changes:
                    g_t = clip_start + float(cc.time)
                    if start_sec <= g_t <= end_sec:
                        new_ccs.append(MidiControlChange(time=g_t, number=cc.number, value=cc.value))

            with state._lock:
                if song.deleted or song.id not in state.songs:
                    return {"cancelled": True}
                base = copy.deepcopy(song.active_project)
                if base is None:
                    raise RuntimeError("曲目 MIDI 不存在")
                if not base.tracks:
                    base.tracks.append(MidiTrack(name="Piano", source=req.engine, color="#5b9dff"))
                t_idx = max(0, min(len(base.tracks) - 1, int(req.track_index)))
                target_track = base.tracks[t_idx]
                old_region_notes = [
                    n for n in target_track.notes if (start_sec <= n.start <= end_sec)
                ]
                old_note_count = len(old_region_notes)
                target_track.notes = [
                    n for n in target_track.notes
                    if not (start_sec <= n.start <= end_sec)
                ] + new_notes
                target_track.control_changes = [
                    c for c in target_track.control_changes
                    if not (start_sec <= c.time <= end_sec)
                ] + new_ccs
                target_track.sort()
                edit_mid = user_output_dir() / f"{song.id}_edited.mid"
                base.save(edit_mid)
                save_project_meta(base, edit_mid)
                stale_wavs = song.invalidate_hand_renders(bump_revision=True)
                cur_rev = int(song.midi_revision)
                cur_mode = "both"
                song.hand_render_mode = cur_mode
                song.edited_project = base
                song.edited_midi_path = edit_mid
                song.has_manual_edits = True
                song.radar_cache = None
            _cleanup_wav_list(stale_wavs)

            sf = resolve_soundfont(None)
            if sf is not None and sf.is_file():
                sf_sig = _soundfont_signature(sf)
                wav_out = user_output_dir() / f"{song.id}_preview_r{cur_rev}_{MIDI_RENDER_VERSION}_{cur_mode}_{uuid.uuid4().hex[:6]}.wav"
                try:
                    ctx.update_progress(0.86, "重渲局部更新后的试听音频...")
                    renderer = MidiRenderer(soundfont_path=sf)
                    snap = filter_project_by_hand(base, cur_mode)
                    renderer.render_project(
                        snap,
                        wav_out,
                        progress_cb=lambda f, s: ctx.update_progress(
                            0.86 + 0.14 * max(0.0, min(1.0, float(f))), s
                        ),
                        cancel_cb=ctx.is_cancelled,
                        force=True,
                    )
                    with state._lock:
                        if not song.deleted and song.id in state.songs and int(song.midi_revision) == cur_rev:
                            mid = state.register_media(wav_out, bump_version=True)
                            to_clean = song.set_mode_render(cur_mode, wav_out, mid, sf_sig)
                            _cleanup_wav_list(to_clean, keep={wav_out})
                except Exception as exc:  # noqa: BLE001
                    if exc.__class__.__name__ == "TaskCancelled":
                        raise
                    log.warning("局部重扒后渲染跳过：%s", exc)
            state.save_session()
            summary_payload = song.to_summary(state)
            summary_payload["region_repair"] = {
                "start_sec": round(start_sec, 3),
                "end_sec": round(end_sec, 3),
                "engine": req.engine,
                "source": req.source,
                "old_note_count": old_note_count,
                "new_note_count": len(new_notes),
            }
            return summary_payload

        try:
            task = state.runner.submit(
                "transcribe_region",
                f"局部重扒：{song.name} ({start_sec:.1f}s–{end_sec:.1f}s)",
                _job,
                key=f"{song.id}:transcribe",
                meta={"song_id": song.id, "operation": "transcribe_region", "engine": req.engine},
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.post("/api/songs/{song_id}/postprocess", dependencies=[auth])
    def apply_postprocess(song_id: str, req: PostprocessReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if req.base not in ("raw", "edited"):
            raise HTTPException(status_code=422, detail=f"无效的 base 模式：{req.base}")
        source_proj = song.active_project if req.base == "edited" else song.raw_project
        if source_proj is None:
            raise HTTPException(status_code=404, detail="该曲目尚无原始转写结果")
        eff_tempo = float(song.bpm_user or source_proj.tempo or song.bpm_detected or 120.0)
        if req.quantize and parse_quantize_grid(req.quantize_grid, tempo=eff_tempo) <= 0:
            raise HTTPException(status_code=422, detail=f"无效的量化步长：{req.quantize_grid}")
        params = PostprocessParams(
            remove_short=req.remove_short,
            min_note_duration=req.min_note_duration,
            merge_overlaps=req.merge_overlaps,
            merge_gap=req.merge_gap,
            normalize_velocity=req.normalize_velocity,
            target_velocity=req.target_velocity,
            velocity_floor=req.velocity_floor,
            quantize=req.quantize,
            quantize_grid=req.quantize_grid,
            min_pitch=req.min_pitch,
            max_pitch=req.max_pitch,
            prune_ghost_tracks=req.prune_ghost_tracks,
        )
        proc = process_project(source_proj, params, tempo=eff_tempo)
        if song.bpm_user:
            proc.tempo = song.bpm_user
        out_base = user_output_dir()
        if req.base == "edited":
            out_mid = out_base / f"{song.id}_edited.mid"
            proc.save(out_mid)
            save_project_meta(proc, out_mid)
            with state._lock:
                song.invalidate_hand_renders(bump_revision=True, defer_unlink=True)
                song.postprocess_params = params
                song.edited_project = proc
                song.edited_midi_path = out_mid
                song.has_manual_edits = True
                song.radar_cache = None
        else:
            out_mid = out_base / f"{song.id}_{song.transcribe_engine or 'midi'}.mid"
            proc.save(out_mid)
            save_project_meta(proc, out_mid)
            with state._lock:
                old_edit_mid = song.edited_midi_path
                song.invalidate_hand_renders(bump_revision=True, defer_unlink=True)
                song.postprocess_params = params
                song.processed_project = proc
                song.processed_midi_path = out_mid
                song.edited_project = None
                song.edited_midi_path = None
                song.has_manual_edits = False
                song.radar_cache = None
            if old_edit_mid is not None:
                try:
                    old_edit_mid.unlink(missing_ok=True)
                except OSError:
                    pass

        render_task_dict = _submit_preview_render(
            song,
            proc,
            label_prefix="刷新试听",
            replace_existing=True,
        )
        state.save_session()
        return {
            "song_id": song_id,
            "has_manual_edits": song.has_manual_edits,
            "note_count": proc.note_count,
            "project": _serialize_project(proc),
            "render_task": render_task_dict,
        }

    @app.post("/api/songs/{song_id}/render", dependencies=[auth])
    def render_song_preview(song_id: str, req: RenderReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.active_project
        if proj is None:
            raise HTTPException(status_code=404, detail="无可渲染的 MIDI 结果")
        sf = resolve_soundfont(req.soundfont)
        if sf is None or not sf.is_file():
            raise HTTPException(status_code=400, detail="未找到可用的 SoundFont 音色库 (.sf2)")
        sf_sig = _soundfont_signature(sf)
        hand_mode = str(req.hand_mode or "both").strip().lower()
        if hand_mode not in ("both", "right", "left"):
            hand_mode = "both"

        stale_on_sf_change: list[pathlib.Path] = []
        with state._lock:
            if not req.force and (not song.rendered_sf_sig or song.rendered_sf_sig == sf_sig):
                cached_wav = song.rendered_wav_by_mode.get(hand_mode)
                if cached_wav is None and song.hand_render_mode == hand_mode and song.midi_revision == 0:
                    cached_wav = song.rendered_wav_path
                if cached_wav is not None and cached_wav.is_file() and cached_wav.stat().st_size > 44:
                    cached_mid = song.rendered_media_by_mode.get(hand_mode) or state.register_media(cached_wav)
                    song.rendered_wav_by_mode[hand_mode] = cached_wav
                    song.rendered_media_by_mode[hand_mode] = cached_mid
                    song.rendered_wav_path = cached_wav
                    song.rendered_media_id = cached_mid
                    song.hand_render_mode = hand_mode
                    if not song.rendered_sf_sig:
                        song.rendered_sf_sig = sf_sig
                    signed_url = state.sign_media_url(cached_mid)
                    summary = song.to_summary(state)
                    state.save_session()
                    return {
                        "cached": True,
                        "hand_mode": hand_mode,
                        "media_url": signed_url,
                        "task": None,
                        "song": summary,
                    }
            if song.rendered_sf_sig and song.rendered_sf_sig != sf_sig:
                stale_on_sf_change = song.invalidate_hand_renders(bump_revision=False)
            expected_rev = int(song.midi_revision)

        _cleanup_wav_list(stale_on_sf_change)
        wav_out = user_output_dir() / f"{song.id}_preview_r{expected_rev}_{MIDI_RENDER_VERSION}_{hand_mode}_{uuid.uuid4().hex[:6]}.wav"
        snapshot = filter_project_by_hand(proj, hand_mode)

        def _job(ctx):
            renderer = MidiRenderer(soundfont_path=sf)
            renderer.render_project(
                snapshot,
                wav_out,
                progress_cb=ctx.update_progress,
                cancel_cb=ctx.is_cancelled,
                force=True,
            )
            with state._lock:
                if song.deleted or song.id not in state.songs or int(song.midi_revision) != expected_rev:
                    try:
                        wav_out.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return {"cancelled": True}
                mid = state.register_media(wav_out, bump_version=True)
                to_clean = song.set_mode_render(hand_mode, wav_out, mid, sf_sig)
            _cleanup_wav_list(to_clean, keep={wav_out})
            state.save_session()
            return {
                "song_id": song.id,
                "hand_mode": hand_mode,
                "wav_path": str(wav_out),
                "media_url": state.sign_media_url(mid),
                "stats": renderer.last_render_stats,
            }

        try:
            task = state.runner.submit(
                "render",
                f"渲染试听：{song.name}",
                _job,
                key=f"{song.id}:render",
                meta={"song_id": song.id, "operation": "render", "hand_mode": hand_mode},
                replace_existing=True,
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"cached": False, "hand_mode": hand_mode, "task": task.to_dict()}

    @app.post("/api/songs/{song_id}/export/midi", dependencies=[auth])
    def export_song_midi(song_id: str, req: ExportMidiReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.active_project
        if proj is None:
            raise HTTPException(status_code=404, detail="无可导出的 MIDI")
        target = proj
        if req.merged and len(proj.tracks) > 1:
            target = MidiProject(
                tracks=[proj.merge_all(name=song.name)],
                tempo=proj.tempo,
                ticks_per_beat=proj.ticks_per_beat,
                name=song.name,
                tempo_map=list(getattr(proj, "tempo_map", []) or []),
                time_signatures=list(getattr(proj, "time_signatures", []) or []),
                beats=list(getattr(proj, "beats", []) or []),
                downbeats=list(getattr(proj, "downbeats", []) or []),
                chords=list(getattr(proj, "chords", []) or []),
            )
        valid_out = _validate_export_path(req.out_path, (".mid", ".midi"))
        out = export_midi(target, valid_out, split_hands_tracks=bool(req.split_hands_tracks))
        return {"ok": True, "path": str(out), "note_count": target.note_count}

    @app.post("/api/songs/{song_id}/analyze/musical", dependencies=[auth])
    def analyze_song_musical(song_id: str, req: AnalyzeMusicalReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.active_project
        if proj is None:
            raise HTTPException(status_code=404, detail="请先完成 MIDI 转写或导入 .mid 文件")
        snapshot = copy.deepcopy(proj)
        audio_src = _resolve_song_audio_source(song, "auto")
        eff_device = default_device_pref() if req.device == "auto" else req.device

        def _job(ctx):
            analyzed, summary = analyze_musical_structure(
                snapshot,
                audio_path=audio_src,
                model_manager=state.mm,
                device=eff_device,
                use_beat_this=req.use_beat_this,
                split_bias=req.split_bias,
                max_hand_span=req.max_hand_span,
                progress_cb=ctx.update_progress,
            )
            with state._lock:
                if song.deleted or song.id not in state.songs:
                    return {"cancelled": True}
                if song.has_manual_edits:
                    target_mid = song.edited_midi_path or (user_output_dir() / f"{song.id}_edited.mid")
                    song.edited_project = analyzed
                    song.edited_midi_path = target_mid
                elif song.processed_project is not None:
                    target_mid = song.processed_midi_path or (user_output_dir() / f"{song.id}_{song.transcribe_engine or 'midi'}.mid")
                    song.processed_project = analyzed
                    song.processed_midi_path = target_mid
                else:
                    target_mid = song.raw_midi_path or (user_output_dir() / f"{song.id}_raw.mid")
                    song.raw_project = analyzed
                    song.raw_midi_path = target_mid
                if not song.is_midi_only and song.bpm_detected is None:
                    song.bpm_detected = analyzed.tempo
                song.radar_cache = None
                stale_wavs = song.invalidate_hand_renders(bump_revision=True)
            _cleanup_wav_list(stale_wavs)
            analyzed.save(target_mid)
            save_project_meta(analyzed, target_mid)
            state.save_session()
            return {
                "song_id": song.id,
                "summary": summary,
                "project": _serialize_project(analyzed),
            }

        try:
            task = state.runner.submit(
                "analyze_musical",
                f"智能分手与节拍和弦：{song.name}",
                _job,
                key=f"{song.id}:musical",
                meta={"song_id": song.id, "operation": "analyze_musical"},
                replace_existing=True,
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.post("/api/songs/{song_id}/practice/backing", dependencies=[auth])
    def create_practice_backing(song_id: str, req: PracticeBackingReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if not song.stems:
            raise HTTPException(status_code=400, detail="当前曲目尚未分离音轨，无法合成去钢琴伴奏")
        excl = {k.strip().lower() for k in (req.exclude_stems or ["piano"]) if k.strip()}
        chosen = [s for s in song.stems if s.key.lower() not in excl and s.path.is_file()]
        if not chosen:
            raise HTTPException(status_code=400, detail="剔除指定音轨后无可用伴奏分轨")
        tag = "_".join(sorted(excl)) or "none"
        out_wav = user_output_dir() / "stems" / song.id / f"_backing_excl_{tag}.wav"
        mix_stems_to_wav([s.path for s in chosen], out_wav)
        with state._lock:
            mid = state.register_media(out_wav, bump_version=True)
            song.backing_wav_path = out_wav
            song.backing_media_id = mid
        state.save_session()
        return {
            "song_id": song.id,
            "backing_url": state.sign_media_url(mid),
            "included_stems": [s.key for s in chosen],
        }

    @app.post("/api/songs/{song_id}/arrange/preview", dependencies=[auth])
    def preview_song_arrange(song_id: str, req: PlayableArrangeReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.active_project
        if proj is None:
            raise HTTPException(status_code=404, detail="无可改编的 MIDI 工程")
        params = _build_arrange_params(req)
        arranged, stats = arrange_playable(proj, params)
        return {
            "song_id": song_id,
            "stats": stats,
            "project": _serialize_project(arranged),
        }

    @app.post("/api/songs/{song_id}/arrange/export", dependencies=[auth])
    def export_song_arrange(song_id: str, req: PlayableArrangeReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.active_project
        if proj is None:
            raise HTTPException(status_code=404, detail="无可导出的 MIDI 工程")
        if not str(req.out_path or "").strip():
            raise HTTPException(status_code=422, detail="导出路径不能为空")
        valid_out = _validate_export_path(req.out_path, (".mid", ".midi"))
        params = _build_arrange_params(req)
        arranged, stats = arrange_playable(proj, params)
        out = export_midi(arranged, valid_out, split_hands_tracks=bool(req.split_hands_tracks))
        return {
            "ok": True,
            "path": str(out),
            "note_count": arranged.note_count,
            "stats": stats,
        }

    @app.get("/api/songs/{song_id}/musicxml", dependencies=[auth])
    def get_song_musicxml_preview(
        song_id: str,
        arranged_preset: str = Query(default=""),
    ) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.active_project
        if proj is None:
            raise HTTPException(status_code=404, detail="无可预览的乐谱工程")
        target = proj
        if arranged_preset.strip():
            base = preset_params(arranged_preset.strip())
            target, _ = arrange_playable(proj, base)
        xml_str, meta = build_musicxml(target, title=song.name)
        return {
            "song_id": song_id,
            "xml": xml_str,
            **meta,
        }

    @app.post("/api/songs/{song_id}/export/musicxml", dependencies=[auth])
    def export_song_musicxml(song_id: str, req: ExportMusicXmlReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.active_project
        if proj is None:
            raise HTTPException(status_code=404, detail="无可导出的乐谱")
        valid_out = _validate_export_path(req.out_path, (".musicxml", ".xml"))
        res = export_musicxml(proj, valid_out, title=song.name)
        return {"ok": True, **res}

    @app.post("/api/songs/{song_id}/export/stem", dependencies=[auth])
    def export_song_stem(song_id: str, req: ExportStemReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        stem = next((s for s in song.stems if s.key == req.stem_key), None)
        if stem is None:
            raise HTTPException(status_code=404, detail=f"未找到音轨：{req.stem_key}")
        from ..core.separation import export_stem  # noqa: PLC0415

        valid_out = _validate_export_path(req.out_path, (".wav", ".flac", ".mp3", ".ogg", ".m4a"))
        out = export_stem(stem.path, valid_out)
        return {"ok": True, "path": str(out)}

    # ── 任务队列 ────────────────────────────────────────────────────────────
    @app.get("/api/tasks", dependencies=[auth])
    def list_tasks() -> dict[str, Any]:
        return {"tasks": [t.to_dict() for t in state.runner.list_tasks()]}

    @app.post("/api/tasks/{task_id}/cancel", dependencies=[auth])
    def cancel_task(task_id: str) -> dict[str, Any]:
        ok = state.runner.cancel(task_id)
        return {"ok": ok}

    @app.post("/api/tasks/clear", dependencies=[auth])
    def clear_tasks() -> dict[str, Any]:
        return {"removed": state.runner.clear_finished()}

    # ── 模型中心 & MuScriptor 向导 ──────────────────────────────────────────
    @app.get("/api/models", dependencies=[auth])
    def list_models() -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        ms_pkg_ok = _is_muscriptor_package_installed()
        for key, spec in MODEL_DOWNLOAD_SOURCES.items():
            ready, total_bytes = model_total_size(key)
            item: dict[str, Any] = {
                "key": key,
                "tier": MODEL_QUALITY_TIERS.get(key, "B"),
                "min_tier": MODEL_MIN_TIER.get(key, "cpu"),
                "ready": ready,
                "total_bytes": total_bytes,
                "partial_bytes": 0 if ready else model_partial_bytes(key),
                "requires_token": bool(spec.get("requires_token")),
                "license": spec.get("license", ""),
                "note": spec.get("note", ""),
                "files": [str(p) for p in model_required_files(key)],
            }
            if key in ("muscriptor_medium", "muscriptor_large"):
                item["package_installed"] = ms_pkg_ok
            items.append(item)
        return {"models": items, "model_dir": str(model_root_dir())}

    @app.post("/api/models/{key}/download", dependencies=[auth])
    def start_model_download(key: str) -> dict[str, Any]:
        if key not in MODEL_DOWNLOAD_SOURCES:
            raise HTTPException(status_code=404, detail=f"未知模型：{key}")
        stop_ev = threading.Event()

        def _job(ctx):
            def _prog(frac: float, stage: str) -> None:
                if ctx.is_cancelled():
                    stop_ev.set()
                if key in ("muscriptor_medium", "muscriptor_large"):
                    ctx.update_progress(max(0.0, min(1.0, float(frac))) * 0.92, stage)
                else:
                    ctx.update_progress(frac, stage)

            try:
                outcome = download_model(key, progress=_prog, stop_event=stop_ev)
                if key in ("muscriptor_medium", "muscriptor_large") and not _is_muscriptor_package_installed():
                    ctx.update_progress(0.93, "补装 muscriptor 运行包...")
                    install_muscriptor_runtime(
                        progress_cb=lambda f, s: ctx.update_progress(0.93 + 0.07 * max(0.0, min(1.0, float(f))), s)
                    )
                return {
                    "key": key,
                    "path": str(outcome.path),
                    "size": outcome.size,
                    "source": outcome.source,
                }
            finally:
                with state._lock:
                    if download_stops.get(key) is stop_ev:
                        download_stops.pop(key, None)

        try:
            with state._lock:
                task = state.runner.submit(
                    "download",
                    f"下载模型：{key}",
                    _job,
                    key=f"model:{key}:download",
                    meta={"model_key": key, "operation": "download"},
                )
                download_stops[key] = stop_ev
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.post("/api/models/{key}/cancel", dependencies=[auth])
    def cancel_model_download(key: str) -> dict[str, Any]:
        with state._lock:
            ev = download_stops.get(key)
        if ev is not None:
            ev.set()
        for t in state.runner.list_tasks():
            if t.key == f"model:{key}:download" and t.is_active:
                state.runner.cancel(t.id)
        return {"ok": True}

    @app.delete("/api/models/{key}", dependencies=[auth])
    def delete_model_files(key: str) -> dict[str, Any]:
        if key not in MODEL_DOWNLOAD_SOURCES:
            raise HTTPException(status_code=404, detail=f"未知模型：{key}")

        cancel_model_download(key)
        time.sleep(0.1)
        state.mm.unload(key)
        gc.collect()
        empty_cache()

        eff_key = _resolve_model_key(key)
        root_resolved = model_root_dir().resolve()
        removed = 0
        errors: list[str] = []

        # 1. 删除全部声明文件及断点/源信息残片
        for p in model_required_files(key):
            for cand in (
                p,
                p.with_name(p.name + ".part"),
                p.with_name(p.name + ".source"),
                p.with_name(p.name + ".part.source"),
            ):
                if cand.exists() or cand.is_symlink():
                    for _ in range(3):
                        try:
                            cand.unlink(missing_ok=True)
                            removed += 1
                            break
                        except OSError as exc:
                            time.sleep(0.08)
                            if not cand.exists():
                                break
                            last_err = str(exc)
                    else:
                        errors.append(f"{cand.name}: {last_err}")

        # 2. 清空该模型专属子目录（例如 models/muscriptor、models/bs_roformer_6s、models/demucs_ft 等）
        rel = MODEL_WEIGHT_RELATIVE.get(eff_key)
        if rel is not None and rel.parent != pathlib.Path("."):
            model_dir = (model_root_dir() / rel.parent).resolve()
            if model_dir.is_dir() and model_dir.parent == root_resolved:
                for _ in range(3):
                    try:
                        shutil.rmtree(model_dir)
                        removed += 1
                        break
                    except OSError as exc:
                        time.sleep(0.1)
                        if not model_dir.exists():
                            break
                        last_err = str(exc)
                else:
                    errors.append(f"{model_dir.name}/: {last_err}")

        ready_after, remaining_bytes = model_total_size(key)
        partial_after = model_partial_bytes(key)
        if ready_after or remaining_bytes > 0 or partial_after > 0 or errors:
            detail = "; ".join(errors) if errors else f"仍有 {remaining_bytes + partial_after} 字节未能移除"
            raise HTTPException(status_code=500, detail=f"删除模型未彻底完成（可能被占用）：{detail}")

        return {"ok": True, "removed": removed, "ready": False}

    @app.post("/api/models/bundle/download", dependencies=[auth])
    def download_recommended_bundle() -> dict[str, Any]:
        bundle = recommended_bundle()
        keys = [k for k in bundle["models"] if find_model_weight(k) is None]
        if not keys:
            return {"tasks": [], "message": "推荐套装模型已全部就绪"}

        def _job(ctx):
            n = len(keys)
            for idx, mk in enumerate(keys):
                ctx.check_cancel()
                stop_ev = threading.Event()
                with state._lock:
                    download_stops[mk] = stop_ev

                def _sub(frac: float, stage: str, _i: int = idx, _k: str = mk, _ev=stop_ev) -> None:
                    if ctx.is_cancelled():
                        _ev.set()
                    eff = (_i + max(0.0, frac)) / n if frac >= 0 else _i / n
                    ctx.update_progress(eff, f"[{_k}] {stage}")

                try:
                    download_model(mk, progress=_sub, stop_event=stop_ev)
                finally:
                    with state._lock:
                        if download_stops.get(mk) is stop_ev:
                            download_stops.pop(mk, None)
            return {"downloaded": keys}

        try:
            task = state.runner.submit(
                "download_bundle",
                f"一键下载 {bundle['title']} 推荐套装",
                _job,
                key="bundle:download",
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict(), "keys": keys}

    @app.get("/api/muscriptor/status", dependencies=[auth])
    def muscriptor_status() -> dict[str, Any]:
        return get_muscriptor_status()

    @app.post("/api/muscriptor/token", dependencies=[auth])
    def save_muscriptor_token(req: HfTokenReq) -> dict[str, Any]:
        save_hf_token(req.token)
        return {"ok": True, "status": get_muscriptor_status()}

    @app.delete("/api/muscriptor/token", dependencies=[auth])
    def remove_muscriptor_token() -> dict[str, Any]:
        delete_hf_token()
        return {"ok": True, "status": get_muscriptor_status()}

    @app.post("/api/muscriptor/test", dependencies=[auth])
    def test_muscriptor(req: TestMuscriptorReq) -> dict[str, Any]:
        eff_repo = (req.repo_id or "").strip() or (
            "MuScriptor/muscriptor-large"
            if req.model_key == "muscriptor_large"
            else "MuScriptor/muscriptor-medium"
        )
        return test_muscriptor_connectivity(token=req.token, repo_id=eff_repo)

    @app.post("/api/muscriptor/install-runtime", dependencies=[auth])
    def install_muscriptor_pkg() -> dict[str, Any]:
        def _job(ctx):
            res = install_muscriptor_runtime(progress_cb=ctx.update_progress)
            return {**res, "status": get_muscriptor_status()}

        try:
            task = state.runner.submit(
                "muscriptor_runtime",
                "安装 MuScriptor 运行组件",
                _job,
                key="muscriptor:runtime",
                meta={"model_key": "muscriptor_medium", "operation": "install_runtime"},
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    # ── FFmpeg 零配置安装 & GGUF 原生引擎状态 ─────────────────────────────
    @app.get("/api/system/ffmpeg", dependencies=[auth])
    def get_ffmpeg_info() -> dict[str, Any]:
        return ffmpeg_status()

    @app.post("/api/system/ffmpeg/install", dependencies=[auth])
    def start_ffmpeg_install() -> dict[str, Any]:
        stop_ev = threading.Event()

        def _job(ctx):
            def _prog(frac: float, stage: str) -> None:
                if ctx.is_cancelled():
                    stop_ev.set()
                ctx.update_progress(frac, stage)

            try:
                return install_ffmpeg_lgpl(progress_cb=_prog, stop_event=stop_ev)
            finally:
                with state._lock:
                    if download_stops.get("__ffmpeg__") is stop_ev:
                        download_stops.pop("__ffmpeg__", None)

        try:
            with state._lock:
                task = state.runner.submit(
                    "ffmpeg_install",
                    "安装 FFmpeg (LGPL) 音视频组件",
                    _job,
                    key="system:ffmpeg:install",
                    meta={"operation": "ffmpeg_install"},
                )
                download_stops["__ffmpeg__"] = stop_ev
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.post("/api/system/ffmpeg/cancel", dependencies=[auth])
    def cancel_ffmpeg_install() -> dict[str, Any]:
        with state._lock:
            ev = download_stops.get("__ffmpeg__")
        if ev is not None:
            ev.set()
        for t in state.runner.list_tasks():
            if t.key == "system:ffmpeg:install" and t.is_active:
                state.runner.cancel(t.id)
        return {"ok": True}

    @app.get("/api/muscriptor-gguf/status", dependencies=[auth])
    def muscriptor_gguf_status() -> dict[str, Any]:
        return get_muscriptor_gguf_status()

    @app.delete("/api/songs/{song_id}/gguf-checkpoint", dependencies=[auth])
    def delete_song_gguf_checkpoint(
        song_id: str,
        variant: str = Query(default=""),
    ) -> dict[str, Any]:
        song = _get_song(state, song_id)
        candidates = [song.path] + [st.path for st in song.stems]
        mix_wav = user_output_dir() / "stems" / song.id / "_piano_plus_other.wav"
        if mix_wav.is_file():
            candidates.append(mix_wav)
        removed_count = clear_song_gguf_checkpoints(candidates, variant=variant or None)
        return {"ok": True, "removed": removed_count > 0, "removed_count": removed_count}

    # ── 设置与缓存 ──────────────────────────────────────────────────────────
    @app.get("/api/settings", dependencies=[auth])
    def get_settings() -> dict[str, Any]:
        raw = dict(load_app_settings())
        raw.pop("hf_token", None)
        raw.pop("huggingface_token", None)
        has_tok = bool(raw.pop("hf_token_dpapi", None))
        return {
            "settings": raw,
            "model_dir": str(model_root_dir()),
            "output_dir": str(user_output_dir()),
            "device": default_device_pref(),
            "separation_model": default_separation_model(),
            "transcription_engine": default_transcription_engine(),
            "update_source_url": update_source_url(),
            "auto_check_update": auto_check_update_enabled(),
            "disable_animations": disable_animations_enabled(),
            "highlight_repaired_notes": highlight_repaired_notes_enabled(),
            "language": default_language(),
            "theme": str(raw.get("theme") or "dark"),
            "soundfont": str(raw.get("soundfont") or ""),
            "default_soundfont": str(DEFAULT_SOUNDFONT),
            "advanced_transcribe": default_advanced_transcribe_params(),
            "has_hf_token": has_tok,
        }

    @app.put("/api/settings", dependencies=[auth])
    def put_settings(req: SettingsUpdateReq) -> dict[str, Any]:
        if req.model_dir is not None and req.model_dir.strip():
            set_model_root_dir(req.model_dir)
        if req.output_dir is not None and req.output_dir.strip():
            set_user_output_dir(req.output_dir)
        if req.device is not None:
            set_default_device_pref(req.device)
        if req.separation_model is not None:
            set_default_separation_model(req.separation_model)
        if req.transcription_engine is not None:
            set_default_transcription_engine(req.transcription_engine)
        if req.update_source_url is not None:
            set_update_source_url(req.update_source_url)
        if req.auto_check_update is not None:
            set_auto_check_update(req.auto_check_update)
        if req.disable_animations is not None:
            set_disable_animations(req.disable_animations)
        if req.highlight_repaired_notes is not None:
            set_highlight_repaired_notes(req.highlight_repaired_notes)
        if req.language is not None:
            set_default_language(req.language)
        if req.advanced_transcribe is not None:
            set_advanced_transcribe_params(req.advanced_transcribe)
        extra: dict[str, Any] = {}
        if req.theme is not None:
            extra["theme"] = req.theme
        if req.soundfont is not None:
            extra["soundfont"] = req.soundfont
        if extra:
            update_app_settings(extra)
        return get_settings()

    @app.post("/api/soundfont/validate", dependencies=[auth])
    def post_validate_soundfont(req: SoundfontValidateReq) -> dict[str, Any]:
        raw_path = (req.path or "").strip()
        target = pathlib.Path(raw_path).expanduser() if raw_path else DEFAULT_SOUNDFONT
        ok, message = validate_soundfont(target)
        return {
            "ok": bool(ok),
            "message": str(message),
            "resolved_path": str(target),
        }

    @app.get("/api/cache", dependencies=[auth])
    def get_cache() -> dict[str, Any]:
        report = scan_cache(output_dir=user_output_dir())
        return {
            "total_bytes": report.total_size,
            "total_human": format_size(report.total_size),
            "categories": [
                {
                    "key": st.key,
                    "label": st.label,
                    "size": st.size,
                    "human": format_size(st.size),
                    "count": st.count,
                }
                for st in report.categories.values()
            ],
        }

    @app.post("/api/cache/clean", dependencies=[auth])
    def post_cache_clean(req: CacheCleanReq) -> dict[str, Any]:
        protected: list[pathlib.Path] = []
        with state._lock:
            for s in state.songs.values():
                protected.extend(s.all_rendered_wav_paths())
                if s.backing_wav_path:
                    protected.append(s.backing_wav_path)
                for mid_p in (s.processed_midi_path, s.raw_midi_path, s.edited_midi_path):
                    if mid_p:
                        protected.append(mid_p)
                        protected.append(mid_p.with_name(mid_p.name + ".meta.json"))
                for st in s.stems:
                    if st.path:
                        protected.append(st.path)
        rep = clean_cache(
            categories=req.categories,
            protected_paths=protected,
            output_dir=user_output_dir(),
        )
        return {
            "ok": rep.ok,
            "removed_bytes": rep.removed_bytes,
            "removed_human": format_size(rep.removed_bytes),
            "removed_count": rep.removed_count,
            "stats": get_cache(),
        }

    # ── 更新器与优雅关停 ────────────────────────────────────────────────────
    @app.get("/api/updater/check", dependencies=[auth])
    def updater_check() -> dict[str, Any]:
        try:
            info = check_for_updates(current_version=APP_VERSION)
        except UpdaterError as exc:
            # 503 + 可读 detail：前端据此显示真实原因（限流 / 断网 / 验签失败）
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        state.latest_update_info = info
        return info.to_dict()

    @app.post("/api/updater/download", dependencies=[auth])
    def updater_download() -> dict[str, Any]:
        try:
            info = state.latest_update_info or check_for_updates(current_version=APP_VERSION)
        except UpdaterError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        state.latest_update_info = info
        if is_dev_git_checkout():
            raise HTTPException(status_code=409, detail="检测到开发态 .git 仓库，请使用 git pull 更新")

        state.prepared_update_installer = None

        def _job(ctx):
            stop_ev = threading.Event()

            def _prog(frac: float, stage: str) -> None:
                if ctx.is_cancelled():
                    stop_ev.set()
                ctx.update_progress(frac, stage)

            installer = download_and_verify_update(info, progress_cb=_prog, stop_event=stop_ev)
            state.prepared_update_installer = installer
            return {"installer_path": str(installer), "version": info.latest_version}

        try:
            task = state.runner.submit("update_download", f"下载更新 v{info.latest_version}", _job, key="updater:download")
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.get("/api/updater/status", dependencies=[auth])
    def updater_status() -> dict[str, Any]:
        inst = state.prepared_update_installer
        ready = bool(inst is not None and inst.is_file())
        info = state.latest_update_info
        return {
            "ready": ready,
            "installer_path": str(inst) if ready else None,
            "version": getattr(info, "latest_version", None) if info is not None else None,
        }

    @app.post("/api/updater/prepare", dependencies=[auth])
    def updater_prepare() -> dict[str, Any]:
        if is_dev_git_checkout():
            raise HTTPException(status_code=409, detail="检测到开发态 .git 仓库，禁止原地静默覆盖")
        if state.prepared_update_installer is None or not state.prepared_update_installer.is_file():
            raise HTTPException(status_code=400, detail="尚未下载并通过校验的安装包")
        state.runner.cancel_all()
        state.mm.unload_all()
        return {
            "ready": True,
            "installer_path": str(state.prepared_update_installer),
            "pid": os.getpid(),
        }

    @app.post("/api/shutdown", dependencies=[auth])
    def shutdown_server() -> dict[str, Any]:
        state.runner.stop(timeout=2.0)
        state.mm.unload_all()
        if state.shutdown_cb is not None:
            threading.Timer(0.1, state.shutdown_cb).start()
        return {"ok": True}
