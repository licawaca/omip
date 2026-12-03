"""FastAPI 全量 REST 路由（工作台、分离、转写、后处理、渲染、导出、模型中心、设置、更新器）。"""

from __future__ import annotations

import gc
import os
import pathlib
import platform
import shutil
import threading
import time
import uuid
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..config import (
    APP_VERSION,
    DEFAULT_SOUNDFONT,
    MODEL_DOWNLOAD_SOURCES,
    MODEL_MIN_TIER,
    MODEL_WEIGHT_RELATIVE,
    SEPARATION_MODELS,
    _resolve_model_key,
    auto_check_update_enabled,
    default_advanced_transcribe_params,
    default_device_pref,
    default_separation_model,
    default_transcription_engine,
    delete_hf_token,
    disable_animations_enabled,
    find_model_weight,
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
    set_default_separation_model,
    set_default_transcription_engine,
    set_disable_animations,
    set_model_root_dir,
    set_update_source_url,
    set_user_output_dir,
    update_app_settings,
    update_source_url,
    user_output_dir,
)
from ..core.audio import probe_audio, waveform_peaks
from ..core.bpm import detect_bpm
from ..core.cache import clean_cache, format_size, scan_cache
from ..core.gpu import (
    empty_cache,
    gpu_stats,
    hardware_tier_summary,
    recommend_vram_tier,
    recommended_bundle,
)
from ..core.midi_project import MidiProject, export_midi
from ..core.model_download import download_model
from ..core.piano_engines.muscriptor_engine import (
    _is_muscriptor_package_installed,
    get_muscriptor_status,
    install_muscriptor_runtime,
    test_muscriptor_connectivity,
)
from ..core.playback import MIDI_RENDER_VERSION, MidiRenderer, validate_soundfont
from ..core.postprocess import PostprocessParams, parse_quantize_grid, process_project
from ..core.separation import (
    allowed_transcribe_sources,
    analyze_stems_for_piano,
    recommended_transcribe_source,
    separate_audio,
    stem_model_note,
)
from ..core.task_runner import TaskConflict
from ..core.transcription import TranscribeParams, available_transcribers, get_transcriber
from ..core.updater import (
    check_for_updates,
    download_and_verify_update,
    is_dev_git_checkout,
)
from ..logging_setup import get_logger
from .app import ServerState, SongEntry, require_auth

log = get_logger("server.routes")


class ImportSongsReq(BaseModel):
    paths: list[str] = Field(min_length=1)


class BpmReq(BaseModel):
    bpm: float | None = None
    detect: bool = False


class SeparateReq(BaseModel):
    model_key: str | None = None
    device: str = "auto"


class TranscribeReq(BaseModel):
    engine: str = "ensemble_pro"
    source: str = "original"
    device: str = "auto"
    segment_hop: float = 8.0
    muscriptor_instruments: list[str] = Field(default_factory=lambda: ["acoustic_piano"])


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


class RenderReq(BaseModel):
    soundfont: str | None = None


class ExportMidiReq(BaseModel):
    out_path: str
    merged: bool = False


class ExportStemReq(BaseModel):
    stem_key: str
    out_path: str


class HfTokenReq(BaseModel):
    token: str


class TestMuscriptorReq(BaseModel):
    token: str | None = None


class SettingsUpdateReq(BaseModel):
    model_dir: str | None = None
    output_dir: str | None = None
    device: str | None = None
    separation_model: str | None = None
    transcription_engine: str | None = None
    update_source_url: str | None = None
    auto_check_update: bool | None = None
    disable_animations: bool | None = None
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


def register_routes(app: FastAPI, state: ServerState) -> None:
    auth = Depends(require_auth(state))
    download_stops: dict[str, threading.Event] = {}

    @app.get("/api/system/info", dependencies=[auth])
    def system_info() -> dict[str, Any]:
        stats = gpu_stats()
        tier = recommend_vram_tier("auto")
        return {
            "version": APP_VERSION,
            "cpu_name": _detect_cpu_name(),
            "gpu": {
                "available": stats.available,
                "name": stats.name,
                "total_mib": stats.total_mib,
                "used_mib": stats.used_mib,
                "torch_allocated_mib": stats.torch_allocated_mib,
                "torch_reserved_mib": stats.torch_reserved_mib,
                "summary": hardware_tier_summary("auto", info=tier),
                "tier": tier,
            },
            "bundle": recommended_bundle(tier["tier"]),
            "transcribers": [{"key": k, "name": n} for k, n in available_transcribers()],
            "separation_models": [
                {"key": k, "label": lbl, "backend": b, "min_tier": mt}
                for k, lbl, b, mt in SEPARATION_MODELS
            ],
            "is_dev_git": is_dev_git_checkout(),
        }

    # ── 曲目与工作台 ────────────────────────────────────────────────────────
    @app.post("/api/songs/import", dependencies=[auth])
    def import_songs(req: ImportSongsReq) -> dict[str, Any]:
        added: list[dict[str, Any]] = []
        for raw_p in req.paths:
            p = pathlib.Path(raw_p)
            if not p.is_file():
                continue
            info = probe_audio(p)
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
        return {"songs": added}

    @app.get("/api/songs", dependencies=[auth])
    def list_songs() -> dict[str, Any]:
        with state._lock:
            entries = [state.songs[sid] for sid in state.song_order if sid in state.songs]
        return {"songs": [entry.to_summary(state) for entry in entries]}

    @app.delete("/api/songs/{song_id}", dependencies=[auth])
    def delete_song(song_id: str) -> dict[str, Any]:
        with state._lock:
            if song_id not in state.songs:
                raise HTTPException(status_code=404, detail="曲目不存在")
            state.songs.pop(song_id, None)
            state.song_order = [s for s in state.song_order if s != song_id]
        return {"ok": True}

    @app.get("/api/songs/{song_id}/waveform", dependencies=[auth])
    def song_waveform(song_id: str, buckets: int = 1200) -> dict[str, Any]:
        song = _get_song(state, song_id)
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
        if req.detect:
            est = detect_bpm(song.path)
            song.bpm_detected = est.bpm
            song.bpm_confidence = est.confidence
            song.bpm_alternatives = list(est.alternatives)
        if req.bpm is not None:
            bpm_val = max(20.0, min(400.0, float(req.bpm)))
            song.bpm_user = bpm_val
            if song.processed_project is not None:
                song.processed_project.tempo = bpm_val
            if song.raw_project is not None:
                song.raw_project.tempo = bpm_val
        return song.to_summary(state)

    @app.post("/api/songs/{song_id}/separate", dependencies=[auth])
    def start_separate(song_id: str, req: SeparateReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        model_key = req.model_key or default_separation_model()
        eff_device = default_device_pref() if req.device == "auto" else req.device

        def _job(ctx):
            out_dir = user_output_dir() / "stems" / song.id
            stems = separate_audio(
                song.path,
                out_dir,
                model_key=model_key,
                device=eff_device,
                progress_cb=ctx.update_progress,
                cancel_cb=ctx.is_cancelled,
                model_manager=state.mm,
            )
            song.stems = stems
            for st in stems:
                state.register_media(st.path, bump_version=True)
            song.sep_model = model_key
            song.status = "separated"
            return song.to_summary(state)

        try:
            task = state.runner.submit(
                "separate",
                f"音轨分离：{song.name}",
                _job,
                key=f"{song.id}:separate",
                meta={"song_id": song.id, "operation": "separate", "model_key": model_key},
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.post("/api/songs/{song_id}/transcribe", dependencies=[auth])
    def start_transcribe(song_id: str, req: TranscribeReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        allowed = allowed_transcribe_sources(song.stems)
        source = req.source if req.source in allowed else "original"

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
            params = TranscribeParams(
                device=eff_device,
                segment_size=float(adv.get("segment_size", 16.0)),
                segment_hop=eff_hop,
                discard_second_half=bool(adv.get("discard_second_half", False)),
                merge_incomplete=bool(adv.get("merge_incomplete", True)),
                onset_threshold=float(adv.get("onset_threshold", 0.5)),
                frame_threshold=float(adv.get("frame_threshold", 0.3)),
                minimum_note_length=float(adv.get("minimum_note_length", 60.0)),
                muscriptor_instruments=tuple(req.muscriptor_instruments or ["acoustic_piano"]),
            )
            def _trans_prog(frac: float, stage: str) -> None:
                if ctx.is_cancelled():
                    return
                eff = max(0.0, min(1.0, float(frac))) * 0.86
                ctx.update_progress(eff, stage)

            transcriber = get_transcriber(req.engine, state.mm)
            raw_proj = transcriber.transcribe(
                in_audio,
                raw_mid,
                params,
                progress_cb=_trans_prog,
                cancel_cb=ctx.is_cancelled,
            )
            if song.bpm_user:
                raw_proj.tempo = song.bpm_user
            proc_proj = process_project(raw_proj, song.postprocess_params)
            proc_proj.save(proc_mid)
            song.raw_project = raw_proj
            song.processed_project = proc_proj
            song.raw_midi_path = raw_mid
            song.processed_midi_path = proc_mid
            song.transcribe_engine = req.engine
            song.transcribe_source = source
            song.status = "transcribed"

            sf = resolve_soundfont(None)
            if sf is not None and sf.is_file():
                wav_out = out_base / f"{song.id}_preview_{MIDI_RENDER_VERSION}.wav"
                try:
                    ctx.update_progress(0.88, "自动渲染 MIDI 钢琴试听音频...")
                    renderer = MidiRenderer(soundfont_path=sf)
                    renderer.render_project(
                        proc_proj,
                        wav_out,
                        progress_cb=lambda f, s: ctx.update_progress(
                            0.88 + 0.12 * max(0.0, min(1.0, float(f))), s
                        ),
                        cancel_cb=ctx.is_cancelled,
                        force=True,
                    )
                    mid = state.register_media(wav_out, bump_version=True)
                    song.rendered_wav_path = wav_out
                    song.rendered_media_id = mid
                except Exception as exc:
                    if exc.__class__.__name__ == "TaskCancelled":
                        raise
                    log.warning("转写后自动渲染 MIDI 试听跳过：%s", exc)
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
        proj = song.processed_project or song.raw_project
        if proj is None:
            raise HTTPException(status_code=404, detail="该曲目尚未完成转写")
        return {
            "song_id": song_id,
            "engine": song.transcribe_engine,
            "source": song.transcribe_source,
            "postprocess_params": song.postprocess_params.__dict__,
            "project": _serialize_project(proj),
        }

    @app.post("/api/songs/{song_id}/postprocess", dependencies=[auth])
    def apply_postprocess(song_id: str, req: PostprocessReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        if song.raw_project is None:
            raise HTTPException(status_code=404, detail="该曲目尚无原始转写结果")
        eff_tempo = float(song.bpm_user or song.raw_project.tempo or song.bpm_detected or 120.0)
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
        song.postprocess_params = params
        proc = process_project(song.raw_project, params, tempo=eff_tempo)
        if song.bpm_user:
            proc.tempo = song.bpm_user
        out_base = user_output_dir()
        out_mid = out_base / f"{song.id}_{song.transcribe_engine or 'midi'}.mid"
        proc.save(out_mid)
        song.processed_project = proc
        song.processed_midi_path = out_mid
        if song.rendered_wav_path is not None:
            try:
                song.rendered_wav_path.unlink(missing_ok=True)
            except OSError:
                pass
        song.rendered_wav_path = None
        song.rendered_media_id = ""

        render_task_dict: dict[str, Any] | None = None
        sf = resolve_soundfont(None)
        if sf is not None and sf.is_file():
            wav_out = out_base / f"{song.id}_preview_{MIDI_RENDER_VERSION}.wav"

            def _auto_render_job(ctx):
                renderer = MidiRenderer(soundfont_path=sf)
                renderer.render_project(
                    proc,
                    wav_out,
                    progress_cb=ctx.update_progress,
                    cancel_cb=ctx.is_cancelled,
                    force=True,
                )
                mid = state.register_media(wav_out, bump_version=True)
                song.rendered_wav_path = wav_out
                song.rendered_media_id = mid
                return {
                    "song_id": song.id,
                    "wav_path": str(wav_out),
                    "media_url": state.sign_media_url(mid),
                    "stats": renderer.last_render_stats,
                }

            try:
                r_task = state.runner.submit(
                    "render",
                    f"刷新试听：{song.name}",
                    _auto_render_job,
                    key=f"{song.id}:render",
                    meta={"song_id": song.id, "operation": "render"},
                )
                render_task_dict = r_task.to_dict()
            except TaskConflict:
                pass

        return {
            "song_id": song_id,
            "note_count": proc.note_count,
            "project": _serialize_project(proc),
            "render_task": render_task_dict,
        }

    @app.post("/api/songs/{song_id}/render", dependencies=[auth])
    def render_song_preview(song_id: str, req: RenderReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.processed_project or song.raw_project
        if proj is None:
            raise HTTPException(status_code=404, detail="无可渲染的 MIDI 结果")
        sf = resolve_soundfont(req.soundfont)
        if sf is None or not sf.is_file():
            raise HTTPException(status_code=400, detail="未找到可用的 SoundFont 音色库 (.sf2)")
        wav_out = user_output_dir() / f"{song.id}_preview_{MIDI_RENDER_VERSION}.wav"

        def _job(ctx):
            renderer = MidiRenderer(soundfont_path=sf)
            renderer.render_project(
                proj,
                wav_out,
                progress_cb=ctx.update_progress,
                cancel_cb=ctx.is_cancelled,
                force=True,
            )
            mid = state.register_media(wav_out, bump_version=True)
            song.rendered_wav_path = wav_out
            song.rendered_media_id = mid
            return {
                "song_id": song.id,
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
                meta={"song_id": song.id, "operation": "render"},
            )
        except TaskConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"task": task.to_dict()}

    @app.post("/api/songs/{song_id}/export/midi", dependencies=[auth])
    def export_song_midi(song_id: str, req: ExportMidiReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        proj = song.processed_project or song.raw_project
        if proj is None:
            raise HTTPException(status_code=404, detail="无可导出的 MIDI")
        target = proj
        if req.merged and len(proj.tracks) > 1:
            target = MidiProject(
                tracks=[proj.merge_all(name=song.name)],
                tempo=proj.tempo,
                ticks_per_beat=proj.ticks_per_beat,
                name=song.name,
            )
        out = export_midi(target, req.out_path)
        return {"ok": True, "path": str(out), "note_count": target.note_count}

    @app.post("/api/songs/{song_id}/export/stem", dependencies=[auth])
    def export_song_stem(song_id: str, req: ExportStemReq) -> dict[str, Any]:
        song = _get_song(state, song_id)
        stem = next((s for s in song.stems if s.key == req.stem_key), None)
        if stem is None:
            raise HTTPException(status_code=404, detail=f"未找到音轨：{req.stem_key}")
        from ..core.separation import export_stem  # noqa: PLC0415

        out = export_stem(stem.path, req.out_path)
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
                "min_tier": MODEL_MIN_TIER.get(key, "cpu"),
                "ready": ready,
                "total_bytes": total_bytes,
                "partial_bytes": 0 if ready else model_partial_bytes(key),
                "requires_token": bool(spec.get("requires_token")),
                "license": spec.get("license", ""),
                "note": spec.get("note", ""),
                "files": [str(p) for p in model_required_files(key)],
            }
            if key == "muscriptor_medium":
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
                if key == "muscriptor_medium":
                    ctx.update_progress(max(0.0, min(1.0, float(frac))) * 0.92, stage)
                else:
                    ctx.update_progress(frac, stage)

            try:
                outcome = download_model(key, progress=_prog, stop_event=stop_ev)
                if key == "muscriptor_medium" and not _is_muscriptor_package_installed():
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
        return test_muscriptor_connectivity(token=req.token)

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
                if s.rendered_wav_path:
                    protected.append(s.rendered_wav_path)
                if s.processed_midi_path:
                    protected.append(s.processed_midi_path)
                if s.raw_midi_path:
                    protected.append(s.raw_midi_path)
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
        info = check_for_updates(current_version=APP_VERSION)
        state.latest_update_info = info
        return info.to_dict()

    @app.post("/api/updater/download", dependencies=[auth])
    def updater_download() -> dict[str, Any]:
        info = state.latest_update_info or check_for_updates(current_version=APP_VERSION)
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
