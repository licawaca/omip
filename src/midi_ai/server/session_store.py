"""工作台会话状态持久化（重启或强制清理 Python 后端后自动恢复歌单、分轨与修音成果）。"""

from __future__ import annotations

import copy
import json
import os
import pathlib
import threading
from typing import TYPE_CHECKING, Any

from ..config import user_data_dir
from ..core.midi_project import ChordEvent, MidiProject, TempoEvent, TimeSignatureEvent
from ..core.postprocess import PostprocessParams
from ..core.separation import Stem
from ..logging_setup import get_logger

if TYPE_CHECKING:
    from .app import ServerState, SongEntry

log = get_logger("server.session")

SESSION_SCHEMA_VERSION = 1


def default_session_path() -> pathlib.Path:
    return user_data_dir() / "session_state.json"


def _meta_sidecar_path(midi_path: pathlib.Path) -> pathlib.Path:
    return midi_path.with_name(midi_path.name + ".meta.json")


def save_project_meta(proj: MidiProject | None, midi_path: pathlib.Path | None) -> None:
    """将 MidiProject 中标准 MIDI 不直接保存的 votes/confidence/hand/finger/轨色与和弦拍点元数据写入 `.meta.json`。"""
    if proj is None or midi_path is None:
        return
    meta_path = _meta_sidecar_path(midi_path)
    tracks_meta: list[list[list[Any]]] = []
    track_colors: list[str] = []
    track_sources: list[str] = []
    has_non_default = False
    for tr in proj.tracks:
        cur_color = str(getattr(tr, "color", "") or "")
        norm_color = "#5b9dff" if (not cur_color or cur_color == "#8e8e98") else cur_color
        track_colors.append(norm_color)
        track_sources.append(str(getattr(tr, "source", "") or ""))
        if norm_color != "#5b9dff":
            has_non_default = True
        row: list[list[Any]] = []
        for n in tr.notes:
            v = int(getattr(n, "votes", 0))
            c = round(float(getattr(n, "confidence", 1.0)), 3)
            h = str(getattr(n, "hand", "") or "")
            f = int(getattr(n, "finger", 0) or 0)
            if v != 0 or c < 0.999 or h or f:
                has_non_default = True
            if f:
                row.append([v, c, h, f])
            elif h:
                row.append([v, c, h])
            else:
                row.append([v, c])
        tracks_meta.append(row)

    tempo_map_meta = [
        [round(float(e.time), 4), round(float(e.bpm), 2)]
        for e in getattr(proj, "tempo_map", []) or []
    ]
    ts_meta = [
        [round(float(e.time), 4), int(e.numerator), int(e.denominator)]
        for e in getattr(proj, "time_signatures", []) or []
    ]
    beats_meta = [round(float(b), 4) for b in getattr(proj, "beats", []) or []]
    downbeats_meta = [round(float(d), 4) for d in getattr(proj, "downbeats", []) or []]
    chords_meta = [
        [
            round(float(ch.start), 4),
            round(float(ch.end), 4),
            ch.symbol,
            ch.root,
            ch.quality,
            ch.bass,
        ]
        for ch in getattr(proj, "chords", []) or []
    ]
    if tempo_map_meta or ts_meta or beats_meta or downbeats_meta or chords_meta:
        has_non_default = True

    if not has_non_default:
        try:
            meta_path.unlink(missing_ok=True)
        except OSError:
            pass
        return
    payload: dict[str, Any] = {
        "tracks": tracks_meta,
        "track_colors": track_colors,
        "track_sources": track_sources,
    }
    if tempo_map_meta:
        payload["tempo_map"] = tempo_map_meta
    if ts_meta:
        payload["time_signatures"] = ts_meta
    if beats_meta:
        payload["beats"] = beats_meta
    if downbeats_meta:
        payload["downbeats"] = downbeats_meta
    if chords_meta:
        payload["chords"] = chords_meta

    tmp = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, meta_path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def load_project_with_meta(midi_path: pathlib.Path) -> MidiProject:
    proj = MidiProject.load(midi_path)
    meta_path = _meta_sidecar_path(midi_path)
    if meta_path.is_file():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            tracks_meta = data.get("tracks") or []
            track_colors = data.get("track_colors") or []
            track_sources = data.get("track_sources") or []
            for idx, (tr, row) in enumerate(zip(proj.tracks, tracks_meta)):
                if (
                    idx < len(track_colors)
                    and isinstance(track_colors[idx], str)
                    and track_colors[idx]
                    and track_colors[idx] != "#8e8e98"
                ):
                    tr.color = track_colors[idx]
                if idx < len(track_sources) and isinstance(track_sources[idx], str) and track_sources[idx]:
                    tr.source = track_sources[idx]
                if not isinstance(row, list) or not tr.notes:
                    continue
                if len(row) != len(tr.notes):
                    diff_ratio = abs(len(row) - len(tr.notes)) / max(1, len(tr.notes))
                    if diff_ratio > 0.15:
                        continue
                for note, item in zip(tr.notes, row):
                    if isinstance(item, list) and len(item) >= 2:
                        note.votes = max(0, int(item[0]))
                        note.confidence = max(0.0, min(1.0, float(item[1])))
                        if len(item) >= 3 and isinstance(item[2], str):
                            h = item[2].strip().upper()
                            note.hand = h if h in ("L", "R") else ""
                        if len(item) >= 4:
                            try:
                                fv = int(item[3])
                            except (TypeError, ValueError):
                                fv = 0
                            note.finger = fv if 1 <= fv <= 5 else 0
            if isinstance(data.get("tempo_map"), list):
                proj.tempo_map = [
                    TempoEvent(float(it[0]), float(it[1]))
                    for it in data["tempo_map"]
                    if isinstance(it, list) and len(it) >= 2
                ]
            if isinstance(data.get("time_signatures"), list):
                proj.time_signatures = [
                    TimeSignatureEvent(float(it[0]), int(it[1]), int(it[2]))
                    for it in data["time_signatures"]
                    if isinstance(it, list) and len(it) >= 3
                ]
            if isinstance(data.get("beats"), list):
                proj.beats = [float(b) for b in data["beats"]]
            if isinstance(data.get("downbeats"), list):
                proj.downbeats = [float(d) for d in data["downbeats"]]
            if isinstance(data.get("chords"), list):
                proj.chords = [
                    ChordEvent(
                        float(it[0]),
                        float(it[1]),
                        str(it[2]),
                        str(it[3]) if len(it) > 3 else "",
                        str(it[4]) if len(it) > 4 else "",
                        str(it[5]) if len(it) > 5 else "",
                    )
                    for it in data["chords"]
                    if isinstance(it, list) and len(it) >= 3
                ]
        except Exception:  # noqa: BLE001
            pass
    return proj


def _serialize_postprocess(p: PostprocessParams) -> dict[str, Any]:
    return {
        "remove_short": bool(p.remove_short),
        "min_note_duration": float(p.min_note_duration),
        "merge_overlaps": bool(p.merge_overlaps),
        "merge_gap": float(p.merge_gap),
        "normalize_velocity": bool(p.normalize_velocity),
        "target_velocity": int(p.target_velocity),
        "velocity_floor": int(p.velocity_floor),
        "quantize": bool(p.quantize),
        "quantize_grid": p.quantize_grid,
        "min_pitch": int(p.min_pitch),
        "max_pitch": int(p.max_pitch),
        "prune_ghost_tracks": bool(p.prune_ghost_tracks),
    }


def _deserialize_postprocess(raw: dict[str, Any] | None) -> PostprocessParams:
    if not isinstance(raw, dict):
        return PostprocessParams()
    defaults = PostprocessParams()
    return PostprocessParams(
        remove_short=bool(raw.get("remove_short", defaults.remove_short)),
        min_note_duration=float(raw.get("min_note_duration", defaults.min_note_duration)),
        merge_overlaps=bool(raw.get("merge_overlaps", defaults.merge_overlaps)),
        merge_gap=float(raw.get("merge_gap", defaults.merge_gap)),
        normalize_velocity=bool(raw.get("normalize_velocity", defaults.normalize_velocity)),
        target_velocity=int(raw.get("target_velocity", defaults.target_velocity)),
        velocity_floor=int(raw.get("velocity_floor", defaults.velocity_floor)),
        quantize=bool(raw.get("quantize", defaults.quantize)),
        quantize_grid=raw.get("quantize_grid", defaults.quantize_grid),
        min_pitch=int(raw.get("min_pitch", defaults.min_pitch)),
        max_pitch=int(raw.get("max_pitch", defaults.max_pitch)),
        prune_ghost_tracks=bool(raw.get("prune_ghost_tracks", defaults.prune_ghost_tracks)),
    )


def save_session(state: "ServerState", path: pathlib.Path) -> None:
    """原子保存工作台曲目队列与磁盘产物指针。"""
    with state._lock:
        songs_payload: list[dict[str, Any]] = []
        for sid in state.song_order:
            s = state.songs.get(sid)
            if s is None or s.deleted:
                continue
            songs_payload.append({
                "id": s.id,
                "path": str(s.path),
                "name": s.name,
                "duration": float(s.duration),
                "sample_rate": int(s.sample_rate),
                "channels": int(s.channels),
                "bpm_detected": s.bpm_detected,
                "bpm_confidence": float(s.bpm_confidence),
                "bpm_alternatives": list(s.bpm_alternatives),
                "bpm_user": s.bpm_user,
                "sep_model": s.sep_model,
                "sep_dereverb": bool(getattr(s, "sep_dereverb", False)),
                "dereverb_wav_path": str(getattr(s, "dereverb_wav_path", None) or ""),
                "stems": [
                    {
                        "key": st.key,
                        "name": st.name,
                        "path": str(st.path),
                        "duration": float(st.duration),
                        "sample_rate": int(st.sample_rate),
                        "channels": int(st.channels),
                        "peak_rms": float(st.peak_rms),
                    }
                    for st in s.stems
                ],
                "raw_midi_path": str(s.raw_midi_path) if s.raw_midi_path else "",
                "processed_midi_path": str(s.processed_midi_path) if s.processed_midi_path else "",
                "edited_midi_path": str(s.edited_midi_path) if s.edited_midi_path else "",
                "has_manual_edits": bool(s.has_manual_edits),
                "is_midi_only": bool(s.is_midi_only),
                "rendered_wav_path": str(s.rendered_wav_path) if s.rendered_wav_path else "",
                "rendered_wav_by_mode": {
                    k: str(v)
                    for k, v in (getattr(s, "rendered_wav_by_mode", None) or {}).items()
                    if v
                },
                "midi_revision": int(getattr(s, "midi_revision", 0) or 0),
                "rendered_sf_sig": str(getattr(s, "rendered_sf_sig", "") or ""),
                "backing_wav_path": str(getattr(s, "backing_wav_path", None) or ""),
                "hand_render_mode": str(getattr(s, "hand_render_mode", "both") or "both"),
                "postprocess_params": _serialize_postprocess(s.postprocess_params),
                "transcribe_engine": s.transcribe_engine,
                "transcribe_source": s.transcribe_source,
                "status": s.status,
            })
        payload = {"schema_version": SESSION_SCHEMA_VERSION, "songs": songs_payload}

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        log.warning("保存会话状态失败：%s", exc)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def restore_session(state: "ServerState", path: pathlib.Path) -> int:
    """从磁盘恢复上次会话中仍存在的曲目与分轨/MIDI 成果。"""
    from .app import SongEntry  # noqa: PLC0415

    if not path.is_file():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        log.warning("读取会话状态失败，已忽略：%s", exc)
        return 0

    raw_songs = data.get("songs")
    if not isinstance(raw_songs, list):
        return 0

    restored = 0
    for item in raw_songs:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or "").strip()
        src_str = str(item.get("path") or "").strip()
        if not sid or not src_str:
            continue
        src_path = pathlib.Path(src_str)
        if not src_path.is_file():
            continue

        is_midi_only = bool(item.get("is_midi_only", False))
        media_id = "" if is_midi_only else state.register_media(src_path)

        stems: list[Stem] = []
        for st in item.get("stems") or []:
            if not isinstance(st, dict):
                continue
            sp_str = str(st.get("path") or "").strip()
            if not sp_str:
                continue
            sp = pathlib.Path(sp_str)
            if not sp.is_file():
                continue
            state.register_media(sp)
            stems.append(
                Stem(
                    key=str(st.get("key") or sp.stem),
                    name=str(st.get("name") or sp.stem),
                    path=sp,
                    duration=float(st.get("duration") or 0.0),
                    sample_rate=int(st.get("sample_rate") or 44100),
                    channels=int(st.get("channels") or 2),
                    peak_rms=float(st.get("peak_rms") or 0.0),
                )
            )

        raw_midi_p = pathlib.Path(item["raw_midi_path"]) if item.get("raw_midi_path") else None
        proc_midi_p = pathlib.Path(item["processed_midi_path"]) if item.get("processed_midi_path") else None
        edit_midi_p = pathlib.Path(item["edited_midi_path"]) if item.get("edited_midi_path") else None
        wav_p = pathlib.Path(item["rendered_wav_path"]) if item.get("rendered_wav_path") else None

        raw_proj: MidiProject | None = None
        proc_proj: MidiProject | None = None
        edit_proj: MidiProject | None = None

        if raw_midi_p is not None and raw_midi_p.is_file():
            try:
                raw_proj = load_project_with_meta(raw_midi_p)
            except Exception:
                raw_midi_p = None
        elif is_midi_only:
            try:
                raw_proj = load_project_with_meta(src_path)
            except Exception:
                pass

        if proc_midi_p is not None and proc_midi_p.is_file():
            try:
                proc_proj = load_project_with_meta(proc_midi_p)
            except Exception:
                proc_midi_p = None
        elif is_midi_only and raw_proj is not None:
            proc_proj = copy.deepcopy(raw_proj)

        has_edits = bool(item.get("has_manual_edits", False))
        if edit_midi_p is not None and edit_midi_p.is_file():
            try:
                edit_proj = load_project_with_meta(edit_midi_p)
            except Exception:
                edit_midi_p = None
                has_edits = False
        else:
            has_edits = False

        hand_render_mode = "both"

        rendered_wav_by_mode: dict[str, pathlib.Path] = {}
        rendered_media_by_mode: dict[str, str] = {}
        raw_by_mode = item.get("rendered_wav_by_mode")
        if isinstance(raw_by_mode, dict):
            for mk in ("both", "right", "left"):
                mp_str = str(raw_by_mode.get(mk) or "").strip()
                if not mp_str:
                    continue
                mp = pathlib.Path(mp_str)
                if mp.is_file():
                    rendered_wav_by_mode[mk] = mp
                    rendered_media_by_mode[mk] = state.register_media(mp)

        rendered_mid = ""
        saved_hand_mode = str(item.get("hand_render_mode") or "both").strip().lower()
        if saved_hand_mode == "both" and wav_p is not None and wav_p.is_file():
            rendered_mid = state.register_media(wav_p)
            if "both" not in rendered_wav_by_mode:
                rendered_wav_by_mode["both"] = wav_p
                rendered_media_by_mode["both"] = rendered_mid
        elif "both" in rendered_wav_by_mode:
            wav_p = rendered_wav_by_mode["both"]
            rendered_mid = rendered_media_by_mode["both"]
        else:
            wav_p = None

        backing_wav_p = pathlib.Path(item["backing_wav_path"]) if item.get("backing_wav_path") else None
        backing_mid = ""
        if backing_wav_p is not None and backing_wav_p.is_file():
            backing_mid = state.register_media(backing_wav_p)
        else:
            backing_wav_p = None
        dereverb_wav_p = pathlib.Path(item["dereverb_wav_path"]) if item.get("dereverb_wav_path") else None
        if dereverb_wav_p is not None and not dereverb_wav_p.is_file():
            dereverb_wav_p = None
        sep_dereverb = bool(item.get("sep_dereverb", False))
        midi_revision = int(item.get("midi_revision") or 0)
        rendered_sf_sig = str(item.get("rendered_sf_sig") or "")

        status = str(item.get("status") or "imported")
        if status == "transcribed" and raw_proj is None and proc_proj is None and edit_proj is None:
            status = "separated" if stems else "imported"

        entry = SongEntry(
            id=sid,
            path=src_path,
            name=str(item.get("name") or src_path.stem),
            duration=float(item.get("duration") or 0.0),
            sample_rate=int(item.get("sample_rate") or 44100),
            channels=int(item.get("channels") or 2),
            media_id=media_id,
            bpm_detected=item.get("bpm_detected"),
            bpm_confidence=float(item.get("bpm_confidence") or 0.0),
            bpm_alternatives=[float(x) for x in (item.get("bpm_alternatives") or [])],
            bpm_user=item.get("bpm_user"),
            stems=stems,
            sep_model=str(item.get("sep_model") or ""),
            sep_dereverb=sep_dereverb,
            dereverb_wav_path=dereverb_wav_p,
            raw_project=raw_proj,
            processed_project=proc_proj,
            edited_project=edit_proj,
            raw_midi_path=raw_midi_p,
            processed_midi_path=proc_midi_p,
            edited_midi_path=edit_midi_p,
            has_manual_edits=has_edits,
            is_midi_only=is_midi_only,
            rendered_wav_path=wav_p,
            rendered_media_id=rendered_mid,
            rendered_wav_by_mode=rendered_wav_by_mode,
            rendered_media_by_mode=rendered_media_by_mode,
            midi_revision=midi_revision,
            rendered_sf_sig=rendered_sf_sig,
            backing_wav_path=backing_wav_p,
            backing_media_id=backing_mid,
            hand_render_mode=hand_render_mode,
            postprocess_params=_deserialize_postprocess(item.get("postprocess_params")),
            transcribe_engine=str(item.get("transcribe_engine") or ""),
            transcribe_source=str(item.get("transcribe_source") or "original"),
            status=status,
        )
        with state._lock:
            state.songs[sid] = entry
            if sid not in state.song_order:
                state.song_order.append(sid)
        restored += 1

    if restored:
        log.info("已恢复上次工作台会话：%d 首曲目", restored)
    return restored
