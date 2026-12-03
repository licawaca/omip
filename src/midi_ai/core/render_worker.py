"""MIDI 渲染子进程入口（``pythonw.exe -m midi_ai.core.render_worker``）。

由 ``gui/render_bridge.py`` 用 ``QProcess`` 拉起：主进程只读 stdout 上的 JSON
行（进度 / 完成 / 错误），彻底摆脱 Python GIL 对 Qt 主线程的抢占；切换版本、
重新转写、切歌或关闭软件时主进程直接 ``kill()``，毫秒级回收。

单个任务::

    pythonw.exe -m midi_ai.core.render_worker --midi in.mid --out out.wav \
        --soundfont MuseScore_General.sf3

批量任务（分轨渲染）::

    pythonw.exe -m midi_ai.core.render_worker --manifest jobs.json \
        --soundfont MuseScore_General.sf3

输出行（每行一个 JSON 对象，纯 ASCII）::

    {"type":"progress","fraction":0.42,"stage":"渲染 MIDI 音频"}
    {"type":"item_done","index":0,"out":"track_00.wav"}
    {"type":"done","out":"out.wav","stats":{...}}
    {"type":"error","message":"..."}
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

#: 合成分块大小（秒）：既保证进度刷新 / 取消响应足够及时，又减少 Python 循环开销。
RENDER_CHUNK_SECONDS = 2.0

#: 同时发声复音上限（TinySoundFont max_voices，适配 CC64 延音踏板防偷音）。
MAX_POLYPHONY = 224

#: 单音符最大时长（秒）：更长的音符视为异常（未闭合 note_off / 巨型 sustained
#: pad），截断到该上限，避免单个音符无限占用复音与磁盘空间。
MAX_NOTE_SECONDS = 12.0


def emit(obj: dict) -> None:
    """向 stdout 写一行 JSON（ensure_ascii → 纯 ASCII，兼容 gbk 管道编码）。"""
    sys.stdout.write(json.dumps(obj, ensure_ascii=True) + "\n")
    sys.stdout.flush()


# ----------------------------------------------------------------------
# 异常音符清洗
# ----------------------------------------------------------------------
def _build_tempo_changes(mid) -> list[tuple[int, int]]:
    """取第一条带 set_tempo 的音轨作为全局速度表（缺省 120 BPM）。"""
    for track in mid.tracks:
        found: list[tuple[int, int]] = []
        tick = 0
        for msg in track:
            tick += int(msg.time)
            if msg.type == "set_tempo" and int(getattr(msg, "tempo", 0)) > 0:
                found.append((tick, int(msg.tempo)))
        if found:
            changes: list[tuple[int, int]] = [(0, 500000)]
            for t, tempo in sorted(found, key=lambda pair: pair[0]):
                if t == changes[-1][0]:
                    changes[-1] = (t, tempo)
                else:
                    changes.append((t, tempo))
            return changes
    return [(0, 500000)]


def _tick_seconds(tick: int, changes: list[tuple[int, int]], tpb: int) -> float:
    tpb = max(1, int(tpb))
    sec = 0.0
    prev_tick = 0
    tempo = max(1, int(changes[0][1]))
    for change_tick, change_tempo in changes:
        if change_tick >= tick:
            break
        sec += (change_tick - prev_tick) / tpb * (tempo / 1e6)
        prev_tick = change_tick
        tempo = max(1, int(change_tempo))
    sec += (tick - prev_tick) / tpb * (tempo / 1e6)
    return sec


def _tick_after_seconds(
    start: int, seconds: float, changes: list[tuple[int, int]], tpb: int
) -> int:
    """从 ``start`` 起经过 ``seconds`` 秒对应的 tick。"""
    tpb = max(1, int(tpb))
    remaining = max(0.0, float(seconds))
    pos = int(start)
    idx = 0
    for i, (change_tick, _tempo) in enumerate(changes):
        if change_tick <= pos:
            idx = i
    while True:
        tempo = max(1, int(changes[idx][1]))
        sec_per_tick = tempo / 1e6 / tpb
        next_tick = changes[idx + 1][0] if idx + 1 < len(changes) else None
        if next_tick is None:
            return pos + int(remaining / sec_per_tick)
        ticks_left = next_tick - pos
        secs_left = ticks_left * sec_per_tick
        if secs_left >= remaining:
            return pos + int(remaining / sec_per_tick)
        remaining -= secs_left
        pos = next_tick
        idx += 1


def sanitize_midi(
    src: str | pathlib.Path,
    dst: str | pathlib.Path | None = None,
    max_note_seconds: float = MAX_NOTE_SECONDS,
    max_polyphony: int = MAX_POLYPHONY,
) -> pathlib.Path:
    """清洗异常音符后写出新 MIDI，返回清洗后的路径。

    规则：

    * 跨轨全局同一时刻同时在音的音符数超过 ``max_polyphony``：丢弃多余的 note_on 及其配对 note_off；
    * 单个音符时长超过 ``max_note_seconds``（包括轨尾未闭合音符）：在 12 秒处替换为 note_off 截断。

    时间轴（其它事件、速度）保持不变，且保留 ``end_of_track`` 在轨尾。
    """
    import copy  # noqa: PLC0415

    import mido  # noqa: PLC0415

    src = pathlib.Path(src)
    if dst is None:
        dst = src.with_name(f".{src.stem}.{os.getpid()}.sanitized.mid")
    dst = pathlib.Path(dst)

    mid = mido.MidiFile(str(src))
    tpb = int(mid.ticks_per_beat) or 480
    changes = _build_tempo_changes(mid)

    # 先按 (track_idx, abs_tick) 全局统计复音，确保跨轨 Type 1 也能守住 max_polyphony
    raw_items: list[tuple[int, int, int, object]] = []
    track_end_msgs: list[object | None] = [None] * len(mid.tracks)
    track_max_ticks: list[int] = [0] * len(mid.tracks)
    seq_order = 0
    for ti, track in enumerate(mid.tracks):
        tick = 0
        for msg in track:
            tick += int(msg.time)
            if msg.type == "end_of_track":
                track_end_msgs[ti] = copy.copy(msg)
                continue
            m = copy.copy(msg)
            is_on = m.type == "note_on" and int(getattr(m, "velocity", 0)) > 0
            is_off = m.type == "note_off" or (
                m.type == "note_on" and int(getattr(m, "velocity", 0)) == 0
            )
            prio = 0 if is_off else (2 if is_on else 1)
            raw_items.append((tick, prio, seq_order, (ti, m, is_on, is_off)))
            seq_order += 1
        track_max_ticks[ti] = tick

    raw_items.sort(key=lambda item: (item[0], item[1], item[2]))

    per_track_events: list[list[tuple[int, int, int, object]]] = [
        [] for _ in range(len(mid.tracks))
    ]
    # 全局活跃表：(track_idx, channel, note) -> (start_tick, sample_msg)
    active: dict[tuple[int, int, int], tuple[int, object]] = {}
    out_order = 0

    for tick, _prio, _seq, payload in raw_items:
        ti, m, is_on, is_off = payload
        if is_on:
            key = (ti, int(m.channel), int(m.note))
            if key in active:
                prev_start, prev_msg = active.pop(key)
                dur = _tick_seconds(tick, changes, tpb) - _tick_seconds(prev_start, changes, tpb)
                cut = (
                    _tick_after_seconds(prev_start, max_note_seconds, changes, tpb)
                    if dur > max_note_seconds
                    else tick
                )
                off = mido.Message("note_off", note=int(m.note), velocity=0, channel=int(m.channel))
                per_track_events[ti].append((cut, 0, out_order, off))
                out_order += 1
                track_max_ticks[ti] = max(track_max_ticks[ti], cut)
            if len(active) >= max_polyphony:
                continue
            active[key] = (tick, m)
            per_track_events[ti].append((tick, 2, out_order, m))
            out_order += 1
        elif is_off:
            key = (ti, int(m.channel), int(m.note))
            started = active.pop(key, None)
            if started is None:
                continue  # 丢弃孤立或被复音上限剔除的 note_off，避免误掐新音
            start_tick, _orig_on = started
            duration = _tick_seconds(tick, changes, tpb) - _tick_seconds(start_tick, changes, tpb)
            off_tick = (
                _tick_after_seconds(start_tick, max_note_seconds, changes, tpb)
                if duration > max_note_seconds
                else tick
            )
            off_msg = copy.copy(m)
            off_msg.velocity = 0
            per_track_events[ti].append((off_tick, 0, out_order, off_msg))
            out_order += 1
            track_max_ticks[ti] = max(track_max_ticks[ti], off_tick)
        else:
            per_track_events[ti].append((tick, 1, out_order, m))
            out_order += 1

    # 对仍未闭合的活跃音符统一在 12s（或不超过轨尾后延 12s）处补齐截断 note_off
    for (ti, ch, pitch), (start_tick, _orig_on) in active.items():
        cut = _tick_after_seconds(start_tick, max_note_seconds, changes, tpb)
        off = mido.Message("note_off", note=pitch, velocity=0, channel=ch)
        per_track_events[ti].append((cut, 0, out_order, off))
        out_order += 1
        track_max_ticks[ti] = max(track_max_ticks[ti], cut)

    new_tracks = []
    for ti, evs in enumerate(per_track_events):
        evs.sort(key=lambda item: (item[0], item[1], item[2]))
        new_track = mido.MidiTrack()
        prev = 0
        for abs_tick, _p, _o, msg in evs:
            msg.time = max(0, int(abs_tick) - prev)
            prev = int(abs_tick)
            new_track.append(msg)
        eot = track_end_msgs[ti]
        if eot is not None:
            eot.time = max(0, int(track_max_ticks[ti]) - prev)
            new_track.append(eot)
        new_tracks.append(new_track)

    mid.tracks = new_tracks
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    mid.save(str(tmp_dst))
    os.replace(tmp_dst, dst)
    return dst


# ----------------------------------------------------------------------
# 子进程主流程
# ----------------------------------------------------------------------
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MIDI 渲染子进程")
    parser.add_argument("--soundfont", required=True)
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--tail-seconds", type=float, default=None)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--normalize", action="store_true", default=True)
    parser.add_argument("--no-normalize", dest="normalize", action="store_false")
    parser.add_argument("--target-peak", type=float, default=0.94)
    parser.add_argument("--max-gain", type=float, default=128.0)
    parser.add_argument("--target-rms-dbfs", type=float, default=-11.2)
    parser.add_argument("--max-gain-db", type=float, default=42.0)
    parser.add_argument("--limiter-knee", type=float, default=0.84)
    parser.add_argument("--limiter-ceiling", type=float, default=0.94)
    parser.add_argument("--silence-floor", type=float, default=1e-3)
    parser.add_argument("--max-polyphony", type=int, default=MAX_POLYPHONY)
    parser.add_argument("--max-note-seconds", type=float, default=MAX_NOTE_SECONDS)
    parser.add_argument("--midi")
    parser.add_argument("--out")
    parser.add_argument("--manifest")
    args = parser.parse_args(argv)
    if args.manifest is None and not (args.midi and args.out):
        parser.error("需要 --manifest，或同时提供 --midi 与 --out")
    return args


def _renderer(args: argparse.Namespace):
    from .playback import MidiRenderer  # noqa: PLC0415

    kwargs = {
        "sample_rate": args.sample_rate,
        "gain": args.gain,
        "normalize": args.normalize,
        "target_peak": args.target_peak,
        "max_gain": args.max_gain,
        "target_rms_dbfs": args.target_rms_dbfs,
        "max_gain_db": args.max_gain_db,
        "limiter_knee": args.limiter_knee,
        "limiter_ceiling": args.limiter_ceiling,
        "silence_floor": args.silence_floor,
        "max_polyphony": args.max_polyphony,
    }
    if args.tail_seconds is not None:
        kwargs["tail_seconds"] = args.tail_seconds
    return MidiRenderer(args.soundfont, **kwargs)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parse_args(sys.argv[1:] if argv is None else argv)
        chunk_frames = max(1024, int(RENDER_CHUNK_SECONDS * args.sample_rate))
        renderer = _renderer(args)

        if args.manifest:
            manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
            entries = manifest["entries"]
        else:
            entries = [{"midi": args.midi, "out": args.out, "target_peak": None}]

        total = max(1, len(entries))
        stats: dict[str, dict] = {}
        sf_path = pathlib.Path(args.soundfont)
        sf_mtime = sf_path.stat().st_mtime if sf_path.is_file() else 0.0
        for index, entry in enumerate(entries):
            midi = pathlib.Path(entry["midi"])
            out = pathlib.Path(entry["out"])
            out.parent.mkdir(parents=True, exist_ok=True)
            base = index / total
            span = 1.0 / total

            def _progress(frac: float, stage: str, _b: float = base, _s: float = span):
                emit(
                    {
                        "type": "progress",
                        "fraction": min(1.0, _b + _s * float(frac)),
                        "stage": stage,
                    }
                )

            target_peak = float(
                args.target_peak if entry.get("target_peak") is None else entry.get("target_peak")
            )
            # 先按原 MIDI 与 SoundFont 时间戳判断是否可直接命中缓存，避免每次新建 .sanitized.mid 击穿磁盘缓存
            cache_valid = False
            try:
                if (
                    out.is_file()
                    and out.stat().st_size > 44
                    and midi.is_file()
                    and out.stat().st_mtime >= max(midi.stat().st_mtime, sf_mtime)
                ):
                    cache_valid = True
            except OSError:
                cache_valid = False

            if cache_valid:
                renderer.render(
                    midi,
                    out,
                    progress_cb=_progress,
                    cancel_cb=None,
                    chunk_frames=chunk_frames,
                    target_peak_override=target_peak,
                )
                stats[str(out)] = dict(renderer.last_render_stats)
            else:
                # 渲染前清洗异常音符（超长音符 / 极端重叠），再交给 TinySoundFont。
                sanitized = sanitize_midi(
                    midi,
                    out.with_name(f".{out.name}.{os.getpid()}.sanitized.mid"),
                    max_note_seconds=args.max_note_seconds,
                    max_polyphony=args.max_polyphony,
                )
                try:
                    renderer.render(
                        sanitized,
                        out,
                        progress_cb=_progress,
                        cancel_cb=None,
                        chunk_frames=chunk_frames,
                        target_peak_override=target_peak,
                    )
                    stats[str(out)] = dict(renderer.last_render_stats)
                finally:
                    try:
                        sanitized.unlink()
                    except OSError:
                        pass
            emit({"type": "item_done", "index": index, "out": str(out)})
        emit(
            {
                "type": "done",
                "out": str(entries[-1]["out"]) if entries else "",
                "outs": [str(e["out"]) for e in entries],
                "stats": stats,
                "chunk_seconds": RENDER_CHUNK_SECONDS,
                "max_polyphony": args.max_polyphony,
            }
        )
        return 0
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 2
        emit({"type": "error", "message": f"参数错误 (exit={code})"})
        return code or 2
    except Exception as exc:  # noqa: BLE001 - 必须把失败回传主进程
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
