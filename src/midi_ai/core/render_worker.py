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
import pathlib
import sys

#: 合成分块大小（秒）：既保证进度刷新 / 取消响应足够及时，又减少 Python 循环开销。
RENDER_CHUNK_SECONDS = 2.0

#: 同时发声复音上限（TinySoundFont max_voices，落在需求要求的 64~96 区间）。
MAX_POLYPHONY = 96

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
            if msg.type == "set_tempo":
                found.append((tick, int(msg.tempo)))
        if found:
            changes: list[tuple[int, int]] = [(0, 500000)]
            for t, tempo in sorted(found):
                if t == 0:
                    changes[0] = (0, tempo)
                else:
                    changes.append((t, tempo))
            return changes
    return [(0, 500000)]


def _tick_seconds(tick: int, changes: list[tuple[int, int]], tpb: int) -> float:
    sec = 0.0
    prev_tick = 0
    tempo = changes[0][1]
    for change_tick, change_tempo in changes:
        if change_tick >= tick:
            break
        sec += (change_tick - prev_tick) / tpb * (tempo / 1e6)
        prev_tick = change_tick
        tempo = change_tempo
    sec += (tick - prev_tick) / tpb * (tempo / 1e6)
    return sec


def _tick_after_seconds(
    start: int, seconds: float, changes: list[tuple[int, int]], tpb: int
) -> int:
    """从 ``start`` 起经过 ``seconds`` 秒对应的 tick。"""
    remaining = float(seconds)
    pos = int(start)
    idx = 0
    for i, (change_tick, _tempo) in enumerate(changes):
        if change_tick <= pos:
            idx = i
    while True:
        tempo = changes[idx][1]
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

    * 同一时刻同时在音的音符数超过 ``max_polyphony``：丢弃多余的 note_on；
    * 单个音符时长超过 ``max_note_seconds``：在其 12 秒处补一个 note_off 截断。

    时间轴（其它事件、速度）保持不变；调用方渲染清洗后的文件即可。
    """
    import copy  # noqa: PLC0415

    import mido  # noqa: PLC0415

    src = pathlib.Path(src)
    if dst is None:
        dst = src.with_name(src.stem + ".sanitized.mid")
    dst = pathlib.Path(dst)

    mid = mido.MidiFile(str(src))
    tpb = int(mid.ticks_per_beat) or 480
    changes = _build_tempo_changes(mid)

    new_tracks = []
    for track in mid.tracks:
        events: list[tuple[int, int, object]] = []  # (abs_tick, order, msg)
        tick = 0
        order = 0
        active: dict[tuple[int, int], int] = {}
        for msg in track:
            tick += int(msg.time)
            m = copy.copy(msg)
            is_note_on = m.type == "note_on" and int(getattr(m, "velocity", 0)) > 0
            is_note_off = m.type == "note_off" or (
                m.type == "note_on" and int(getattr(m, "velocity", 0)) == 0
            )
            if is_note_on:
                key = (int(m.channel), int(m.note))
                if len(active) >= max_polyphony:
                    continue  # 复音超限：丢弃这个音符
                active[key] = tick
                events.append((tick, order, m))
                order += 1
            elif is_note_off:
                key = (int(m.channel), int(m.note))
                start = active.pop(key, None)
                if start is not None:
                    duration = _tick_seconds(tick, changes, tpb) - _tick_seconds(
                        start, changes, tpb
                    )
                    if duration > max_note_seconds:
                        cut = _tick_after_seconds(
                            start, max_note_seconds, changes, tpb
                        )
                        off = copy.copy(m)
                        off.velocity = 0
                        events.append((cut, order, off))
                        order += 1
                events.append((tick, order, m))
                order += 1
            else:
                events.append((tick, order, m))
                order += 1

        events.sort(key=lambda item: item[0])  # 稳定排序：同 tick 保持原顺序
        new_track = mido.MidiTrack()
        prev = 0
        for abs_tick, _order, msg in events:
            msg.time = max(0, int(abs_tick) - prev)
            prev = int(abs_tick)
            new_track.append(msg)
        new_tracks.append(new_track)

    mid.tracks = new_tracks
    dst.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(dst))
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
    parser.add_argument("--target-peak", type=float, default=0.95)
    parser.add_argument("--max-gain", type=float, default=64.0)
    parser.add_argument("--target-rms-dbfs", type=float, default=-13.0)
    parser.add_argument("--max-gain-db", type=float, default=36.0)
    parser.add_argument("--limiter-knee", type=float, default=0.75)
    parser.add_argument("--limiter-ceiling", type=float, default=0.95)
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
    try:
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

            # 渲染前清洗异常音符（超长音符 / 极端重叠），再交给 TinySoundFont。
            sanitized = sanitize_midi(
                midi,
                out.with_name(out.stem + ".sanitized.mid"),
                max_note_seconds=args.max_note_seconds,
                max_polyphony=args.max_polyphony,
            )
            try:
                renderer.target_peak = float(
                    entry.get("target_peak") or args.target_peak
                )
                renderer.render(
                    sanitized,
                    out,
                    progress_cb=_progress,
                    cancel_cb=None,
                    chunk_frames=chunk_frames,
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
    except Exception as exc:  # noqa: BLE001 - 必须把失败回传主进程
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
