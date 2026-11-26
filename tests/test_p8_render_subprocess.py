"""P8 QProcess 独立子进程 MIDI 渲染回归。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p8_render_subprocess.py

覆盖：
- 1800+ 音符压力渲染的实测耗时验收与 WAV 产物校验；
- 中途 ``kill()`` 立即回收、主线程保持响应（不卡死）；
- 同参数重复提交命中桥缓存秒切（不再拉起子进程）；
- 异常音符清洗（超长音符截断 12s、同时复音上限 96）。
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import threading
import time

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mido  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env, resolve_soundfont  # noqa: E402
from midi_ai.core.render_worker import MAX_NOTE_SECONDS, sanitize_midi  # noqa: E402
from midi_ai.gui.render_bridge import RenderBridge  # noqa: E402


def _tick_seconds(tick: int, ticks_per_beat: int = 480) -> float:
    """固定 120 BPM（500000 µs/拍）下 tick → 秒。"""
    return tick / ticks_per_beat * 0.5


def _busy_midi(
    path: pathlib.Path,
    notes: int = 1800,
    seconds: float = 20.0,
    chord_size: int = 12,
) -> pathlib.Path:
    """生成高密度重叠 MIDI：和弦密集排布，持续 20s。"""
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))

    chords = (notes + chord_size - 1) // chord_size
    step_ticks = max(1, int((seconds * tpb / 0.5) / max(1, chords)))
    note_len_ticks = int(step_ticks * 1.5)

    events: list[tuple[int, int, object]] = []
    order = 0
    cursor = 0
    made = 0
    for c in range(chords):
        start = cursor
        for k in range(chord_size):
            if made >= notes:
                break
            pitch = 48 + ((c * chord_size + k) % 36)
            events.append((start, order, mido.Message("note_on", note=pitch, velocity=64, channel=0)))
            order += 1
            events.append((start + note_len_ticks, order, mido.Message("note_off", note=pitch, velocity=0, channel=0)))
            order += 1
            made += 1
        cursor += step_ticks
    events.sort(key=lambda item: item[0])
    prev = 0
    for tick, _order, msg in events:
        msg.time = tick - prev
        prev = tick
        track.append(msg)
    mid.save(str(path))
    return path


def _run_ticket(app, bridge: RenderBridge, ticket, timeout: float = 180.0):
    """工作线程等待 ticket，主线程泵事件（与真实工作台一致）。"""
    box: dict = {}

    def runner() -> None:
        try:
            box["result"] = ticket.wait(timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            box["error"] = exc

    started = time.monotonic()
    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout + 20.0
    while thread.is_alive() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    thread.join(5.0)
    elapsed = time.monotonic() - started
    if "error" in box:
        raise box["error"]
    assert "result" in box, "渲染在超时前没有完成"
    return box["result"], elapsed


def test_sanitize_long_note_and_polyphony(tmp: pathlib.Path) -> None:
    """异常音符清洗：超长音符截到 12s；同一时刻最多 96 个复音。"""
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))

    events: list[tuple[int, object]] = []
    # 300 个音符同一时刻起音（超过复音上限；用「通道+音高」保证是不同音符）
    for i in range(300):
        pitch = 40 + (i // 16)
        channel = i % 16
        events.append(
            (0, mido.Message("note_on", note=pitch, velocity=80, channel=channel))
        )
        events.append(
            (tpb, mido.Message("note_off", note=pitch, velocity=0, channel=channel))
        )
    # 1 个 60 秒超长音符（错开起音时刻，确保它本身能进入清洗逻辑）
    events.append((tpb * 2, mido.Message("note_on", note=72, velocity=80, channel=0)))
    events.append((tpb * 122, mido.Message("note_off", note=72, velocity=0, channel=0)))
    events.sort(key=lambda item: item[0])
    prev = 0
    for tick, msg in events:
        msg.time = tick - prev
        prev = tick
        track.append(msg)
    src = tmp / "dirty.mid"
    mid.save(str(src))

    sanitized = sanitize_midi(src, tmp / "clean.mid")
    clean = mido.MidiFile(str(sanitized))

    note_ons = 0
    active: dict[tuple[int, int], int] = {}
    durations: list[float] = []
    for tr in clean.tracks:
        tick = 0
        active = {}
        for msg in tr:
            tick += int(msg.time)
            if msg.type == "note_on" and int(msg.velocity) > 0:
                note_ons += 1
                active[(int(msg.channel), int(msg.note))] = tick
            elif msg.type == "note_off" or (
                msg.type == "note_on" and int(msg.velocity) == 0
            ):
                start = active.pop((int(msg.channel), int(msg.note)), None)
                if start is not None:
                    durations.append(_tick_seconds(tick - start, tpb))
    assert note_ons == 97, f"超限复音没有被裁剪：{note_ons}"
    capped = [d for d in durations if d >= MAX_NOTE_SECONDS - 0.05]
    assert capped, f"超长音符没有截断到 {MAX_NOTE_SECONDS}s：{max(durations):.2f}s"
    assert max(capped) <= MAX_NOTE_SECONDS + 0.05, max(capped)
    print(
        f"  P8-T0 清洗：300 复音→{note_ons}；60s 长音截断为 {max(capped):.2f}s：PASS"
    )


def test_render_pressure_cache_cancel(app, tmp: pathlib.Path) -> None:
    soundfont = resolve_soundfont(None)
    assert pathlib.Path(soundfont).is_file(), soundfont
    bridge = RenderBridge()
    params = {
        "soundfont": str(soundfont),
        "sample_rate": 44100,
        "target_peak": 0.95,
    }

    # --------------------------------------------- 1800+ 音符压力渲染
    busy = _busy_midi(tmp / "busy.mid", notes=1800, seconds=20.0)
    out = tmp / "busy.wav"
    ticket = bridge.submit("render", {**params, "midi": str(busy), "out": str(out)})
    result, elapsed = _run_ticket(app, bridge, ticket, timeout=180.0)
    assert out.is_file(), "压力渲染没有产出 WAV"
    assert out.stat().st_size > 100_000, out.stat().st_size
    assert result.get("outs") == [str(out)], result
    assert elapsed < 180.0, elapsed
    print(
        f"  P8-T1 1800 音符子进程渲染：{elapsed:.2f}s，"
        f"WAV {out.stat().st_size / 1e6:.2f} MB：PASS"
    )

    # ------------------------------------------------- 缓存秒切
    ticket2 = bridge.submit("render", {**params, "midi": str(busy), "out": str(out)})
    _, elapsed2 = _run_ticket(app, bridge, ticket2, timeout=30.0)
    assert elapsed2 < 1.0, f"缓存命中不是秒切：{elapsed2:.3f}s"
    assert bridge.cache_hits == 1, bridge.cache_hits
    assert bridge.spawned == 1, f"缓存命中又拉起了子进程：{bridge.spawned}"
    print(f"  P8-T2 同参数二次渲染命中缓存：{elapsed2 * 1000:.0f} ms：PASS")

    # ------------------------------------------------- 中途取消立即终止
    huge = _busy_midi(tmp / "huge.mid", notes=9000, seconds=180.0)
    out_huge = tmp / "huge.wav"
    bridge2 = RenderBridge()
    ticket3 = bridge2.submit(
        "render", {**params, "midi": str(huge), "out": str(out_huge)}
    )
    box: dict = {}

    def runner() -> None:
        try:
            box["result"] = ticket3.wait(timeout=120.0)
        except Exception as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()

    # 主线程响应性验证：渲染期间持续泵事件，统计 1s 内循环次数
    loops = 0
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        app.processEvents()
        loops += 1
        time.sleep(0.002)
    assert loops > 50, f"主线程在渲染期间被卡住：1s 只跑了 {loops} 次事件循环"

    cancelled_at = time.monotonic()
    bridge2.cancel(ticket3)
    assert _join_pumping(app, thread, 10.0), "kill 后工作线程仍未返回"
    assert time.monotonic() - cancelled_at < 4.0, "kill 回收耗时过长"
    settle_until_idle(app, bridge2)
    assert not bridge2.busy, "取消后桥仍处于 busy"
    assert isinstance(box.get("error"), Exception), box
    print(
        f"  P8-T3 主线程 1s 事件循环 {loops} 次；"
        f"cancel 后 {time.monotonic() - cancelled_at:.2f}s 回收：PASS"
    )

    bridge.kill_all()
    bridge2.kill_all()


def _join_pumping(app, thread: threading.Thread, timeout: float) -> bool:
    """等待线程的同时泵事件循环（渲染完成/退出信号靠主线程投递）。"""
    deadline = time.monotonic() + timeout
    while thread.is_alive() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    return not thread.is_alive()


def settle_until_idle(app, bridge: RenderBridge, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and bridge.busy:
        app.processEvents()
        time.sleep(0.01)


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p8_render_"))
    try:
        test_sanitize_long_note_and_polyphony(tmp)
        test_render_pressure_cache_cancel(app, tmp)
    finally:
        pass
    print("\nP8 ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
