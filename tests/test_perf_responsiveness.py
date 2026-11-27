# -*- coding: utf-8 -*-
"""性能与主线程响应性专项回归测试。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_perf_responsiveness.py

覆盖点：
- T1 ``note_stats`` 差分数组实现与暴力基准等价，且 6000 音符 / 180s 耗时 < 50ms；
     ``note_summary`` O(N) 轻量统计耗时 < 10ms。
- T2 ``PianoRoll`` 6000 音符（无 set_time_total）冷建 < 150ms、18× 视口回退滚动单帧 < 20ms，
     且在 DPR 1.0 / 1.5 / 2.0 下像素正确可见。
- T3 ``TimelineWaveform`` 同引用 ``set_peaks`` 不丢缓存、局部贴图在 DPR 1.0 / 1.5 / 2.0 下可见。
- T4 ``AudioPlayer._MixerState`` 磁盘读移出锁外：慢磁盘 150ms 阻塞下主线程并发查询
     ``clock_snapshot`` / ``update_gains`` / ``seek_frame`` < 20ms，且 seek 不被旧游标覆盖。
- T5 ``TaskContext.update_progress`` 高频带计数 stage 调用被正确节流，阶段切换与 1.0 必达。
- T6 ``config.load_app_settings`` 与 ``weight_file_complete`` 缓存命中及失效。
- T7 ``ElidedLabel`` 隐藏自动停表、``MainWindow`` 启动不被冷 CUDA 探针同步卡死、
     ``Aria-AMT _get_silent_intervals`` 纯 NumPy 一致性。
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile
import threading
import time

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402

import midi_ai.config as config  # noqa: E402
from midi_ai.app import build_application  # noqa: E402
from midi_ai.core import gpu as gpu_mod  # noqa: E402
from midi_ai.core.aria_amt.transcribe import LEN_MS, _get_silent_intervals  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import ModelManager  # noqa: E402
from midi_ai.core.tasks import Task, TaskContext, TaskManager, TaskSignals  # noqa: E402
from midi_ai.core.transcription_quality import note_stats, note_summary  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.player import AudioSource, _MixerState  # noqa: E402
from midi_ai.gui.render_bridge import RenderBridge, RenderTicket  # noqa: E402
from midi_ai.gui.state import AppState  # noqa: E402
from midi_ai.gui.style import COLORS  # noqa: E402
from midi_ai.gui.widgets.elided_label import ElidedLabel  # noqa: E402
from midi_ai.gui.widgets.piano_roll import PianoRoll  # noqa: E402
from midi_ai.gui.widgets.timeline_waveform import TimelineWaveform  # noqa: E402
from midi_ai.gui.widgets.waveform_view import WaveformView  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def _grab_rgb(widget) -> np.ndarray:
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
    w, h = image.width(), image.height()
    raw = np.frombuffer(
        bytes(image.constBits()), dtype=np.uint8,
        count=image.bytesPerLine() * h,
    )
    return raw.reshape(h, image.bytesPerLine())[:, : w * 3].reshape(h, w, 3)


def _rgb(hex_or_name: str) -> np.ndarray:
    c = QColor(COLORS.get(hex_or_name, hex_or_name))
    return np.array([c.red(), c.green(), c.blue()], dtype=np.int16)


def test_note_stats_and_summary() -> None:
    rng = np.random.default_rng(7)
    starts = rng.uniform(0.0, 20.0, 600)
    durs = rng.uniform(0.005, 0.8, 600)
    notes = [
        MidiNote(float(s), float(s + d), int(40 + i % 48), 80)
        for i, (s, d) in enumerate(zip(starts, durs))
    ]
    notes.append(MidiNote(0.0, 0.01, 60, 80))
    notes.append(MidiNote(0.01, 0.02, 62, 80))
    proj_small = MidiProject(tracks=[MidiTrack(name="Piano", notes=notes)])

    # 暴力基准等价性比对
    horizon = max(n.end for n in notes)
    poly_ref: list[int] = []
    t = 0.0
    while t < horizon:
        poly_ref.append(sum(1 for n in notes if n.start <= t < n.end))
        t += 0.01
    st = note_stats(proj_small)
    check(
        "T1a note_stats 复音度与暴力基准精确一致",
        st["polyphony_max"] == max(poly_ref)
        and abs(st["polyphony_mean"] - round(sum(poly_ref) / len(poly_ref), 3)) <= 1e-3,
        f"fast=({st['polyphony_max']}, {st['polyphony_mean']}) vs ref=({max(poly_ref)}, {round(sum(poly_ref)/len(poly_ref), 3)})",
    )

    notes6k = [
        MidiNote(float(i * 0.03), float(i * 0.03 + 0.12), int(36 + (i % 60)), 80)
        for i in range(6000)
    ]
    proj6k = MidiProject(tracks=[MidiTrack(name="Piano", notes=notes6k)], tempo=120.0)
    t0 = time.perf_counter()
    st6k = note_stats(proj6k)
    dt_stats_ms = (time.perf_counter() - t0) * 1000.0
    check("T1b note_stats(6000音符, 180s) < 50ms", dt_stats_ms < 50.0, f"{dt_stats_ms:.2f}ms")

    t0 = time.perf_counter()
    sm6k = note_summary(proj6k)
    dt_sum_ms = (time.perf_counter() - t0) * 1000.0
    check(
        "T1c note_summary(6000音符) < 10ms 且字段准确",
        dt_sum_ms < 10.0
        and sm6k["notes"] == st6k["notes"]
        and sm6k["pitch_min"] == st6k["pitch_min"]
        and sm6k["pitch_max"] == st6k["pitch_max"]
        and sm6k["duration_s"] == st6k["duration_s"],
        f"{dt_sum_ms:.2f}ms",
    )
    check("T1d MidiNote 使用 slots 消除 __dict__", not hasattr(notes6k[0], "__dict__"))


def test_piano_roll_perf_and_hidpi(app) -> None:
    notes6k = [
        MidiNote(float(i * 0.03), float(i * 0.03 + 0.12), int(36 + (i % 60)), 80)
        for i in range(6000)
    ]
    proj = MidiProject(tracks=[MidiTrack(name="Piano", notes=notes6k)], tempo=120.0)
    roll = PianoRoll(height=280)
    roll.resize(1000, 320)
    roll.set_project(proj)
    roll.show()
    app.processEvents()

    c = roll._canvas
    c.clear_cache()
    t0 = time.perf_counter()
    c.grab()
    dt_build_1x = (time.perf_counter() - t0) * 1000.0
    check("T2a PianoRoll 6000音符(无time_total) zoom=1.0 < 150ms", dt_build_1x < 150.0, f"{dt_build_1x:.1f}ms")

    roll.set_zoom(18.0)
    roll.set_scroll(0.2)
    c.clear_cache()
    t0 = time.perf_counter()
    c.grab()
    dt_vis = (time.perf_counter() - t0) * 1000.0
    roll.set_scroll(0.4)
    t0 = time.perf_counter()
    c.grab()
    dt_scroll = (time.perf_counter() - t0) * 1000.0
    check(
        "T2b PianoRoll 18× 视口回退构建与滚动 < 50ms / < 40ms",
        dt_vis < 50.0 and dt_scroll < 40.0,
        f"build={dt_vis:.1f}ms scroll={dt_scroll:.1f}ms",
    )

    # 验证 HiDPI 1.0 / 1.5 / 2.0 局部贴图像素可见
    roll.set_zoom(2.0)
    roll.set_scroll(0.1)
    roll.set_position(25.0)
    bg_rgb = _rgb("bg")
    for dpr in (1.0, 1.5, 2.0):
        c.devicePixelRatioF = lambda v=float(dpr): v
        c.clear_cache()
        arr = _grab_rgb(c)
        fg = int((np.abs(arr.astype(np.int16) - bg_rgb).sum(axis=2) > 25).sum())
        check(f"T2c PianoRoll dpr={dpr} 局部贴图音符像素可见", fg > 500, f"fg={fg}")
    roll.close()


def test_timeline_waveform_perf_and_hidpi(app) -> None:
    rng = np.random.default_rng(11)
    peaks = np.stack([-rng.uniform(0.1, 0.9, 800), rng.uniform(0.1, 0.9, 800)], axis=1).astype(np.float32)
    wave = TimelineWaveform(height=120)
    wave.resize(1000, 120)
    wave.set_peaks(peaks)
    wave.set_duration(180.0)
    wave.set_time_total(180.0)
    wave.show()
    app.processEvents()

    spp = 180.0 / 980.0 / 8.0
    wave.set_view(0.0, spp)
    wave.clear_cache()
    t0 = time.perf_counter()
    wave.grab()
    dt_8x = (time.perf_counter() - t0) * 1000.0
    check("T3a TimelineWaveform 8× 重建 < 40ms", dt_8x < 40.0, f"{dt_8x:.1f}ms")

    # 同引用 set_peaks 不清空、不失效缓存
    cache_before = wave._cache_base
    wave.set_peaks(peaks)
    check("T3b 同引用 set_peaks 保留缓存", wave._cache_base is cache_before)

    # DPR 1.0 / 1.5 / 2.0 局部贴图与进度着色像素验证
    wave.set_progress_seconds(40.0)
    wave.set_playhead_seconds(50.0)
    surf = _rgb("surface")
    acc = _rgb("accent")
    for dpr in (1.0, 1.5, 2.0):
        wave.devicePixelRatioF = lambda v=float(dpr): v
        wave.clear_cache()
        arr = _grab_rgb(wave)
        fg = int((np.abs(arr.astype(np.int16) - surf).sum(axis=2) > 25).sum())
        played = int((np.abs(arr.astype(np.int16) - acc).sum(axis=2) <= 90).sum())
        check(
            f"T3c TimelineWaveform dpr={dpr} 波形与进度像素可见",
            fg > 300 and played > 50,
            f"fg={fg}, played={played}",
        )
    wave.close()


def test_mixer_lockfree_io() -> None:
    class _SlowTrack:
        def __init__(self, delay_s: float) -> None:
            self.source = AudioSource("slow.wav", "stem")
            self.norm_key = "slow.wav"
            self.target_sr = 44100
            self.gain = 1.0
            self.total_frames = 44100 * 60
            self.ready = True
            self.preparing = False
            self.delay_s = delay_s
            self.entered = threading.Event()

        def read_at(self, frame_pos: int, n_frames: int) -> np.ndarray | None:
            self.entered.set()
            time.sleep(self.delay_s)
            return np.full((n_frames, 2), 0.1, dtype=np.float32)

    mixer = _MixerState(44100, use_float=True)
    slow = _SlowTrack(delay_s=0.18)
    mixer.set_tracks([slow], reset_pos=True, playing=True)

    pull_done = threading.Event()

    def _puller() -> None:
        mixer.pull_bytes(2048 * 8)
        pull_done.set()

    th = threading.Thread(target=_puller, daemon=True)
    th.start()
    assert slow.entered.wait(timeout=2.0), "puller 未进入 read_at"

    # 当音频线程阻塞在慢磁盘 read_at 时，主线程操作必须微秒级返回
    t0 = time.perf_counter()
    pos, mf, eof = mixer.clock_snapshot()
    mixer.update_gains([0.5])
    mixer.seek_frame(44100 * 10)
    dt_main_ms = (time.perf_counter() - t0) * 1000.0
    check(
        "T4a 慢磁盘读期间主线程 clock_snapshot/update_gains/seek 无锁阻塞 (<20ms)",
        dt_main_ms < 20.0 and not eof and mf == slow.total_frames,
        f"{dt_main_ms:.2f}ms",
    )
    assert pull_done.wait(timeout=2.0)
    # 校验 seek 未被旧 pull 的 pos + n_read 覆盖
    check(
        "T4b 并发 seek 版本号保护不被旧 pull 覆盖",
        mixer.frame_pos() == 44100 * 10,
        f"frame_pos={mixer.frame_pos()}",
    )


def test_task_progress_throttle() -> None:
    signals = TaskSignals()
    emitted: list[tuple[float, str]] = []
    task = Task(id="t_perf", kind="separate", label="test")
    signals.task_updated.connect(lambda _tid: emitted.append((task.progress, task.stage)))
    ctx = TaskContext(task, signals)

    ctx.update_progress(0.01, "解码音频")
    for i in range(1, 200):
        ctx.update_progress(i / 250.0, f"分离中 {i}/200 段")
    ctx.update_progress(0.92, "写入音轨")
    ctx.update_progress(1.0, "分离完成")

    check(
        "T5 TaskContext 高频带计数 stage 被正确节流且大阶段/终态必达",
        len(emitted) <= 10
        and any(s == "解码音频" for _, s in emitted)
        and any(s == "写入音轨" for _, s in emitted)
        and emitted[-1] == (1.0, "分离完成"),
        f"emitted={len(emitted)}",
    )


def test_config_caches() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_perf_cfg_"))
    backup = config.SETTINGS_PATH
    try:
        config.SETTINGS_PATH = tmp / "settings.json"
        config.save_app_settings({"device": "cpu"})
        d1 = config.load_app_settings()
        d2 = config.load_app_settings()
        check("T6a load_app_settings 缓存命中", d1 == {"device": "cpu"} and d2 == {"device": "cpu"})
        config.save_app_settings({"device": "cuda"})
        d3 = config.load_app_settings()
        check("T6b save_app_settings 后自动失效更新", d3 == {"device": "cuda"}, str(d3))

        big = tmp / "fake_model.pt"
        big.write_bytes(b"X" * 70000)
        ok1, _ = config.weight_file_complete(big)
        ok2, _ = config.weight_file_complete(big)
        check("T6c weight_file_complete >=64KB 缓存命中", ok1 and ok2)
        big.write_bytes(b"PK\x03\x04" + b"0" * 70000)  # 损坏的 ZIP 权重
        ok3, reason3 = config.weight_file_complete(big)
        check("T6d weight_file_complete 文件改动后自动失效重检", not ok3 and "ZIP" in reason3, reason3)
        big.unlink()
        ok4, _ = config.weight_file_complete(big)
        check("T6e weight_file_complete 删除后立即返回 False", not ok4)
    finally:
        config.SETTINGS_PATH = backup
        shutil.rmtree(tmp, ignore_errors=True)


def test_elided_startup_and_aria_silent(app) -> None:
    # T7a ElidedLabel 隐藏停表
    lbl = ElidedLabel("这是一段很长很长用来触发跑马灯滚动的文本内容_ABCDEFGHIJKLMN", marquee=True)
    lbl.resize(80, 24)
    lbl.show()
    app.processEvents()
    active_when_shown = lbl._timer.isActive()
    lbl.hide()
    app.processEvents()
    active_when_hidden = lbl._timer.isActive()
    check(
        "T7a ElidedLabel 显示启动定时器、隐藏自动停表",
        active_when_shown and not active_when_hidden,
        f"shown={active_when_shown}, hidden={active_when_hidden}",
    )
    lbl.close()

    # T7b MainWindow 冷构造不被 800ms 慢 CUDA 探针同步卡死
    orig_cached = gpu_mod.is_cuda_probe_cached
    orig_label = gpu_mod.current_device_label
    orig_probe = gpu_mod.probe_cuda_usable
    try:
        gpu_mod.reset_cuda_probe_cache()
        import midi_ai.gui.main_window as mw_mod
        import midi_ai.gui.pages.models_page as mp_mod
        import midi_ai.gui.pages.settings_page as sp_mod
        mw_mod.is_cuda_probe_cached = lambda: False
        mp_mod.is_cuda_probe_cached = lambda: False
        sp_mod.is_cuda_probe_cached = lambda: False

        def _slow_label(_req: str = "auto") -> str:
            time.sleep(0.80)
            return "当前设备：CPU（模拟慢探针）"

        def _slow_probe() -> tuple[bool, str]:
            time.sleep(0.80)
            return False, "模拟慢探针"

        mw_mod.current_device_label = _slow_label
        gpu_mod.probe_cuda_usable = _slow_probe
        state = AppState()
        tm = TaskManager(model_manager=ModelManager())
        t0 = time.perf_counter()
        win = MainWindow(state, tm, ModelManager())
        dt_init_ms = (time.perf_counter() - t0) * 1000.0
        check(
            "T7b MainWindow 构造不被 800ms 慢 CUDA 探针同步阻塞 (<750ms 且不大于探针本身)",
            dt_init_ms < 750.0 and "检测中" in win._gpu_label.full_text(),
            f"init={dt_init_ms:.1f}ms, initial_label={win._gpu_label.full_text()!r}",
        )
        deadline = time.monotonic() + 3.0
        while "检测中" in win._gpu_label.full_text() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        check(
            "T7c MainWindow 后台探针完成后自动刷新设备文案",
            "模拟慢探针" in win._gpu_label.full_text(),
            win._gpu_label.full_text(),
        )
        win.close()
        tm.shutdown()
    finally:
        import midi_ai.gui.main_window as mw_mod
        import midi_ai.gui.pages.models_page as mp_mod
        import midi_ai.gui.pages.settings_page as sp_mod
        mw_mod.is_cuda_probe_cached = orig_cached
        mp_mod.is_cuda_probe_cached = orig_cached
        sp_mod.is_cuda_probe_cached = orig_cached
        mw_mod.current_device_label = orig_label
        gpu_mod.probe_cuda_usable = orig_probe
        gpu_mod.reset_cuda_probe_cache()

    # T7d Aria-AMT 纯 NumPy 静音区间检测
    silent = torch.zeros(16000 * 30, dtype=torch.float32)
    check("T7d Aria-AMT 全静音返回整段静音区间", _get_silent_intervals(silent) == [(0, LEN_MS)])

    mixed = torch.zeros(16000 * 30, dtype=torch.float32)
    t = torch.arange(16000 * 3, dtype=torch.float32) / 16000.0
    mixed[: 16000 * 3] = 0.5 * torch.sin(2.0 * np.pi * 440.0 * t)
    mixed[-16000 * 3 :] = 0.5 * torch.sin(2.0 * np.pi * 440.0 * t)
    ivs = _get_silent_intervals(mixed)
    check("T7e Aria-AMT 中间长静音段被正确识别", len(ivs) == 1 and 2500 <= ivs[0][0] <= 4000 and 26000 <= ivs[0][1] <= 27500, str(ivs))


def test_audit_fixes(app) -> None:
    # T8a: probe_cuda_usable 并发冷调用仅执行 1 次底层探测
    gpu_mod.reset_cuda_probe_cache()
    orig_torch = gpu_mod._torch
    probe_calls = 0
    probe_lock = threading.Lock()

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            nonlocal probe_calls
            with probe_lock:
                probe_calls += 1
            time.sleep(0.08)
            return False

    class _FakeTorch:
        cuda = _FakeCuda()

    try:
        gpu_mod._torch = lambda: _FakeTorch()
        barrier = threading.Barrier(4)
        out: list[tuple[bool, str]] = []
        out_lock = threading.Lock()

        def _worker() -> None:
            barrier.wait()
            res = gpu_mod.probe_cuda_usable()
            with out_lock:
                out.append(res)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=3.0)
        check(
            "T8a probe_cuda_usable 4 线程并发冷调用仅触发 1 次底层探测",
            probe_calls == 1 and len(out) == 4 and len(set(out)) == 1,
            f"probe_calls={probe_calls}, out={len(out)}",
        )
    finally:
        gpu_mod._torch = orig_torch
        gpu_mod.reset_cuda_probe_cache()

    # T8b: _MixerState 慢磁盘 read_at 期间主线程暂停/跳转，旧 pull_bytes 必须返回全零静音
    class _SlowLoudTrack:
        def __init__(self) -> None:
            self.source = AudioSource(path="dummy_loud.wav", role="original", key="orig")
            self.norm_key = "dummy_loud"
            self.target_sr = 44100
            self.gain = 1.0
            self.total_frames = 44100 * 30
            self.preparing = False
            self.ready = True
            self.entered = threading.Event()
            self.proceed = threading.Event()

        def read_at(self, frame_pos: int, n_frames: int):
            self.entered.set()
            self.proceed.wait(timeout=2.0)
            return np.full((n_frames, 2), 0.5, dtype=np.float32)

    for action in ("pause", "seek"):
        mixer = _MixerState(44100, use_float=False)
        tr = _SlowLoudTrack()
        mixer.set_tracks([tr], reset_pos=True, playing=True)
        pulled: list[bytes] = []

        def _run_pull(m=mixer, buf=pulled) -> None:
            buf.append(m.pull_bytes(1024 * 4))

        th = threading.Thread(target=_run_pull, daemon=True)
        th.start()
        assert tr.entered.wait(timeout=2.0)
        if action == "pause":
            mixer.set_playing(False)
            mixer.set_playing(True)
            expected_pos = 0
        else:
            mixer.seek_frame(44100 * 5)
            expected_pos = 44100 * 5
        tr.proceed.set()
        th.join(timeout=2.0)
        is_silence = bool(pulled) and pulled[0] == (b"\x00" * (1024 * 4))
        check(
            f"T8b _MixerState 并发 {action} 后旧 pull 返回全零静音且不篡改游标",
            is_silence and mixer.frame_pos() == expected_pos,
            f"silence={is_silence}, pos={mixer.frame_pos()}",
        )

    # T8c: TimelineWaveform 世界条带向右滚动时左留白 [0, 8) 不溢色，且小数 DPR 缓存键有区分
    wave = TimelineWaveform(height=96)
    wave.resize(700, 96)
    wave.set_duration(60.0)
    wave.set_time_total(60.0)
    peaks = np.tile(np.array([[-0.9, 0.9]], dtype=np.float32), (800, 1))
    wave.set_peaks(peaks)
    wave.set_view(5.0, 60.0 / (700.0 - 20.0) / 4.0)
    wave.show()
    app.processEvents()
    img = _grab_rgb(wave)
    left_margin_rgb = img[:, :8, :]
    bg = _rgb(COLORS["surface"])
    margin_clean = bool(np.all(np.max(np.abs(left_margin_rgb.astype(int) - bg.astype(int)), axis=-1) <= 2))
    orig_w_dpr = wave.devicePixelRatioF
    wave.devicePixelRatioF = lambda: 1.0
    wk_10 = wave._static_cache_key()
    wave.devicePixelRatioF = lambda: 1.25
    wk_125 = wave._static_cache_key()
    wave.devicePixelRatioF = orig_w_dpr
    wave.close()
    check(
        "T8c TimelineWaveform 世界条带滚右左留白不穿帮且区分 1.25x DPR",
        margin_clean and wk_10 != wk_125,
        f"margin_clean={margin_clean}, dpr_diff={wk_10 != wk_125}",
    )

    # T8d: PianoRoll & WaveformView 区分 1.25x DPR，且 18x 视口模式左边界超短音符可见
    roll = PianoRoll(height=240)
    roll.resize(700, 260)
    tiny_note = MidiNote(start=10.0, end=10.005, pitch=60, velocity=100)
    tail_note = MidiNote(start=179.0, end=180.0, pitch=72, velocity=100)
    proj = MidiProject(tracks=[MidiTrack(name="Piano", notes=[tiny_note, tail_note])])
    roll.set_project(proj)
    roll.set_total_seconds(180.0)
    roll.set_zoom(18.0)
    # 令视口起点恰在 10.01s（音符真实 end=10.005s 已过去，但按 0.02s 最小宽度仍在 10.00..10.02 内）
    canvas = roll._canvas
    vis_s = canvas.visible_seconds()
    span_s = max(1e-6, 180.0 - vis_s)
    canvas.set_scroll(10.01 / span_s)
    vis = canvas._visible_notes_for_range(0, proj.tracks[0], canvas.visible_start(), canvas.visible_start() + vis_s)
    orig_r_dpr = canvas.devicePixelRatioF
    canvas.devicePixelRatioF = lambda: 1.0
    rk_10 = canvas._static_cache_key()
    canvas.devicePixelRatioF = lambda: 1.25
    rk_125 = canvas._static_cache_key()
    canvas.devicePixelRatioF = orig_r_dpr
    wv = WaveformView(height=40)
    orig_wv_dpr = wv.devicePixelRatioF
    wv.devicePixelRatioF = lambda: 1.0
    wvk_10 = wv._static_cache_key()
    wv.devicePixelRatioF = lambda: 1.25
    wvk_125 = wv._static_cache_key()
    wv.devicePixelRatioF = orig_wv_dpr
    roll.close()
    wv.close()
    check(
        "T8d PianoRoll/WaveformView 区分 1.25x DPR 且 18x 视口左边界超短音符不漏裁",
        (tiny_note in vis) and rk_10 != rk_125 and wvk_10 != wvk_125,
        f"tiny_in_vis={tiny_note in vis}, roll_dpr={rk_10 != rk_125}, wv_dpr={wvk_10 != wvk_125}",
    )

    # T8e: RenderBridge 跨线程 cancel & per-proc 状态隔离
    bridge = RenderBridge()
    t1 = RenderTicket("single", {"midi": "a.mid", "out": "a.wav"})
    t2 = RenderTicket("single", {"midi": "b.mid", "out": "b.wav"})
    killed_procs: list[str] = []

    class _FakeProc:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.deleted = False

        def kill(self) -> None:
            killed_procs.append(self.tag)

        def deleteLater(self) -> None:
            self.deleted = True

    from PySide6.QtCore import QProcess  # noqa: PLC0415

    p1 = _FakeProc("p1")
    bridge._ticket = t1
    bridge._process = p1
    bridge._proc_state[p1] = {"stdout": b"", "stderr": b"err1", "manifest": None}
    bg_cancel = threading.Thread(target=lambda: bridge.cancel(t1), daemon=True)
    bg_cancel.start()
    bg_cancel.join(timeout=2.0)
    deadline = time.monotonic() + 1.0
    while not killed_procs and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    bridge._finalize(p1, t1, -1, QProcess.ExitStatus.CrashExit)
    check(
        "T8e RenderBridge 跨线程 cancel 回主线程执行且按 proc 清理状态与 deleteLater",
        killed_procs == ["p1"] and p1.deleted and (p1 not in bridge._proc_state),
        f"killed={killed_procs}, deleted={p1.deleted}, left={len(bridge._proc_state)}",
    )

    # T8f: ElidedLabel 末尾停顿不再依赖 singleShot，隐藏即彻底静默
    lbl = ElidedLabel("这是一段足够长的文本内容用于校验滚到末尾后隐藏不再回卷_1234567890", marquee=True)
    lbl.resize(80, 24)
    lbl.show()
    app.processEvents()
    lbl._offset = lbl._max_offset()
    lbl._tick()  # 进入末尾停顿（旧实现会挂一个 singleShot(_rewind)）
    offset_at_end = lbl._offset
    lbl.hide()
    app.processEvents()
    check(
        "T8f ElidedLabel 滚到末尾无悬空 singleShot 且隐藏即停表",
        not lbl._timer.isActive() and lbl._rewind_pending and lbl._offset == offset_at_end,
        f"active={lbl._timer.isActive()}, pending={lbl._rewind_pending}, offset={lbl._offset}",
    )
    lbl.close()


def main() -> int:
    app = build_application([sys.argv[0]])
    test_note_stats_and_summary()
    test_piano_roll_perf_and_hidpi(app)
    test_timeline_waveform_perf_and_hidpi(app)
    test_mixer_lockfree_io()
    test_task_progress_throttle()
    test_config_caches()
    test_elided_startup_and_aria_silent(app)
    test_audit_fixes(app)
    failed = [r for r in RESULTS if not r[1]]
    print(f"\nSUMMARY {len(RESULTS) - len(failed)} / {len(RESULTS)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
