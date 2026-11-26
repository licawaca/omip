# -*- coding: utf-8 -*-
"""「全选 / 取消全选」交互回归 + MidiRenderer 响度补偿回归。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_select_all_and_loudness.py

锁定两条真机反馈：

1. 分离结果标题栏右侧的「全选 / 取消全选」：
   - 初始有音轨时可用，文案「全选」；点击后 4 条复选框全部勾选、工作区
     ``ImportedFile.selected_stems`` 同步、文案切为「取消全选」。
   - 再点一次清空全部勾选与选中集合、文案切回「全选」。
   - 手动逐条勾选 / 取消时文案实时跟随（根因修复前这里会停留「全选」，
     因为面板槽先读到了工作区尚未更新的旧模型）。
   - 整段交互不得触发 ``_rebuild_stems``（只就地刷新行，不重建控件）。
   - 全选后点任意已勾选音轨的 ▶，启动全部 4 轨同步混音。
2. MidiRenderer 用中等力度（velocity 60~75）测试 MIDI 渲染：
   输出有效区段 RMS 拉到目标响度附近、峰值限制在 0.95/-0.4 dBFS 内且
   无 int16 硬削波。
"""

from __future__ import annotations

import math
import os
import pathlib
import shutil
import sys
import tempfile
import time
import wave

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import (  # noqa: E402
    DEFAULT_SOUNDFONT,
    ensure_dirs,
    patch_runtime_env,
)
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.playback import MIDI_RENDER_VERSION, MidiRenderer  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState, TranscriptionResult  # noqa: E402

import _models_fixture  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def pump(app, seconds: float = 0.05) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()


def _stems(tmp: pathlib.Path) -> list[Stem]:
    out = []
    for i, key in enumerate(("drums", "bass", "other", "vocals")):
        path = tmp / f"{i}_{key}.wav"
        shutil.copy(SAMPLE, path)
        out.append(Stem(key=key, name=key, path=path, duration=20.0,
                        sample_rate=44100, channels=2))
    return out


def _stem_keys(player) -> list[str]:
    return [s.key for s in player.sources if s.role == "stem"]


def _dbfs(value: float) -> float:
    return float("-inf") if value <= 0.0 else 20.0 * math.log10(float(value))


def _read_wav(path: pathlib.Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        channels = int(wf.getnchannels())
        rate = int(wf.getframerate())
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    frames = raw.reshape(-1, channels).astype(np.float64) / 32768.0
    return frames, rate


def _medium_velocity_project(tempo: float = 100.0, bars: int = 6) -> MidiProject:
    """6 小节、每拍一个中力度（velocity 64）五音和弦 + 低八度根音。"""
    beat = 60.0 / tempo
    notes: list[MidiNote] = []
    chord = (60, 64, 67, 72, 36)
    for bar in range(bars):
        for step in range(4):
            start = (bar * 4 + step) * beat
            end = start + beat * 0.92
            for pitch in chord:
                notes.append(MidiNote(start=start, end=end, pitch=pitch, velocity=64))
    return MidiProject(
        tracks=[MidiTrack(name="Piano", notes=notes)],
        tempo=tempo,
        name="loudness_probe",
    )


def _test_select_all(window, app) -> None:
    workspace = window._workspace
    panel = workspace._panel
    player = window._player
    state = workspace._state
    # 让 offscreen 下布局真实激活，宽度断言才有意义。
    window.resize(1320, 860)
    window.show()
    pump(app, 0.15)

    # 只统计「交互之后」的重建次数：面板初始化 / set_active 阶段不算。
    calls = [0]
    original_rebuild = panel._rebuild_stems

    def counted_rebuild(*args, **kwargs):
        calls[0] += 1
        return original_rebuild(*args, **kwargs)

    panel._rebuild_stems = counted_rebuild

    item = state.files[0]
    expected_keys = ["drums", "bass", "other", "vocals"]
    btn = panel._btn_select_all
    rows = panel._stem_rows
    checks = {k: rows[k]["check"] for k in rows}
    plays = {k: rows[k]["play"] for k in rows}

    check("S01 初始文案为「全选」", btn.text() == "全选", btn.text())
    check("S02 有音轨时按钮可用", btn.isEnabled())
    check("S03 初始无任何选中", item.selected_stems == [],
          f"selected={item.selected_stems}")
    check("S04 按钮宽度紧凑（<=92px）", btn.width() <= 92,
          f"width={btn.width()} sizeHint={btn.sizeHint().width()}")

    # -------------------- 点击「全选」 --------------------
    QTest.mouseClick(btn, Qt.MouseButton.LeftButton)
    pump(app, 0.15)
    checks = {k: panel._stem_rows[k]["check"] for k in panel._stem_rows}
    check("S05 点击后文案切「取消全选」", btn.text() == "取消全选", btn.text())
    check("S06 4 条复选框全部勾选",
          all(checks[k].isChecked() for k in expected_keys),
          str({k: checks[k].isChecked() for k in expected_keys}))
    check("S07 工作区选中集合同步为 4 轨",
          item.selected_stems == sorted(expected_keys),
          f"selected={item.selected_stems}")
    check("S08 全选不触发 _rebuild_stems", calls[0] == 0,
          f"rebuilds={calls[0]}")

    # -------------------- 全选后点已勾选轨 ▶ --------------------
    plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
    QTest.mouseClick(plays["vocals"], Qt.MouseButton.LeftButton)
    pump(app, 0.25)
    check("S09 全选后点 ▶ 进入分轨混音模式",
          workspace._play_mode == "stem", workspace._play_mode)
    check("S10 4 条音轨同时参与混音",
          _stem_keys(player) == expected_keys, str(_stem_keys(player)))
    check("S11 顶部接管多轨混音", workspace._transport_owns is True)
    plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
    check("S12 4 个音轨按钮都亮起",
          all(plays[k].isChecked() for k in expected_keys),
          str({k: plays[k].isChecked() for k in expected_keys}))
    check("S13 播放路径也不触发 _rebuild_stems", calls[0] == 0,
          f"rebuilds={calls[0]}")

    # 停止，准备下一段交互
    workspace._stop_playback()
    pump(app, 0.2)

    # -------------------- 点击「取消全选」 --------------------
    btn = panel._btn_select_all
    QTest.mouseClick(btn, Qt.MouseButton.LeftButton)
    pump(app, 0.15)
    checks = {k: panel._stem_rows[k]["check"] for k in panel._stem_rows}
    check("S14 再点后文案切回「全选」", btn.text() == "全选", btn.text())
    check("S15 4 条复选框全部清空",
          not any(checks[k].isChecked() for k in expected_keys),
          str({k: checks[k].isChecked() for k in expected_keys}))
    check("S16 工作区选中集合清空", item.selected_stems == [],
          f"selected={item.selected_stems}")
    check("S17 取消全选不触发 _rebuild_stems", calls[0] == 0,
          f"rebuilds={calls[0]}")

    # -------------------- 手动逐条勾选实时同步文案 --------------------
    checks = {k: panel._stem_rows[k]["check"] for k in panel._stem_rows}
    checks["drums"].setChecked(True)
    pump(app, 0.12)
    check("S18 手动勾 1 条文案仍为「全选」",
          panel._btn_select_all.text() == "全选",
          panel._btn_select_all.text())
    for key in ("bass", "other"):
        checks = {k: panel._stem_rows[k]["check"] for k in panel._stem_rows}
        checks[key].setChecked(True)
        pump(app, 0.12)
    check("S19 手动勾 3 条仍未全选",
          panel._btn_select_all.text() == "全选",
          panel._btn_select_all.text())
    checks = {k: panel._stem_rows[k]["check"] for k in panel._stem_rows}
    checks["vocals"].setChecked(True)
    pump(app, 0.12)
    check("S20 手动勾满 4 条文案实时变「取消全选」",
          panel._btn_select_all.text() == "取消全选",
          panel._btn_select_all.text())
    check("S21 手动全选集合同步", item.selected_stems == sorted(expected_keys),
          f"selected={item.selected_stems}")
    checks = {k: panel._stem_rows[k]["check"] for k in panel._stem_rows}
    checks["bass"].setChecked(False)
    pump(app, 0.12)
    check("S22 手动取消 1 条文案回到「全选」",
          panel._btn_select_all.text() == "全选",
          panel._btn_select_all.text())
    check("S23 整段手动交互不触发 _rebuild_stems", calls[0] == 0,
          f"rebuilds={calls[0]}")


def _test_render_loudness(tmp: pathlib.Path) -> None:
    project = _medium_velocity_project(tempo=100.0, bars=6)
    renderer = MidiRenderer(DEFAULT_SOUNDFONT, tail_seconds=0.8)
    out = tmp / f"loudness_{MIDI_RENDER_VERSION}.wav"
    renderer.render_project(project, out)

    frames, rate = _read_wav(out)
    flat = frames.astype(np.float64).ravel()
    peak = float(np.abs(flat).max())
    # RMS 按「全部声道样本」统计，与 MidiRenderer.last_render_stats 口径一致；
    # 先下混成单声道会额外损失约 3 dB（立体声两路功率平均），导致误判。
    rms = float(np.sqrt(np.mean(flat ** 2)))
    active = np.abs(flat) > 1e-3
    active_rms = (
        float(np.sqrt(np.mean(flat[active] ** 2))) if bool(active.any()) else 0.0
    )
    hard_clipped = int(np.sum(np.abs(flat) >= 1.0 - 1e-9))
    peak_db = _dbfs(peak)
    rms_db = _dbfs(rms)
    active_db = _dbfs(active_rms)

    check("R01 渲染输出存在且为立体声 44.1kHz",
          out.exists() and frames.ndim == 2 and frames.shape[1] == 2 and rate == 44100,
          f"path={out.name} frames={frames.shape} rate={rate}")
    check("R02 Peak 达到 0.65~0.98（无硬削波）",
          0.65 <= peak <= 0.98,
          f"peak={peak:.4f} ({peak_db:.2f} dBFS)")
    check("R03 输出 RMS 落在 -16~-11 dBFS 响度区间",
          -16.0 <= rms_db <= -11.0,
          f"rms={rms:.5f} ({rms_db:.2f} dBFS)")
    check("R04 有效区段 RMS 落在 -15~-11 dBFS",
          -15.0 <= active_db <= -11.0,
          f"active_rms={active_rms:.5f} ({active_db:.2f} dBFS)")
    check("R05 无 int16 硬削波", hard_clipped == 0,
          f"hard_clipped={hard_clipped}")
    check("R06 渲染版本标记已写入统计",
          renderer.last_render_stats.get("version") == MIDI_RENDER_VERSION,
          f"version={renderer.last_render_stats.get('version')}")
    check("R07 最终峰值不超过软限幅天花板",
          renderer.last_render_stats.get("output_peak", 1.0)
          <= renderer.last_render_stats.get("ceiling", 0.0) + 1e-4,
          f"peak={renderer.last_render_stats.get('output_peak')} "
          f"ceiling={renderer.last_render_stats.get('ceiling')}")


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_sa_models_"))
    settings_backup = _models_fixture.install(model_tmp)

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_sa_gui_"))
    window = None
    try:
        state = AppState()
        tm = TaskManager(model_manager=default_model_manager())
        window = MainWindow(state, tm, default_model_manager())
        workspace = window._workspace
        panel = workspace._panel

        item = state.add_file(AudioInfo(path=str(tmp / "song.wav"), duration=20.0,
                                        sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "song.wav")
        item.stems = _stems(tmp)
        render = tmp / "render.wav"
        shutil.copy(SAMPLE, render)
        project = MidiProject(tracks=[MidiTrack(name="Piano", notes=[
            MidiNote(start=0.0, end=0.5, pitch=60)])])
        item.results = [TranscriptionResult(
            task_id="t0001", engine="transkun", source="original",
            project=project, midi_path=tmp / "song.mid", render_path=render,
            variant="final", raw_note_count=1, final_note_count=1)]
        item.selected_result_id = item.results[0].result_id
        state.file_changed.emit(0)
        workspace._set_active(0, force=True)
        pump(app)

        _test_select_all(window, app)
        _test_render_loudness(tmp)

        window.close()
    finally:
        if window is not None:
            window._player.stop()
        tm.shutdown()
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n全选交互 / MIDI 响度：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    if failed:
        print("失败项：" + "；".join(failed))
        return 1
    print("全选交互 / MIDI 响度回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
