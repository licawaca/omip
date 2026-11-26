# -*- coding: utf-8 -*-
"""P10 回归：迷你波形像素级渲染、应用级单实例、分轨「全选」零重建。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p10_ui_render_and_instance.py

三个曾经的「测试全过但真机出问题」的点：

1. 分轨迷你波形整体空白——``WaveformView.paintEvent`` 里的形参名笔误会让控件
   永远停在未绘制状态，而既有测试只看 ``peaks`` 数组、不看画出来的像素，
   于是假绿。这里把控件真正渲到 ``QImage`` 并统计波形前景色像素。
2. 双击图标开出第二个窗口——launcher 拉起 pythonw 后立刻释放互斥量。
   这里直接测 Python 侧的单实例裁定与唤起回执。
3. 勾选音轨触发整排重建——「全选」必须只改勾选态，不能重建控件。
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtNetwork import QLocalServer  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState  # noqa: E402
from midi_ai.gui.style import COLORS  # noqa: E402
from midi_ai.gui.widgets.waveform_view import WaveformView  # noqa: E402
from midi_ai.single_instance import (  # noqa: E402
    SingleInstanceGuard,
    close_named_mutex,
    create_named_mutex,
)

SR = 22050


# ----------------------------------------------------------------------
# 像素读取工具
# ----------------------------------------------------------------------
def _grab_rgb(widget) -> np.ndarray:
    """把控件渲染成 ``(h, w, 3)`` 的 RGB 数组（按 bytesPerLine 去掉行尾填充）。"""
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
    width, height = image.width(), image.height()
    raw = np.frombuffer(
        bytes(image.constBits()), dtype=np.uint8,
        count=image.bytesPerLine() * height,
    )
    return raw.reshape(height, image.bytesPerLine())[:, : width * 3].reshape(
        height, width, 3)


def _rgb(name: str) -> np.ndarray:
    color = QColor(COLORS[name])
    return np.array([color.red(), color.green(), color.blue()], dtype=np.int16)


def _background(arr: np.ndarray) -> np.ndarray:
    """画面里出现最多的颜色即背景（surface2）。"""
    flat = arr.reshape(-1, 3)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    return colors[int(np.argmax(counts))].astype(np.int16)


def _distance(arr: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.abs(arr.astype(np.int16) - target).sum(axis=2)


def _force_dpr(widget, dpr: float) -> None:
    """QWidget 没有公开 API 改缩放，这里用实例属性覆盖 ``devicePixelRatioF``。"""
    widget.devicePixelRatioF = lambda value=float(dpr): value


def _assert_wave_visible(tag: str, widget) -> np.ndarray:
    """断言波形真的被画出来了：必须存在既偏离背景、又贴近波形色的像素。

    只断言「peaks 非零」是不够的——控件可能因为绘制代码异常而保持空白，
    这正是迷你波形消失 bug 逃过既有测试的原因。
    """
    arr = _grab_rgb(widget)
    total = int(arr.shape[0] * arr.shape[1])
    bg = _background(arr)
    fg = int((_distance(arr, bg) > 40).sum())
    assert fg > max(64, total // 100), (
        f"{tag}: 与背景不同的像素只有 {fg}/{total}，画面基本是空的"
    )
    near = int((_distance(arr, _rgb("waveform")) <= 90).sum())
    assert near > 8, f"{tag}: 贴近波形前景色的像素只有 {near}"
    assert len(np.unique(arr.reshape(-1, 3), axis=0)) > 4, f"{tag}: 画面颜色单一"
    return arr


def _sample_peaks(seed: int, buckets: int = 800) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo = -rng.uniform(0.2, 0.95, size=buckets)
    hi = rng.uniform(0.2, 0.95, size=buckets)
    return np.stack([lo, hi], axis=1).astype(np.float32)


# ----------------------------------------------------------------------
# 1) 迷你波形像素级渲染
# ----------------------------------------------------------------------
def test_miniwave_pixels(app) -> None:
    peaks = _sample_peaks(7)
    for height in (24, 32, 64):
        for dpr in (1.0, 1.5, 2.0):
            widget = WaveformView(height=height)
            widget.resize(240, height)
            _force_dpr(widget, dpr)
            widget.set_peaks(peaks)
            app.processEvents()
            _assert_wave_visible(f"裸 WaveformView h={height} dpr={dpr}", widget)

            # 进度着色与播放头竖线也必须真的出现在画面上
            widget.set_progress(0.4)
            widget.set_playhead(0.6)
            app.processEvents()
            arr = _grab_rgb(widget)
            played = int((_distance(arr, _rgb("accent")) <= 90).sum())
            assert played > 8, f"h={height} dpr={dpr}: 已播放着色像素 {played}"
            print(
                f"  h={height} dpr={dpr:<3} "
                f"前景/已播放色像素：{int((_distance(arr, _background(arr)) > 40).sum())}/{played}"
            )

    print("  裸 WaveformView 在 3 种高度 × 3 档缩放下均可见：PASS")


def _make_stems(dirpath: pathlib.Path) -> list[Stem]:
    from scipy.io import wavfile  # noqa: PLC0415

    seconds = 1.5
    stems: list[Stem] = []
    for index, key in enumerate(("drums", "bass", "other", "vocals")):
        t = np.linspace(0.0, seconds, int(SR * seconds), endpoint=False)
        envelope = np.linspace(0.2, 1.0, t.size)
        sig = np.clip(0.7 * np.sin(2.0 * np.pi * (90.0 + 80.0 * index) * t) * envelope,
                      -1.0, 1.0)
        path = dirpath / f"{key}.wav"
        wavfile.write(str(path), SR, (sig * 32767).astype(np.int16))
        stems.append(Stem(key=key, name=key, path=path, duration=seconds,
                          sample_rate=SR, channels=1))
    return stems


@contextlib.contextmanager
def _temp_dir():
    td = pathlib.Path(tempfile.mkdtemp(prefix="midi_p10_"))
    try:
        yield td
    finally:
        for _ in range(5):
            try:
                shutil.rmtree(td, ignore_errors=True)
                break
            except OSError:
                time.sleep(0.2)


def test_panel_miniwaves(app) -> None:
    """走真实 InstrumentsPanel + 真实音轨文件，验证 4 条迷你波形都画得出来。"""
    with _temp_dir() as td:
        stems = _make_stems(pathlib.Path(td))
        state = AppState()
        tm = TaskManager(model_manager=default_model_manager())
        window = MainWindow(state, tm, default_model_manager())
        workspace = window._workspace
        item = state.add_file(AudioInfo(path=str(stems[0].path), duration=1.5,
                                        sample_rate=SR, channels=1))
        item.stems = stems
        state.file_changed.emit(0)
        panel = workspace._panel
        assert len(panel._stem_rows) == 4, panel._stem_rows

        workspace._wave_loader.wait_for_all(15000)
        app.processEvents()

        for stem in stems:
            wave = panel.stem_wave(stem.key)
            assert wave is not None, stem.key
            peaks = wave.peaks()
            assert peaks is not None and peaks.size > 0, f"{stem.key} peaks 为空"
            assert float(np.abs(peaks).max()) > 0.05, f"{stem.key} peaks 全零"
            _assert_wave_visible(f"音轨 {stem.key}", wave)
            print(f"  {stem.key:<7} peaks={peaks.size:<4} 波形像素可见")

        tm.shutdown()
    print("  真实分离面板 4 条迷你波形均可见：PASS")


# ----------------------------------------------------------------------
# 2) 分轨「全选 / 取消全选」
# ----------------------------------------------------------------------
def test_select_all_no_rebuild(app) -> None:
    with _temp_dir() as td:
        stems = _make_stems(pathlib.Path(td))
        state = AppState()
        tm = TaskManager(model_manager=default_model_manager())
        window = MainWindow(state, tm, default_model_manager())
        workspace = window._workspace
        item = state.add_file(AudioInfo(path=str(stems[0].path), duration=1.5,
                                        sample_rate=SR, channels=1))
        item.stems = stems
        state.file_changed.emit(0)
        panel = workspace._panel

        button = panel._btn_select_all
        assert button is not None, "缺少「全选」按钮"
        assert button.text() == "全选", button.text()
        assert button.isEnabled(), "有音轨时按钮应可用"

        rebuilds = [0]
        original = panel._rebuild_stems

        def _counting(*args, **kwargs):
            rebuilds[0] += 1
            return original(*args, **kwargs)

        panel._rebuild_stems = _counting  # type: ignore[assignment]

        keys = sorted(stem.key for stem in stems)
        button.click()
        app.processEvents()
        assert rebuilds[0] == 0, f"「全选」触发了 {rebuilds[0]} 次 _rebuild_stems"
        assert item.selected_stems == keys, item.selected_stems
        for stem in stems:
            row = panel._stem_rows[stem.key]
            assert row["check"].isChecked(), f"{stem.key} 未被勾上"
        assert button.text() == "取消全选", button.text()
        print("  点击一次「全选」：0 次重建，4 条全部勾选，文案切为「取消全选」")

        button.click()
        app.processEvents()
        assert rebuilds[0] == 0, f"「取消全选」触发了 {rebuilds[0]} 次 _rebuild_stems"
        assert item.selected_stems == [], item.selected_stems
        for stem in stems:
            assert not panel._stem_rows[stem.key]["check"].isChecked(), stem.key
        assert button.text() == "全选", button.text()
        print("  再次点击「取消全选」：0 次重建，勾选清空，文案切回「全选」")

        # 单条勾选变化同样不得重建控件
        panel._stem_rows[keys[0]]["check"].setChecked(True)
        app.processEvents()
        assert rebuilds[0] == 0, f"单条勾选触发了 {rebuilds[0]} 次 _rebuild_stems"
        assert panel._btn_select_all.text() == "全选"
        print("  单条勾选同步按钮文案且不重建：PASS")

        tm.shutdown()
    print("分轨「全选 / 取消全选」零重建：PASS")


# ----------------------------------------------------------------------
# 3) 单实例守卫
# ----------------------------------------------------------------------
def test_single_instance(app) -> None:
    server_name = "MIDI_AI_Studio_SingleInstance_v1_p10"
    mutex_name = rf"Global\MIDI_AI_Studio_P10_Test_{os.getpid()}_{int(time.time() * 1000)}"

    activated: list[str] = []
    first = SingleInstanceGuard(server_name=server_name,
                                on_activate=lambda: activated.append("1"),
                                mutex_name=mutex_name)
    assert first.start() is True, "首个实例必须拿到所有权"
    try:
        second = SingleInstanceGuard(server_name=server_name, mutex_name=mutex_name)
        assert second.start() is False, "第二实例必须让位并静默退出"
        deadline = time.time() + 5.0
        while not activated and time.time() < deadline:
            app.processEvents()
            time.sleep(0.02)
        assert activated == ["1"], f"首实例未收到 ACTIVATE 回执：{activated}"
        print("  第二实例发 ACTIVATE → 首实例收到唤起并回执：PASS")

        # 首实例让出名字后，新实例能正常接管（不留死锁）
        first.stop()
        app.processEvents()
        third = SingleInstanceGuard(server_name=server_name, mutex_name=mutex_name)
        assert third.start() is True, "首实例退出后互斥量/服务名未被释放"
        third.stop()
        print("  首实例停止后新实例可接管：PASS")
    finally:
        first.stop()

    # 崩溃残留：互斥量被占但没有任何进程应答 → 清场后必须仍能打开
    stale_mutex = create_named_mutex(mutex_name)
    assert stale_mutex, "无法构造「残留互斥量」场景"
    guard = SingleInstanceGuard(server_name=server_name + "_stale", mutex_name=mutex_name)
    started = guard.start()
    close_named_mutex(stale_mutex)
    assert started is True, "互斥量残留且无人应答时必须自动清理并启动"
    guard.stop()
    print("  崩溃残留互斥量自动清理后正常启动：PASS")

    print("应用级单实例：PASS")


# ----------------------------------------------------------------------
def main() -> int:
    app = build_application([sys.argv[0]])
    failures: list[str] = []

    for runner in (test_miniwave_pixels, test_panel_miniwaves,
                   test_select_all_no_rebuild, test_single_instance):
        try:
            runner(app)
        except AssertionError as exc:
            failures.append(f"{runner.__name__}: {exc}")
            print(f"  FAIL {runner.__name__}: {exc}")

    if failures:
        print("P10 回归失败：")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("全部回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
