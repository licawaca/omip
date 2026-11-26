"""P5 真机体验回归：F01–F07（6 项交互 Bug 修复 + 音量 / 状态栏）。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p5_ux_fixes.py

覆盖点：
- F01 大波形点击换算：必须用「内容总宽 + 横向滚动偏移」，而不是
  click_x / viewport_width × 整首时长（高倍率缩放下会跳到曲尾）。
- F02 钢琴卷帘：scroll 停在高位（手动滚到尾部 / 切歌未归位）时，播放头
  先回到可视窗口，点击换算与画面一致。
- F03 工作台：16.1× 缩放下播放到 01:20，点波形中线仍定位在 01:20 附近。
- F04 单独播原曲时卷帘播放头与 MIDI 底部进度条保持静止；混音 / 单独 MIDI 才跟随。
- F05 文件行播放键为矢量 ▶ / ⏸ 图标（无 Emoji），固定 32×22，歌名标签水平伸展。
- F06 顶部控制栏只有 播放 / 停止 / 循环，重复的「回到开头」已移除。
- F07 状态栏显卡 / 显存文本完整显示，不出现省略号。
- F08 MIDI 通道补偿增益：50 : 50 下 MIDI 明显高于原曲，且不越界。
"""

from __future__ import annotations

import math
import os
import pathlib
import shutil
import sys
import tempfile
import time

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QEvent, QPointF, Qt, QThreadPool  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QPushButton  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.gpu import GpuStats  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.player import AudioPlayer, AudioSource, _MIDI_GAIN_BOOST  # noqa: E402
from midi_ai.gui.state import AppState  # noqa: E402
from midi_ai.gui.widgets.timeline_waveform import TimelineWaveform  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402

MIB = 1024 * 1024


def _press(widget, x: float, y: float) -> None:
    pos = QPointF(x, y)
    event = QMouseEvent(QEvent.Type.MouseButtonPress, pos, pos,
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier)
    widget.mousePressEvent(event)


def _pump(app, seconds: float = 0.05) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()


def main() -> int:
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    roll = workspace._roll
    canvas = roll._canvas
    wave = workspace._wave

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p5_"))
    try:
        # ---------------------------------------------------- F01 波形点击换算
        standalone = TimelineWaveform(height=96)
        standalone.resize(768, 96)
        total = 218.0
        sec_per_px = 0.018347
        start = 73.2
        standalone.set_time_total(total)
        standalone.set_view(start, sec_per_px)
        x = standalone.width() * 0.5
        expected = start + (x - 10.0) * sec_per_px
        assert abs(standalone.seconds_at(x) - expected) < 1e-9, \
            (standalone.seconds_at(x), expected)
        assert abs(standalone.x_of(expected) - x) < 1e-9
        # 旧写法 click_x / viewport_width × 整首时长 会落在曲尾附近
        buggy = x / standalone.width() * total
        assert abs(buggy - expected) > 5.0, (buggy, expected)
        got: list[float] = []
        standalone.seekRequested.connect(lambda s: got.append(s))
        _press(standalone, x, 48)
        assert got and abs(got[-1] - expected) < 1e-6, got
        print(f"  F01 波形点击按内容宽 + 滚动偏移换算（{expected:.3f}s）：PASS")

        # ---------------------------------------------------- F02 卷帘卡死滚动
        window.show()
        window.resize(1320, 860)
        _pump(app, 0.2)
        canvas.resize(900, 240)
        roll.set_total_seconds(total)
        canvas.set_time_total(total)
        wave.set_time_total(total)
        roll.set_zoom(16.1)
        roll.set_scroll(1.0)            # 手动滚到尾部后未归位
        roll._follow_box.setChecked(True)
        roll._follow_suspended_until = 0.0
        roll.set_position(80.0)
        _pump(app)
        assert not canvas.playhead_behind_window(), \
            f"播放头仍滚出内容区左侧 x={canvas.playhead_x():.1f}"
        # 往返换算必须自洽：画面上的指针位置反推回 80s
        assert abs(canvas.seconds_at(canvas.x_of(80.0)) - 80.0) < 1e-6, \
            canvas.seconds_at(canvas.x_of(80.0))
        # 点击画面中线应落在当前可视窗口内（≈80s 附近），而不是曲尾
        center = canvas.seconds_at(canvas.width() * 0.5)
        assert abs(center - 80.0) < 15.0, \
            f"点击画面中线落点异常 {center:.2f}s"
        assert center < total * 0.5, f"点击落到了曲尾 {center:.2f}s"
        print(f"  F02 滚动条卡在高位时播放头回到窗口（中线 {center:.2f}s）：PASS")

        # ---------------------------------------------------- F03 工作台联动
        workspace._sync_wave_view()
        _pump(app)
        assert abs(wave.view_start() - canvas.visible_start()) < 1e-6, \
            (wave.view_start(), canvas.visible_start())
        assert abs(wave.seconds_at(wave.x_of(80.0)) - 80.0) < 1e-6, \
            wave.seconds_at(wave.x_of(80.0))
        wave_center = wave.seconds_at(wave.width() * 0.5)
        assert abs(wave_center - center) < 5.0, \
            f"工作台波形与卷帘窗口不一致 {wave_center:.2f} vs {center:.2f}"
        assert wave_center < total * 0.6, \
            f"工作台波形中线落到了曲尾 {wave_center:.2f}s"
        print(f"  F03 16.1× 工作台波形中线定位 {wave_center:.2f}s：PASS")

        # ---------------------------------------------------- F04 原曲隔离卷帘
        roll.set_position_manual(0.0)
        roll._progress_bar.set_position_quietly(0)
        workspace._play_mode = "original"
        workspace.set_playhead(5.0)
        _pump(app)
        assert abs(canvas._position - 0.0) < 1e-6, \
            f"单独播原曲时卷帘播放头移动了 {canvas._position}"
        assert roll._progress_bar.value() == 0, \
            f"单独播原曲时 MIDI 进度条跟随了 {roll._progress_bar.value()}"
        assert abs(wave._playhead_sec - 5.0) < 1e-6, wave._playhead_sec
        workspace._play_mode = "mix"
        workspace.set_playhead(6.0)
        _pump(app)
        assert abs(canvas._position - 6.0) < 1e-6, canvas._position
        want = int(round(6.0 / total * 1000))
        assert abs(roll._progress_bar.value() - want) <= 1, \
            roll._progress_bar.value()
        workspace._play_mode = "midi"
        workspace.set_playhead(7.0)
        _pump(app)
        assert abs(canvas._position - 7.0) < 1e-6, canvas._position
        workspace._play_mode = "none"
        print("  F04 原曲通道卷帘静止、MIDI / 混音通道跟随：PASS")

        # ---------------------------------------------------- F05 文件行播放键
        from midi_ai.core.audio import AudioInfo
        from midi_ai.gui.widgets.elided_label import ElidedLabel

        sample = ROOT / "_research" / "test_so_sick_like.wav"
        song = tmp / "song.wav"
        shutil.copy(sample, song)
        item = state.add_file(AudioInfo(path=str(song), duration=12.0,
                                        sample_rate=44100, channels=2))
        state.file_changed.emit(0)
        _pump(app, 0.2)
        panel = workspace._panel
        file_plays = [b for b in panel._file_list.findChildren(QPushButton)
                      if b.objectName() == "filePlayBtn"]
        assert len(file_plays) == 1, f"文件行播放键数量 {len(file_plays)}"
        btn = file_plays[0]
        # 矢量图标按钮：不再有 Emoji / 文字（⏸ 在 Windows 上会渲染成彩色方块）
        assert btn.text() == "", f"文件行播放键仍有文字：{btn.text()!r}"
        assert not btn.icon().isNull(), "文件行播放键没有矢量图标"
        assert btn.width() == 32 and btn.height() == 22, \
            f"文件行播放键尺寸 {btn.width()}x{btn.height()}"
        # 歌名标签必须水平伸展（不被锁死宽度），才能消除播放键右侧留白
        names = [w for w in panel._file_list.findChildren(ElidedLabel)
                 if w.maximumWidth() != 16777215]
        assert not names, f"仍有锁死宽度的歌名标签 {len(names)} 个"
        # 播放键必须是行内最后一件且贴住右缘（右距 = 行布局右边距 4px），
        # 与下方各分离音轨行的播放键右缘对齐。
        row = btn.parent()
        assert row is not None, "文件行播放键没有父行容器"
        right_gap = row.width() - (btn.pos().x() + btn.width())
        assert 0 <= right_gap <= 8, f"文件行播放键未右对齐，右距 {right_gap}px"
        print(f"  F05 文件行播放键为矢量图标且歌名伸展（右距 {right_gap}px）：PASS")

        # ---------------------------------------------------- F06 顶部三键
        transport = workspace._transport
        assert transport._btn_play is not None
        assert transport._btn_stop is not None
        assert transport._btn_loop is not None
        assert not hasattr(transport, "_btn_home"), "回到开头按钮未移除"
        assert not hasattr(transport, "homeRequested"), "homeRequested 信号未清理"
        assert not hasattr(workspace, "_on_home_requested"), "home 槽未清理"
        print("  F06 顶部只保留 播放 / 停止 / 循环：PASS")

        # ---------------------------------------------------- F07 状态栏显卡文本
        stats = GpuStats(
            available=True,
            name="NVIDIA GeForce RTX 5070 Laptop GPU",
            total_bytes=int(8124 * MIB),
            used_bytes=int(1193 * MIB),
            torch_allocated_bytes=int(120 * MIB),
            torch_reserved_bytes=int(240 * MIB),
        )
        text = stats.short_describe()
        assert text == "RTX 5070 Laptop GPU · 显存 1193/8124 MiB · Torch 120/240 MiB", text
        assert "8124 MiB" in text and "…" not in text, text
        window.refresh_gpu(text)
        _pump(app)
        label = window._gpu_label
        assert label.full_text() == text, label.full_text()
        assert label.minimumWidth() >= label.fontMetrics().horizontalAdvance(text) + 8, \
            label.minimumWidth()
        rendered = label.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, label.minimumWidth() - 4
        )
        assert rendered == text, f"状态栏仍会省略：{rendered}"
        print(f"  F07 状态栏显卡文本完整显示：PASS（{text}）")

        # ---------------------------------------------------- F08 MIDI 音量补偿
        player = AudioPlayer()
        try:
            orig = AudioSource(str(tmp / "orig.wav"), "original")
            midi = AudioSource(str(tmp / "midi.wav"), "midi")
            shutil.copy(sample, tmp / "orig.wav")
            shutil.copy(sample, tmp / "midi.wav")
            player.set_sources([orig, midi])
            player.set_mix(0.5)
            g_orig = player._gain_for(orig)
            g_midi = player._gain_for(midi)
            assert g_orig > 0.0 and g_midi > 0.0, (g_orig, g_midi)
            assert g_midi > g_orig, \
                f"50:50 下 MIDI 应明显大于原曲，实际 {g_midi} vs {g_orig}"
            assert g_midi <= 1.0 and g_orig <= 1.0, (g_midi, g_orig)
            # 补偿系数就是两者的差值来源（原曲 0.8×cos45°，MIDI 1.0×boost×sin45°）
            want_midi = _MIDI_GAIN_BOOST * math.sin(math.pi / 4.0)
            want_orig = 0.8 * math.cos(math.pi / 4.0)
            assert abs(g_midi - min(1.0, want_midi)) < 1e-6, (g_midi, want_midi)
            assert abs(g_orig - want_orig) < 1e-6, (g_orig, want_orig)
            # 纯 MIDI 端不被推爆
            player.set_mix(1.0)
            assert player._gain_for(midi) <= 1.0, player._gain_for(midi)
            print(
                f"  F08 50:50 MIDI 增益 {g_midi:.3f} > 原曲 {g_orig:.3f}：PASS"
            )
        finally:
            player.stop()
    finally:
        try:
            window._player.stop()
            app.processEvents()
            QThreadPool.globalInstance().waitForDone(5000)
            tm.shutdown()
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(tmp, ignore_errors=True)

    print("P5 体验回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
