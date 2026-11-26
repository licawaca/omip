"""P2 时间轴与波形目标回归：B01–B03 / C01–C06。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p2_timeline.py

覆盖点：
- 大波形跟随当前播放目标（原曲 / 单条音轨 / 多轨混合），不再永远是原曲。
- 点击大波形只按当前目标定位，不会把播放目标切回原曲。
- 点击 / 拖动底部进度条直接定位，不要求按中小圆点。
- 钢琴卷帘播放指针可按住拖动。
- DAW 跟随：放大后指针到中间即锁定，时间轴向左滚；末尾继续右移到尾部。
- 原曲与 MIDI 共享同一时间基准。
"""

from __future__ import annotations

import os
import shutil
import sys
import pathlib
import tempfile
import time

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QEvent, QPointF, Qt, QThreadPool  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState, TranscriptionResult  # noqa: E402

import _models_fixture  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"


def _press(widget, x: float, y: float, button=Qt.MouseButton.LeftButton):
    pos = QPointF(x, y)
    event = QMouseEvent(QEvent.Type.MouseButtonPress, pos, pos, button, button,
                        Qt.KeyboardModifier.NoModifier)
    widget.mousePressEvent(event)


def _move(widget, x: float, y: float, buttons=Qt.MouseButton.LeftButton):
    pos = QPointF(x, y)
    event = QMouseEvent(QEvent.Type.MouseMove, pos, pos, Qt.MouseButton.NoButton,
                        buttons, Qt.KeyboardModifier.NoModifier)
    widget.mouseMoveEvent(event)


def _release(widget, x: float, y: float):
    pos = QPointF(x, y)
    event = QMouseEvent(QEvent.Type.MouseButtonRelease, pos, pos,
                        Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier)
    widget.mouseReleaseEvent(event)


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_tl_models_"))
    settings_backup = _models_fixture.install(
        model_tmp, real_from=_models_fixture.real_models_dir(ROOT))
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    panel = workspace._panel
    roll = workspace._roll
    canvas = roll._canvas

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_tl_"))
    try:
        item = state.add_file(AudioInfo(path=str(tmp / "song.wav"), duration=20.0,
                                        sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "song.wav")
        stems = []
        for key in ("drums", "bass", "other", "vocals"):
            p = tmp / f"{key}.wav"
            shutil.copy(SAMPLE, p)
            stems.append(Stem(key=key, name=key, path=p, duration=20.0,
                              sample_rate=44100, channels=2))
        item.stems = stems
        project = MidiProject(tracks=[MidiTrack(name="Piano", notes=[
            MidiNote(start=0.0, end=0.5, pitch=60),
            MidiNote(start=19.5, end=20.0, pitch=64),
        ])])
        render = tmp / "render.wav"
        shutil.copy(SAMPLE, render)
        item.results = [TranscriptionResult(
            task_id="t9100", engine="transkun", source="original", project=project,
            midi_path=tmp / "a.mid", render_path=render, variant="final",
            raw_note_count=2, final_note_count=2,
        )]
        item.selected_result_id = item.results[0].result_id
        state.file_changed.emit(0)
        workspace._set_active(0, force=True)
        workspace._apply_result(item, item.results[0])
        window.show()
        window.resize(1320, 860)
        for _ in range(3):
            app.processEvents()
        workspace._wave_loader.wait_for_all(20000)

        # ---------------------------------------------------- B01 原曲波形
        workspace._play(0, "original")
        app.processEvents()
        workspace._wave_loader.wait_for_all(20000)
        app.processEvents()
        spec, parts = workspace._wave_spec(0)
        assert spec[0] == "play" and len(parts) == 1, (spec, parts)
        assert parts[0][0].endswith("song.wav"), parts[0][0]
        assert "原曲" in workspace._wave_target_label.full_text(), \
            workspace._wave_target_label.full_text()
        print("  B01 播原曲时大波形指向原曲：PASS")

        # ---------------------------------------------------- B02 单条音轨
        workspace._play_stem(0, "bass")
        app.processEvents()
        workspace._wave_loader.wait_for_all(20000)
        app.processEvents()
        spec, parts = workspace._wave_spec(0)
        # 分轨试听：主波形保持「波形：原曲」，进度线只在贝斯迷你波形上移动
        assert spec[0] == "original", spec
        assert parts and parts[0][0].endswith("song.wav"), parts
        label = workspace._wave_target_label.full_text()
        assert label == "波形：原曲", label
        assert "贝斯" not in label, label
        bass_wave = panel._stem_rows["bass"]["wave"]
        assert bass_wave.peaks() is not None and len(bass_wave.peaks()) > 0
        print("  B02 单独播贝斯：主波形保持原曲、迷你波形为贝斯：PASS")

        # ---------------------------------------------------- B03 鼓
        workspace._play_stem(0, "drums")
        app.processEvents()
        workspace._wave_loader.wait_for_all(20000)
        app.processEvents()
        spec, parts = workspace._wave_spec(0)
        assert spec[0] == "original", spec
        assert parts and parts[0][0].endswith("song.wav"), parts
        assert workspace._wave_target_label.full_text() == "波形：原曲"
        drums_wave = panel._stem_rows["drums"]["wave"]
        assert drums_wave.peaks() is not None and len(drums_wave.peaks()) > 0
        print("  B03 单独播鼓：主波形保持原曲、迷你波形为鼓：PASS")

        # ---------------------------------------------------- 多轨混合波形
        # 复选框完全手动勾选：勾两条再启动多轨混音
        panel._stem_rows["bass"]["check"].setChecked(True)
        panel._stem_rows["drums"]["check"].setChecked(True)
        workspace._play_stems(0)
        app.processEvents()
        workspace._wave_loader.wait_for_all(20000)
        app.processEvents()
        spec, parts = workspace._wave_spec(0)
        # 多轨分轨试听同样不切主波形
        assert spec[0] == "original", spec
        assert workspace._wave_target_label.full_text() == "波形：原曲"
        for key in ("bass", "drums"):
            wave = panel._stem_rows[key]["wave"]
            assert wave.peaks() is not None and len(wave.peaks()) > 0, key
        # 顶部播放键保持「▶ 播放」，不被分轨试听接管
        assert workspace._transport._preview_mode is True
        assert workspace._transport._btn_play.text() == "播放"
        print("  B01-B03 多轨分轨试听不切主波形、顶部键保持播放：PASS")

        # ---------------------------------------------------- C01 点大波形保持目标
        # 先停掉上一轮多轨试听并清空勾选（新规则下勾选轨的 ▶ 走多轨混音），
        # 确保这次 _play_stem 是「单轨启动」而不是「多轨混音 / 原地暂停」
        workspace._stop_playback()
        app.processEvents()
        panel._stem_rows["bass"]["check"].setChecked(False)
        panel._stem_rows["drums"]["check"].setChecked(False)
        app.processEvents()
        workspace._play_stem(0, "bass")
        app.processEvents()
        froms: list = []
        workspace.playFromRequested.connect(lambda s, i, t: froms.append((s, i, t)))
        seeks: list = []
        workspace.seekAudioRequested.connect(lambda t: seeks.append(t))
        window._player.seek(1.0)
        app.processEvents()
        wave = workspace._wave
        _press(wave, wave.width() * 0.5, wave.height() * 0.5)
        app.processEvents()
        assert seeks, "正在播放时点大波形应发出 seek，而不是换源播放"
        assert not froms, "点大波形不应重新发起播放"
        roles = [s.role for s in workspace._playing_sources]
        assert roles == ["stem"], roles
        print("  C01 点大波形按当前目标定位不换源：PASS")

        # ---------------------------------------------------- C02 点进度条定位
        roll_seeks: list = []
        roll.seekRequested.connect(lambda f: roll_seeks.append(f))
        bar = roll._progress_bar
        assert bar.width() > 0
        _press(bar, bar.width() * 0.75, bar.height() * 0.5)
        _release(bar, bar.width() * 0.75, bar.height() * 0.5)
        app.processEvents()
        assert roll_seeks, "点击进度条未发出定位请求"
        assert abs(roll_seeks[-1] - 0.75) < 0.06, roll_seeks[-1]
        assert abs(canvas._position - 15.0) < 1.5, canvas._position
        print("  C02 点击进度条任意位置直接定位：PASS")

        # ---------------------------------------------------- C03 拖动播放指针
        roll.set_zoom(4.0)
        roll.set_position_manual(0.0)
        app.processEvents()
        total = canvas.total_seconds()
        assert total >= 19.5, total
        canvas.resize(900, 240)
        app.processEvents()
        px = canvas.playhead_x()
        assert px > 0
        _press(canvas, px, 40)
        assert canvas._dragging_playhead, "按在指针上应进入拖动状态"
        _move(canvas, px + 120, 40)
        _release(canvas, px + 120, 40)
        app.processEvents()
        assert canvas._position > 0.5, canvas._position
        print(f"  C03 按住播放指针拖动到 {canvas._position:.2f}s：PASS")

        # ---------------------------------------------------- C04 DAW 跟随滚动
        roll._fit()
        roll.set_zoom(4.0)
        roll.set_scroll(0.0)
        roll._follow_box.setChecked(True)
        roll._follow_suspended_until = 0.0
        roll.set_position(0.0)
        app.processEvents()
        assert canvas.scroll() == 0.0
        # 指针还没走到中间：不滚动
        roll.set_position(total * 0.10)
        app.processEvents()
        assert canvas.scroll() == 0.0, canvas.scroll()
        # 越过中间：时间轴开始向左滚，指针停在中间附近
        roll.set_position(total * 0.5)
        app.processEvents()
        assert canvas.scroll() > 0.0, "指针过中间后时间轴未滚动"
        frac = canvas.position_x_frac()
        assert abs(frac - 0.5) < 0.06, frac
        # 继续播放：指针仍在中间，滚动单调增加
        scroll_before = canvas.scroll()
        roll.set_position(total * 0.7)
        app.processEvents()
        assert canvas.scroll() > scroll_before, "跟随滚动未继续"
        assert abs(canvas.position_x_frac() - 0.5) < 0.06, canvas.position_x_frac()
        print("  C04 指针到中间后锁定、时间轴自动滚动：PASS")

        # ---------------------------------------------------- C05 尾部
        roll.set_position(total - 0.01)
        app.processEvents()
        assert canvas.scroll() > 0.99, canvas.scroll()
        assert canvas.position_x_frac() > 0.94, canvas.position_x_frac()
        print("  C05 播放到尾部指针到达右端：PASS")

        # 手动滚动后自动跟随短暂关闭，不抢用户操作
        roll.set_zoom(4.0)
        roll.set_position(total * 0.2)
        roll._scroll_bar.setValue(200)
        app.processEvents()
        assert roll._follow_suspended_until > time.monotonic() - 0.5
        suspended_scroll = canvas.scroll()
        roll.set_position(total * 0.25)
        app.processEvents()
        assert abs(canvas.scroll() - suspended_scroll) < 1e-9, "手动滚动后仍被自动跟随覆盖"
        print("  C04 手动滚动时暂停自动跟随：PASS")

        # ---------------------------------------------------- C06 原曲与 MIDI 同步
        roll._fit()
        workspace._play(0, "both")
        app.processEvents()
        assert abs(canvas.total_seconds() - max(item.info.duration,
                                                project.duration)) < 1e-6
        workspace.set_playhead(5.0)
        app.processEvents()
        assert abs(canvas._position - 5.0) < 1e-6
        assert abs(workspace._wave._playhead_sec - 5.0) < 0.05, \
            workspace._wave._playhead_sec
        print("  C06 原曲与 MIDI 共用同一时间基准：PASS")
    finally:
        window._player.stop()
        QThreadPool.globalInstance().waitForDone(5000)
        tm.shutdown()
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)

    print("P2 时间轴回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
