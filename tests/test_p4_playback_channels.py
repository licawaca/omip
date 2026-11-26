"""P4 播放通道分工与行内控件回归：Q01–Q06。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p4_playback_channels.py

覆盖点（真机回归的 4 项需求）：
- Q01 行内勾选框 / M / S / ▶ 四边闭合、播放键为矢量图标不裁切。
- Q02 播放通道互不串扰：顶部混音 / 原曲行 / MIDI 轨行 / 分轨行；
  单轨独播不自动勾选，勾选多轨后点顶部键切到多轨混音。
- Q03 分轨试听的视图隔离：主波形保持「波形：原曲」、卷帘播放头与主波形
  播放头静止，只有该轨迷你波形移动。
- Q04 停止 / 暂停态点击、拖动波形与卷帘进度条只定位，绝不自动播放；
  原本播放中才在定位后继续播放。
- Q05 顶部进度条在分轨试听时不作为分轨控制器。
"""

from __future__ import annotations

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
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState, TranscriptionResult  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"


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


def _row_fits(widgets) -> bool:
    """行内固定件总宽 + 间距 + 边距不得超出 holder。"""
    holder = widgets["holder"]
    lay = holder.layout().itemAt(0).layout()
    total = 0
    count = 0
    for j in range(lay.count()):
        w = lay.itemAt(j).widget()
        if w is None:
            continue
        total += w.width()
        count += 1
    return total + 2 * max(0, count - 1) + 4 <= holder.width() + 1


def main() -> int:
    # Windows 控制台默认 GBK，断言文案里的 ▶ 会 UnicodeEncodeError
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    panel = workspace._panel
    roll = workspace._roll
    canvas = roll._canvas
    player = window._player

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p4_ch_"))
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
            task_id="t9400", engine="transkun", source="original", project=project,
            midi_path=tmp / "a.mid", render_path=render, variant="final",
            raw_note_count=2, final_note_count=2,
        )]
        item.selected_result_id = item.results[0].result_id
        state.file_changed.emit(0)
        workspace._set_active(0, force=True)
        workspace._apply_result(item, item.results[0])
        window.show()
        window.resize(1320, 860)
        _pump(app, 0.2)
        workspace._wave_loader.wait_for_all(20000)

        # ------------------------------------------------ Q01 行内控件不裁切
        panel._btn_stems.setChecked(True)
        _pump(app, 0.2)
        checked = 0
        for key, row in panel._stem_rows.items():
            check = row.get("check")
            assert check is not None, f"分离音轨行 {key} 缺少勾选框"
            checked += 1
            assert check.width() >= 20, \
                f"stem/{key} 勾选框被裁切 w={check.width()}"
            assert row["mute"].width() == 24 and row["mute"].height() == 22, \
                f"stem/{key} M 尺寸应固定 24×22，实际 {row['mute'].width()}×{row['mute'].height()}"
            assert row["solo"].width() == 24 and row["solo"].height() == 22, \
                f"stem/{key} S 尺寸应固定 24×22，实际 {row['solo'].width()}×{row['solo'].height()}"
            assert row["play"].width() >= 32, \
                f"stem/{key} ▶ 被裁切 w={row['play'].width()}"
            assert _row_fits(row), f"stem/{key} 行内件总宽超出 holder"
        assert checked == len(panel._stem_rows) > 0, "分离音轨行缺少勾选框"
        assert not hasattr(panel, "_track_rows"), "左侧面板仍保留已删除的 MIDI 乐器行"
        file_plays = [b for b in panel._file_list.findChildren(QPushButton)
                      if b.objectName() == "filePlayBtn"]
        assert len(file_plays) == 1, f"文件行原曲播放键数量 {len(file_plays)}"
        # 播放键改为矢量图标：无 Emoji / 文字，固定 32×22
        assert file_plays[0].text() == "", file_plays[0].text()
        assert not file_plays[0].icon().isNull(), "文件行播放键缺少矢量图标"
        assert file_plays[0].width() == 32, file_plays[0].width()
        print("  Q01 行内勾选框 / M / S / ▶ 与文件行矢量播放键：PASS")

        # ------------------------------------------------ Q02 四路播放通道
        # ① 顶部主播放栏 = 原曲 + MIDI 混音
        workspace._play(0, "both")
        _pump(app)
        assert [s.role for s in player.sources] == ["original", "midi"], \
            [s.role for s in player.sources]
        assert workspace._play_mode == "mix", workspace._play_mode
        assert workspace._transport._preview_mode is False
        assert workspace._transport._btn_play.text() == "暂停"
        print("  Q02 ① 顶部 ▶ = 原曲 + MIDI 混音：PASS")

        # ② 左侧原曲行 ▶ = 只有原曲
        file_plays[0].click()
        _pump(app)
        assert [s.role for s in player.sources] == ["original"], \
            [s.role for s in player.sources]
        assert workspace._play_mode == "original", workspace._play_mode
        assert workspace._transport._preview_mode is True
        assert workspace._transport._btn_play.text() == "播放", \
            workspace._transport._btn_play.text()
        print("  Q02 ② 原曲行 ▶ 只播原曲，顶部键保持播放：PASS")

        # ③ 顶部栏 ORIG↔MIDI 拉到最右 = 只有 MIDI
        workspace._play(0, "midi")
        _pump(app)
        assert [s.role for s in player.sources] == ["midi"], \
            [s.role for s in player.sources]
        assert workspace._play_mode == "midi", workspace._play_mode
        assert workspace._transport._preview_mode is True
        assert workspace._transport._btn_play.text() == "播放"
        print("  Q02 ③ MIDI 轨行 ▶ 只播 MIDI，顶部键保持播放：PASS")

        # ④ 分轨行 ▶ = 只有分轨，顶部键保持「▶ 播放」；单轨独播不自动勾选
        workspace._play_stem(0, "drums")
        _pump(app)
        assert [s.role for s in player.sources] == ["stem"], \
            [s.role for s in player.sources]
        assert workspace._play_mode == "stem", workspace._play_mode
        assert workspace._transport._preview_mode is True
        assert workspace._transport._btn_play.text() == "播放"
        assert "drums" not in state.files[0].selected_stems, \
            f"单轨独播自动勾选了：{state.files[0].selected_stems}"
        # 手动勾选两条（仍保持单轨独播语义：勾选不中途切轨）
        panel._stem_rows["drums"]["check"].setChecked(True)
        panel._stem_rows["bass"]["check"].setChecked(True)
        _pump(app)
        assert [s.role for s in player.sources] == ["stem"], \
            [s.role for s in player.sources]
        print("  Q02 ④ 分轨试听（单轨）顶部键保持 ▶ 播放：PASS")

        # ⑤ 顶部主播放键只负责「原曲 + MIDI」：勾选两条后点已勾选音轨 ▶ 进入
        #    多轨混音（顶部接管为 ⏸）→ 点顶部 ⏸ 正常暂停 → 再点顶部 ▶ 切回
        #    原曲+MIDI 且音轨播放态清零；再点已勾选音轨 ▶ 恢复多轨。
        panel._stem_rows["bass"]["play"].click()
        _pump(app)
        assert [s.role for s in player.sources] == ["stem", "stem"], \
            [s.role for s in player.sources]
        assert workspace._play_mode == "stem", workspace._play_mode
        assert workspace._transport_owns is True
        assert workspace._transport._btn_play.text() == "暂停"
        workspace._transport._btn_play.click()
        _pump(app)
        assert workspace._play_mode == "stem", workspace._play_mode
        assert not player.play_intent, "顶部⏸未暂停音轨混音"
        workspace._transport._btn_play.click()
        _pump(app)
        assert [s.role for s in player.sources] == ["original", "midi"], \
            [s.role for s in player.sources]
        assert workspace._play_mode == "mix", workspace._play_mode
        assert workspace._transport._preview_mode is False
        assert workspace._transport._btn_play.text() == "暂停"
        assert workspace._transport_owns is True
        assert not panel._stem_rows["drums"]["play"].isChecked()
        assert not panel._stem_rows["bass"]["play"].isChecked()
        # 再点已勾选音轨的 ▶ → 全部已勾选轨恢复混音
        panel._stem_rows["bass"]["play"].click()
        _pump(app)
        assert [s.role for s in player.sources] == ["stem", "stem"], \
            [s.role for s in player.sources]
        assert workspace._play_mode == "stem", workspace._play_mode
        assert panel._stem_rows["drums"]["play"].isChecked()
        assert panel._stem_rows["bass"]["play"].isChecked()
        print("  Q02 ⑤ 顶部键严格切回原曲+MIDI，音轨键恢复多轨混音：PASS")

        # ------------------------------------------------ Q03 分轨视图隔离
        # 先停止并清空勾选（新规则下勾选轨的 ▶ 走多轨混音，单轨试听需未勾选），
        # 把卷帘 / 主波形播放头放到 3s
        workspace._stop_playback()
        _pump(app)
        panel._stem_rows["drums"]["check"].setChecked(False)
        panel._stem_rows["bass"]["check"].setChecked(False)
        _pump(app)
        workspace.set_playhead(3.0)
        _pump(app)
        assert abs(canvas._position - 3.0) < 1e-6, canvas._position
        assert abs(workspace._wave._playhead_sec - 3.0) < 1e-6
        # 再切到分轨试听
        workspace._play_stem(0, "drums")
        _pump(app)
        workspace.set_playhead(5.0)
        _pump(app)
        # 卷帘播放头不动
        assert abs(canvas._position - 3.0) < 1e-6, \
            f"分轨试听拖动卷帘 position={canvas._position}"
        # 主波形播放头不动（保持隐藏），且主波形仍是原曲
        assert workspace._wave._playhead_sec < 0.0, \
            workspace._wave._playhead_sec
        spec, parts = workspace._wave_spec(0)
        assert spec[0] == "original", spec
        assert workspace._wave_target_label.full_text() == "波形：原曲"
        # 只有鼓的迷你波形移动（跟随真实播放位置）
        drums_wave = panel._stem_rows["drums"]["wave"]
        real_frac = player.position() / 20.0
        assert 0.0 <= drums_wave._playhead <= 1.0, drums_wave._playhead
        assert abs(drums_wave._playhead - real_frac) < 0.05, \
            (drums_wave._playhead, real_frac)
        assert drums_wave.peaks() is not None and len(drums_wave.peaks()) > 0
        print("  Q03 分轨试听：主波形保持原曲、卷帘静止、迷你波形移动：PASS")

        # ------------------------------------------------ Q05 顶部进度条隔离
        workspace._transport._slider.set_position_quietly(0)
        workspace.set_playhead(7.0)
        _pump(app, 0.2)
        assert workspace._transport._slider.value() == 0, \
            f"分轨试听顶部进度条跟随了 {workspace._transport._slider.value()}"
        print("  Q05 分轨试听时顶部进度条不作为分轨控制器：PASS")

        # ------------------------------------------------ Q04 定位不自动播放
        workspace._stop_playback()
        _pump(app)
        assert not player.play_intent, "停止后 play_intent 未清零"
        assert player.position() == 0.0

        wave = workspace._wave
        x = wave.width() * 0.5
        expected = wave.seconds_at(x)
        _press(wave, x, wave.height() / 2)
        _pump(app)
        assert not player.play_intent, "停止态点大波形自动播放了"
        assert player.position() == 0.0, player.position()
        assert abs(canvas._position - expected) < 1e-6, canvas._position
        assert abs(wave._playhead_sec - expected) < 1e-6, wave._playhead_sec
        print("  Q04 ① 停止态点大波形只定位不播放：PASS")

        roll._on_progress_seek(0.25)
        _pump(app)
        assert not player.play_intent, "停止态点卷帘进度条自动播放了"
        assert abs(canvas._position - 5.0) < 1e-6, canvas._position
        print("  Q04 ② 停止态点卷帘进度条只定位不播放：PASS")

        drums_wave = panel._stem_rows["drums"]["wave"]
        _press(drums_wave, drums_wave.width() * 0.5, drums_wave.height() / 2)
        _pump(app)
        assert not player.play_intent, "停止态点分轨迷你波形自动播放了"
        assert abs(drums_wave._playhead - 0.5) < 1e-6, drums_wave._playhead
        print("  Q04 ③ 停止态点分轨迷你波形只定位不播放：PASS")

        # 播放中：点击波形定位后继续播放
        workspace._play(0, "both")
        _pump(app)
        assert player.play_intent
        x = wave.width() * 0.5
        expected = wave.seconds_at(x)
        _press(wave, x, wave.height() / 2)
        _pump(app)
        assert player.play_intent, "播放中点波形后停止播放"
        assert abs(player.position() - expected) < 1.5, \
            (expected, player.position())
        print("  Q04 ④ 播放中点波形定位后继续播放：PASS")

        print("P4 播放通道回归：PASS")
        return 0
    finally:
        try:
            window._player.stop()
            app.processEvents()
            QThreadPool.globalInstance().waitForDone(5000)
            tm.shutdown()
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
