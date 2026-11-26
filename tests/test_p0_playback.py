"""P0 交互回归：试听语义、多选音轨动态播放、MIDI 进度条同步与拖动。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p0_playback.py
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

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.player import AudioSource  # noqa: E402
from midi_ai.gui.state import AppState, TranscriptionResult  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtMultimedia import QMediaPlayer  # noqa: E402

import _models_fixture  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"


def _real_stems(tmp: pathlib.Path) -> list[Stem]:
    keys = ["drums", "bass", "other", "vocals"]
    stems = []
    for i, key in enumerate(keys):
        path = tmp / f"{i}_{key}.wav"
        shutil.copy(SAMPLE, path)
        stems.append(Stem(key=key, name=key, path=path, duration=20.0,
                          sample_rate=44100, channels=2))
    return stems


def _project(duration: float = 20.0) -> MidiProject:
    return MidiProject(tracks=[MidiTrack(name="Piano", notes=[
        MidiNote(start=0.0, end=0.5, pitch=60),
        MidiNote(start=duration - 0.5, end=duration, pitch=64),
    ])])


def _result(task_id: str, project: MidiProject, render_path: pathlib.Path):
    return TranscriptionResult(
        task_id=task_id, engine="transkun", source="original", project=project,
        midi_path=pathlib.Path(f"{task_id}.mid"), render_path=render_path,
        variant="final", raw_note_count=2, final_note_count=2, removed_count=0,
    )


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p0_play_models_"))
    settings_backup = _models_fixture.install(
        model_tmp, real_from=_models_fixture.real_models_dir(ROOT))
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    player = window._player
    panel = workspace._panel

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p0_play_"))
    try:
        # ---------------------------------------------------------- 试听语义
        item = state.add_file(AudioInfo(
            path=str(tmp / "song.wav"), duration=20.0, sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "song.wav")
        item.stems = _real_stems(tmp)
        state.file_changed.emit(0)

        render = tmp / "render.wav"
        shutil.copy(SAMPLE, render)
        item.results = [_result("t0001", _project(20.0), render)]
        item.selected_result_id = item.results[0].result_id
        state.file_changed.emit(0)

        seen: list[tuple[list, int]] = []
        workspace.playAudioRequested.connect(lambda s, i: seen.append((s, i)))

        workspace._play(0, "midi")
        assert len(seen) == 1, "试听 MIDI 未发出播放请求"
        srcs = seen[-1][0]
        assert len(srcs) == 1 and srcs[0].role == "midi", [s.role for s in srcs]
        print("  P0-11 试听只播 MIDI：PASS")

        workspace._play(0, "original")
        srcs = seen[-1][0]
        assert len(srcs) == 1 and srcs[0].role == "original", [s.role for s in srcs]
        print("  P0-11 播放原曲只播原曲：PASS")

        workspace._play(0, "both")
        srcs = seen[-1][0]
        roles = [s.role for s in srcs]
        assert roles == ["original", "midi"], roles
        print("  P0-11 混合试听=原曲+MIDI：PASS")

        # ------------------------------------------- ORIG ↔ MIDI 混音滑块
        workspace._transport.set_mix(0.0)
        app.processEvents()
        assert abs(player.mix()) < 1e-6, player.mix()
        workspace._transport.set_mix(1.0)
        app.processEvents()
        assert abs(player.mix() - 1.0) < 1e-6, player.mix()
        workspace._transport.set_mix(0.5)
        app.processEvents()
        assert abs(player.mix() - 0.5) < 1e-6, player.mix()
        print("  P0-17 混音滑块连续可调：PASS")

        # ------------------------------------------------- 多选音轨动态加入/移除
        # 新交互：复选框完全由用户手动勾选；勾选 ≥1 条后点顶部键 = 多轨混音。
        updates: list[list] = []
        stops: list[bool] = []
        workspace.updateAudioRequested.connect(lambda s, i: updates.append(list(s)))
        workspace.stopAudioRequested.connect(lambda: stops.append(True))

        panel._stem_rows["drums"]["check"].setChecked(True)
        panel._stem_rows["bass"]["check"].setChecked(True)
        app.processEvents()
        assert item.selected_stems == ["bass", "drums"], item.selected_stems
        workspace._play_stems(0, transport_owns=True)
        assert workspace._play_mode == "stem", workspace._play_mode
        assert workspace._transport_owns is True
        # ffmpeg 后端启动约需 0.5~0.8s，等待真实位置推进
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.2:
                break
        before = player.position()
        assert before > 0.05, f"多轨混音未真正播放 position={before}"

        panel._stem_rows["other"]["check"].setChecked(True)
        app.processEvents()
        assert len(updates) == 1, f"勾选新音轨未增量更新：{len(updates)}"
        assert [s.role for s in updates[0]] == ["stem", "stem", "stem"], len(updates[0])
        assert {s.extra["key"] for s in updates[0]} == {"drums", "bass", "other"}
        after = player.position()
        assert after > 0.05, "增量更新把播放位置重置到 0"
        assert abs(after - before) < 1.5, f"位置跳变 before={before} after={after}"
        print("  P0-12 多轨混音中勾选新音轨从当前位置加入：PASS")

        panel._stem_rows["drums"]["check"].setChecked(False)
        app.processEvents()
        assert len(updates) == 2, f"取消勾选未增量更新：{len(updates)}"
        assert {s.extra["key"] for s in updates[1]} == {"bass", "other"}, len(updates[1])
        assert not stops, "移除一条音轨不应停止其它音轨"
        print("  P0-12 多轨混音中取消勾选立即移出：PASS")

        panel._stem_rows["bass"]["check"].setChecked(False)
        panel._stem_rows["other"]["check"].setChecked(False)
        app.processEvents()
        assert len(stops) == 1, "全部取消后未停止"
        print("  P0-12 全部取消后停止：PASS")

        # ------------------------------------------------- 独立静音
        mutes: list[tuple[str, bool]] = []
        workspace.sourceMuteRequested.connect(lambda p, m: mutes.append((p, m)))
        panel._stem_rows["bass"]["mute"].setChecked(True)
        app.processEvents()
        assert len(mutes) == 1 and mutes[0][1] is True, mutes
        assert panel.stem_state("bass")["muted"], "面板未记录静音状态"
        player.set_sources([AudioSource(str(item.stems[1].path), "stem", volume=1.0)])
        player.set_role_muted("stem", True)
        assert player.role_muted("stem")
        assert player._outputs[0].volume() < 1e-6, player._outputs[0].volume()
        player.set_role_muted("stem", False)
        assert player._outputs[0].volume() > 0.99, player._outputs[0].volume()
        assert abs(player.role_volume("stem") - 1.0) < 1e-6, "静音不得改音量"
        print("  P0-14 音轨/角色独立静音且不重启：PASS")

        # ------------------------------------------------- 播放刚开始时勾选新轨
        for key in list(panel._stem_rows):
            panel._stem_rows[key]["check"].setChecked(False)
        app.processEvents()
        panel._stem_rows["drums"]["check"].setChecked(True)
        workspace._play_stems(0, transport_owns=True)
        app.processEvents()
        # 不等待位置推进，立刻勾选第二条，验证启动竞争已修复
        panel._stem_rows["bass"]["check"].setChecked(True)
        app.processEvents()
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.2:
                break
        assert len(player._players) == 2, len(player._players)
        assert player.is_playing, "播放刚开始时勾选新轨后未进入播放"
        states = [p.playbackState() for p in player._players]
        assert all(s != QMediaPlayer.PlaybackState.StoppedState for s in states), states
        pos = player.position()
        assert pos > 0.05, f"新轨加入后位置未推进 position={pos}"
        print("  P0-12 多轨混音刚开始时勾选新轨立即加入：PASS")

        panel._stem_rows["bass"]["check"].setChecked(False)
        app.processEvents()

        # ------------------------------------------------- 进度条同步与拖动定位
        project = _project(20.0)
        workspace._apply_result(item, item.results[0])
        workspace._play(0, "midi")
        app.processEvents()
        workspace.set_playhead(5.0)
        assert abs(workspace._roll._canvas._position - 5.0) < 1e-6, \
            workspace._roll._canvas._position
        value = workspace._roll._progress_bar.value()
        assert value == 250, f"进度条未跟随 value={value}"
        print("  P0-13 进度条随播放位置更新：PASS")

        workspace._roll.set_position(0.0)
        seeks: list[float] = []
        workspace._roll.seekRequested.connect(lambda f: seeks.append(f))
        bar = workspace._roll._progress_bar
        bar.setValue(500)
        bar.sliderReleased.emit()
        app.processEvents()
        assert len(seeks) == 1 and abs(seeks[0] - 0.5) < 1e-6, seeks
        assert abs(workspace._roll._canvas._position - 10.0) < 1e-6, \
            workspace._roll._canvas._position
        print("  P0-13 进度条可拖动定位：PASS")

        # ------------------------------------------------- 点击进度条直接定位
        from PySide6.QtCore import QPoint  # noqa: PLC0415
        from PySide6.QtTest import QTest  # noqa: PLC0415

        # ffmpeg 后端启动需要时间，等真实位置推进后再验证定位
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.2:
                break

        roll_bar = workspace._roll._progress_bar
        roll_rect = roll_bar.rect()
        QTest.mouseClick(
            roll_bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
            QPoint(int(roll_rect.width() * 0.5), roll_rect.height() // 2))
        app.processEvents()
        assert roll_bar.ratio() > 0.4, f"点击 MIDI 进度条未定位 ratio={roll_bar.ratio()}"
        assert abs(player.position() - 10.0) < 1.5, \
            f"MIDI 进度条点击未 seek position={player.position()}"
        print("  P0-15 MIDI 进度条点击轨道直接定位：PASS")

        top_bar = workspace._transport._slider
        top_rect = top_bar.rect()
        QTest.mouseClick(
            top_bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
            QPoint(int(top_rect.width() * 0.2), top_rect.height() // 2))
        app.processEvents()
        assert top_bar.ratio() < 0.3, f"点击顶部进度条未定位 ratio={top_bar.ratio()}"
        assert abs(player.position() - 4.0) < 1.5, \
            f"顶部进度条点击未 seek position={player.position()}"
        assert player.is_playing, "点击进度条不应停止播放"
        assert [s.role for s in player.sources] == ["midi"], \
            f"点击进度条导致播放源切换 {[s.role for s in player.sources]}"
        print("  P0-15 顶部进度条点击定位并继续播放：PASS")

        # ------------------------------------------------- 暂停时点击进度条保持暂停
        player.pause()
        app.processEvents()
        QTest.mouseClick(
            top_bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
            QPoint(int(top_rect.width() * 0.8), top_rect.height() // 2))
        app.processEvents()
        time.sleep(0.3)
        app.processEvents()
        assert not player.is_playing, "暂停时点击进度条不应恢复播放"
        assert abs(player.position() - 16.0) < 1.5, \
            f"暂停时点击定位失败 position={player.position()}"
        print("  P0-15 暂停时点击进度条只更新位置：PASS")

        # ------------------------------------------------- 暂停后拖动保持暂停
        workspace._apply_result(item, item.results[0])
        workspace._play(0, "midi")
        app.processEvents()
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.2:
                break
        player.pause()
        app.processEvents()
        before = player.position()
        bar = workspace._roll._progress_bar
        bar.setValue(750)
        bar.sliderReleased.emit()
        app.processEvents()
        time.sleep(0.3)
        app.processEvents()
        assert not player.is_playing, "暂停后拖动进度条不应恢复播放"
        # 暂停态只移动卷帘播放头，不 seek 播放器（需求 4）
        assert abs(workspace._roll._canvas._position - 15.0) < 1e-6, \
            f"暂停后拖动未定位卷帘 position={workspace._roll._canvas._position}"
        assert abs(player.position() - before) < 1.0, \
            f"暂停后不应 seek 播放器 position={player.position()} before={before}"
        print("  P0-13 暂停后拖动定位保持暂停：PASS")

        # ------------------------------------------------- 混合试听音量不重启
        workspace._play(0, "both")
        app.processEvents()
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.2:
                break
        before = player.position()
        roles = [s.role for s in player.sources]
        assert roles == ["original", "midi"], roles
        player.set_original_volume(0.1)
        player.set_midi_volume(0.9)
        after = player.position()
        assert player.is_playing, "调音量不应停止播放"
        assert abs(after - before) < 1.5, f"调音量导致位置跳变 {before}->{after}"
        assert abs(player.original_volume() - 0.1) < 1e-6
        assert abs(player.midi_volume() - 0.9) < 1e-6
        print("  P0-14 混合试听独立音量且不重启：PASS")

        # ------------------------------------------------- 播放中连续改混音比例
        workspace._play(0, "both")
        app.processEvents()
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.5:
                break
        before = player.position()
        for value in (0.0, 0.25, 0.5, 0.75, 1.0, 0.5):
            workspace._transport.set_mix(value)
            app.processEvents()
            time.sleep(0.15)
            app.processEvents()
        assert player.is_playing, "改混音比例不应停止播放"
        after = player.position()
        assert after > before, f"改混音比例导致位置回退 {before}->{after}"
        assert abs(player.mix() - 0.5) < 1e-6, player.mix()
        print("  P0-17 播放中连续改混音比例不中断、不跳位：PASS")

        # ------------------------------------------------- 时长不一致：MIDI 比原曲短
        import numpy as np  # noqa: PLC0415
        import soundfile as sf  # noqa: PLC0415

        short = tmp / "short_midi.wav"
        sf.write(short, np.zeros(44100 * 5, dtype="float32"), 44100)
        item.results = [_result("t0003", _project(20.0), short)]
        item.selected_result_id = item.results[0].result_id
        state.file_changed.emit(0)
        workspace._play(0, "both")
        app.processEvents()
        # 两路元数据加载有先后，等全局时长稳定到预期最大值再断言
        for _ in range(60):
            time.sleep(0.1)
            app.processEvents()
            if player.duration() >= 19.0:
                break
        # 全局时长取两路最大（原曲 20s），而不是 MIDI 的 5s
        assert abs(player.duration() - 20.0) < 1.0, f"全局时长错误 {player.duration()}"
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.3:
                break
        # MIDI 5s 就结束，原曲应继续播放到 20s
        for _ in range(90):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 6.5:
                break
        assert player.position() > 6.0, \
            f"原曲未在 MIDI 结束后继续 position={player.position()}"
        assert player.is_playing, "MIDI 结束导致整体停止"
        print("  P0-18 原曲比 MIDI 长：MIDI 结束后原曲继续：PASS")

        # ------------------------------------------------- 时长不一致：MIDI 比原曲长
        long_midi = tmp / "long_midi.wav"
        sf.write(long_midi, np.zeros(44100 * 30, dtype="float32"), 44100)
        item.results = [_result("t0004", _project(20.0), long_midi)]
        item.selected_result_id = item.results[0].result_id
        state.file_changed.emit(0)
        workspace._play(0, "both")
        app.processEvents()
        for _ in range(60):
            time.sleep(0.1)
            app.processEvents()
            if player.duration() >= 29.0:
                break
        assert abs(player.duration() - 30.0) < 1.0, f"全局时长错误 {player.duration()}"
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.3:
                break
        # 原曲 20s 结束，MIDI 应继续到 30s（按真实播放速度等待）
        for _ in range(250):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 22.0:
                break
        assert player.position() > 21.0, \
            f"MIDI 未在原曲结束后继续 position={player.position()}"
        assert player.is_playing, "原曲结束导致整体停止"
        print("  P0-18 MIDI 比原曲长：原曲结束后 MIDI 继续：PASS")

        # ----------------------------------- 顶部键只控制「原曲+MIDI」混合
        # 顶部 ▷播放/⏸暂停 专属控制双轨混合：单轨 MIDI 试听时它保持未激活，
        # 点它不会「暂停单轨」，而是停掉单轨并启动混合。
        # 注意：只要还有手动勾选的音轨，顶部键就会优先播放多轨混音，
        # 所以这里先清空勾选，单独验证「原曲 + MIDI」混合通道。
        for key in list(panel._stem_rows):
            panel._stem_rows[key]["check"].setChecked(False)
        app.processEvents()
        assert item.selected_stems == [], item.selected_stems
        workspace._stop_playback()
        app.processEvents()

        # ① 单轨 MIDI 试听：顶部保持 ▷ 播放
        workspace._play(0, "midi")
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.4:
                break
        assert player.position() > 0.3, \
            f"单轨 MIDI 未真正播放 position={player.position()}"
        assert workspace._play_mode == "midi", workspace._play_mode
        assert workspace._transport._preview_mode, "单轨试听未进入预览模式"
        assert workspace._transport._btn_play.text() == "播放", \
            f"单轨试听时顶部键变成暂停：{workspace._transport._btn_play.text()}"
        held = player.position()
        # ② 点顶部：退出单轨 MIDI，启动「原曲+MIDI」混合
        workspace._transport._btn_play.click()
        time.sleep(0.2)
        app.processEvents()
        assert workspace._play_mode == "mix", workspace._play_mode
        assert workspace._transport_owns
        assert [s.role for s in player.sources] == ["original", "midi"], \
            [s.role for s in player.sources]
        assert workspace._transport._btn_play.text() == "暂停", \
            workspace._transport._btn_play.text()
        assert player.is_playing, "顶部键未能启动混合播放"
        # ③ 再点顶部：原地暂停混合
        held_mix = player.position()
        workspace._transport._btn_play.click()
        time.sleep(0.2)
        app.processEvents()
        assert not player.is_playing, "顶部键未暂停混合"
        assert workspace._play_mode == "mix", workspace._play_mode
        assert abs(player.position() - held_mix) < 0.35, \
            f"顶部暂停跳回开头 {held_mix}->{player.position()}"
        # ④ 再点：从暂停处继续
        workspace._transport._btn_play.click()
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.is_playing and player.position() > held_mix + 0.15:
                break
        assert player.is_playing, "顶部键未能从暂停处继续"
        assert player.position() > held_mix, "继续播放位置回退"
        assert held < 1.0, "单轨试听位置应从头开始"
        print("  P0-19 单轨试听顶部保持播放；顶部键只控制混合并可暂停/继续：PASS")

        # ② 波形点击路径（playFromRequested）：定位后保持单轨，顶部保持 ▷ 播放
        workspace._stop_playback()
        app.processEvents()
        workspace._emit_play_from(
            workspace._build_midi_sources(0), 0, "midi", 5.0)
        for _ in range(60):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 4.6:
                break
        assert player.position() > 4.0, \
            f"定位播放未生效 position={player.position()}"
        assert workspace._play_mode == "midi", \
            f"波形点击未同步播放模式 {workspace._play_mode}"
        assert workspace._playing_index == 0, workspace._playing_index
        assert workspace._transport._btn_play.text() == "播放", \
            f"单轨定位时顶部键变成暂停：{workspace._transport._btn_play.text()}"
        workspace._transport._btn_play.click()
        time.sleep(0.2)
        app.processEvents()
        assert workspace._play_mode == "mix", workspace._play_mode
        assert [s.role for s in player.sources] == ["original", "midi"], \
            [s.role for s in player.sources]
        print("  P0-20 波形定位单轨 → 顶部键保持播放并接管为混合：PASS")

        # ③ 从单轨切回混合：原曲音频源重新加载并与 MIDI 同步
        workspace._play(0, "both")
        roles = [s.role for s in player.sources]
        assert roles == ["original", "midi"], roles
        assert workspace._play_mode == "mix", workspace._play_mode
        for _ in range(40):
            time.sleep(0.1)
            app.processEvents()
            if player.position() > 0.3:
                break
        assert player.is_playing, "切回混合未恢复播放"
        assert player.position() > 0.2, \
            f"混合模式未从开头播放 position={player.position()}"
        assert player.original_volume() > 0.0, "原曲音频源未加载"
        print("  P0-21 单轨切回混合：原曲音频源恢复且出声：PASS")

        # ------------------------------------------------- 结果绑定不串台
        first = tmp / "render1.wav"
        shutil.copy(SAMPLE, first)
        item.results = [_result("t0001", _project(20.0), first)]
        item.selected_result_id = item.results[0].result_id
        state.file_changed.emit(0)
        second = tmp / "render2.wav"
        shutil.copy(SAMPLE, second)
        item.results.append(_result("t0002", _project(20.0), second))
        state.file_changed.emit(0)
        assert workspace._selected_result(0).task_id == "t0001", \
            workspace._selected_result(0).task_id
        workspace._result_box.setCurrentIndex(1)
        app.processEvents()
        assert workspace._selected_result(0).task_id == "t0002", \
            workspace._selected_result(0).task_id
        print("  P0-8 试听结果按选择绑定：PASS")

        # ------------------------------------------------- 切换结果更新时间轴
        item.selected_result_id = item.results[0].result_id
        workspace._result_box.setCurrentIndex(0)
        app.processEvents()
        assert workspace._roll_total > 0.0
        assert abs(workspace._roll._canvas._position) < 1e-6, "切换结果后播放头未归零"
        workspace.set_playhead(10.0)
        assert workspace._roll._progress_bar.value() == 500, \
            workspace._roll._progress_bar.value()
        print("  P0-13 切换 MIDI 结果后时间轴同步：PASS")

        # ------------------------------------------------- 音量互不影响
        player.set_original_volume(0.25)
        player.set_midi_volume(1.0)
        assert abs(player.original_volume() - 0.25) < 1e-6
        assert abs(player.midi_volume() - 1.0) < 1e-6, player.midi_volume()
        player.set_midi_volume(0.4)
        assert abs(player.original_volume() - 0.25) < 1e-6, player.original_volume()
        print("  P0-14 原曲/MIDI 音量互不影响：PASS")

        print("P0 交互回归：PASS")
        return 0
    finally:
        try:
            window._player.stop()
            app.processEvents()
            from PySide6.QtCore import QThreadPool  # noqa: PLC0415

            QThreadPool.globalInstance().waitForDone(5000)
            tm.shutdown()
        except Exception:  # noqa: BLE001
            pass
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
