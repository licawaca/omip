# -*- coding: utf-8 -*-
"""P7 单轨 / 多轨播放交互 + 顶部主播放键回归。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p7_stem_selection.py

真机反馈的第 2、3 项：音轨 ▶ 的播放规则与顶部主播放键的职责。
本文件锁定以下规则：

1. 点击**未勾选**音轨的 ▶：只独播该轨，**不改动任何复选框**；在不同音轨
   按钮间来回切换时干净切换为当前点击轨的独播。
2. 点击**已勾选**音轨的 ▶：把所有已勾选音轨一起同步混音播放（各轨按钮同步
   进入暂停态，点任意一条的暂停键一起暂停）。
3. 独播过程中勾选复选框**不中途切轨**：继续保持当前单音轨播放，直到重新
   点击 ▶ 才按新的勾选状态生效。
4. 顶部主播放键**只负责「原曲 + MIDI」**：点击即切回原曲 + MIDI 混音，并
   清除所有音轨卡片的播放态与波形推进，绝不把音轨播放劫持成自己的目标。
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

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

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


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p7_models_"))
    settings_backup = _models_fixture.install(model_tmp)

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p7_stem_"))
    window = None
    try:
        state = AppState()
        tm = TaskManager(model_manager=default_model_manager())
        window = MainWindow(state, tm, default_model_manager())
        workspace = window._workspace
        panel = workspace._panel
        player = window._player
        transport = workspace._transport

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

        rows = panel._stem_rows
        checks = {k: rows[k]["check"] for k in rows}
        plays = {k: rows[k]["play"] for k in rows}

        # --------------------- T01 单轨独播不碰复选框 ---------------------
        plays["drums"].click()
        pump(app, 0.2)
        check("T01a 点 drums 进入分轨模式", workspace._play_mode == "stem",
              workspace._play_mode)
        check("T01b drums 独播不自动勾选",
              "drums" not in state.files[0].selected_stems,
              f"selected={state.files[0].selected_stems}")
        check("T01c 只有 drums 一路在播", _stem_keys(player) == ["drums"],
              str(_stem_keys(player)))
        check("T01d drums 按钮进入暂停态", plays["drums"].isChecked(),
              f"checked={plays['drums'].isChecked()}")
        check("T01e 顶部键保持 ▶ 播放（不接管）",
              transport._btn_play.text() == "播放", transport._btn_play.text())
        check("T01f 顶部不接管单轨独播", workspace._transport_owns is False)

        # 来回切换：bass → drums → bass，勾选始终为空
        plays["bass"].click()
        pump(app, 0.2)
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("T01g 切到 bass 独播", _stem_keys(player) == ["bass"],
              str(_stem_keys(player)))
        check("T01h 切换后仍未勾选任何音轨",
              state.files[0].selected_stems == [],
              f"selected={state.files[0].selected_stems}")
        plays["drums"].click()
        pump(app, 0.2)
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("T01i 再切回 drums 独播", _stem_keys(player) == ["drums"],
              str(_stem_keys(player)))
        check("T01j 来回切换后勾选仍为空",
              state.files[0].selected_stems == [],
              f"selected={state.files[0].selected_stems}")
        check("T01k 只有 drums 按钮亮起",
              plays["drums"].isChecked() and not plays["bass"].isChecked())

        # 独播中再点同一轨 = 原地暂停，勾选不变
        plays["drums"].click()
        pump(app, 0.2)
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("T01l 再点 drums 原地暂停", not player.play_intent,
              f"play_intent={player.play_intent}")
        check("T01m 暂停不改勾选", state.files[0].selected_stems == [],
              f"selected={state.files[0].selected_stems}")

        # --------------- T02 手动勾选多轨 → 点已勾选轨 ▶ 混音 ---------------
        # 先停掉上一段的独播，回到干净停止态
        workspace._stop_playback()
        pump(app, 0.2)
        checks["drums"].setChecked(True)
        checks["bass"].setChecked(True)
        pump(app, 0.2)
        check("T02a 手动勾选两条音轨",
              state.files[0].selected_stems == ["bass", "drums"],
              f"selected={state.files[0].selected_stems}")
        check("T02b 勾选不自动开始播放",
              workspace._play_mode == "none" and not player.play_intent,
              f"mode={workspace._play_mode} play_intent={player.play_intent}")

        # 规则 2：点击「已勾选」音轨的 ▶ → 全部已勾选轨同步混音。
        plays["drums"].click()
        pump(app, 0.2)
        check("T02c 点已勾选 drums 的 ▶ 启动多轨混音",
              workspace._play_mode == "stem", workspace._play_mode)
        # 源顺序跟随 item.stems（drums, bass, other, vocals）
        check("T02d 两轨同时播放", _stem_keys(player) == ["drums", "bass"],
              str(_stem_keys(player)))
        check("T02e 多轨混音由顶部状态栏显示 ⏸",
              transport._btn_play.text() == "暂停", transport._btn_play.text())
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("T02f 两个勾选轨按钮都亮起",
              plays["drums"].isChecked() and plays["bass"].isChecked(),
              f"drums={plays['drums'].isChecked()} bass={plays['bass'].isChecked()}")

        # 播放中增删勾选 → 平滑更新混音
        checks = {k: panel._stem_rows[k]["check"] for k in panel._stem_rows}
        checks["other"].setChecked(True)
        pump(app, 0.2)
        check("T02h 播放中勾选 other 加入混音",
              _stem_keys(player) == ["drums", "bass", "other"],
              str(_stem_keys(player)))
        checks = {k: panel._stem_rows[k]["check"] for k in panel._stem_rows}
        checks["drums"].setChecked(False)
        pump(app, 0.2)
        check("T02i 播放中取消 drums 移出混音",
              _stem_keys(player) == ["bass", "other"],
              str(_stem_keys(player)))
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("T02j 混音按钮状态与勾选一致",
              plays["bass"].isChecked() and plays["other"].isChecked()
              and not plays["drums"].isChecked())

        # 音量 / 静音 / 独奏实时生效
        rows = {k: panel._stem_rows[k] for k in panel._stem_rows}
        rows["bass"]["vol"].setValue(50)
        pump(app, 0.2)
        src = {s.key: s for s in player.sources if s.role == "stem"}
        check("T02k 音量滑块实时生效", abs(src["bass"].volume - 0.5) < 1e-6,
              f"volume={src['bass'].volume}")
        rows["other"]["mute"].setChecked(True)
        pump(app, 0.2)
        src = {s.key: s for s in player.sources if s.role == "stem"}
        check("T02l 静音实时生效", src["other"].muted is True,
              f"muted={src['other'].muted}")
        rows["bass"]["solo"].setChecked(True)
        pump(app, 0.2)
        src = {s.key: s for s in player.sources if s.role == "stem"}
        check("T02m 独奏实时生效", src["bass"].solo is True,
              f"solo={src['bass'].solo}")

        # 全部取消勾选 → 停止
        rows = {k: panel._stem_rows[k] for k in panel._stem_rows}
        for key in ("bass", "other"):
            rows[key]["check"].setChecked(False)
        pump(app, 0.2)
        check("T02n 全部取消勾选后停止",
              workspace._play_mode == "none", workspace._play_mode)

        # --------------- T03 单播中勾选不切轨 + 顶部键让位原曲+MIDI ---------------
        rows = {k: panel._stem_rows[k] for k in panel._stem_rows}
        for key in ("drums", "bass", "other"):
            rows[key]["check"].setChecked(False)
        pump(app, 0.2)
        workspace._stop_playback()
        pump(app, 0.2)

        # 规则 1：未勾选 bass → 独播，不勾选
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        plays["bass"].click()
        pump(app, 0.2)
        check("T03a 未勾选 bass 独播", _stem_keys(player) == ["bass"],
              str(_stem_keys(player)))
        check("T03b 独播不自动勾选",
              state.files[0].selected_stems == [],
              f"selected={state.files[0].selected_stems}")
        check("T03c 独播时顶部键不接管", workspace._transport_owns is False)

        # 规则 3：独播中勾选 drums，不得中途切轨 / 混入其他音轨
        rows = {k: panel._stem_rows[k] for k in panel._stem_rows}
        rows["drums"]["check"].setChecked(True)
        pump(app, 0.2)
        check("T03d 独播中勾选 drums 仍只播 bass",
              _stem_keys(player) == ["bass"], str(_stem_keys(player)))
        check("T03e 独播中勾选不改变 transport_owns",
              workspace._transport_owns is False)

        # 再点 bass 的 ▶ = 原地暂停（bass 仍未勾选）
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        plays["bass"].click()
        pump(app, 0.2)
        check("T03f 再点 bass 原地暂停", not player.play_intent,
              f"play_intent={player.play_intent}")

        # 点已勾选 drums 的 ▶ → 全部已勾选轨（此时仅 drums）混音
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        plays["drums"].click()
        pump(app, 0.2)
        check("T03g 点已勾选 drums 的 ▶ 进入勾选轨混音",
              _stem_keys(player) == ["drums"], str(_stem_keys(player)))

        # 规则 4：音轨混音播放中点顶部「暂停」= 正常暂停；暂停后再点顶部「播放」
        #        才切回「原曲 + MIDI」，并清零音轨播放态与波形推进。
        stem_waves = {k: panel._stem_rows[k]["wave"] for k in panel._stem_rows}
        transport._btn_play.click()
        pump(app, 0.2)
        check("T03h 播放中点顶部暂停键正常暂停音轨",
              workspace._play_mode == "stem" and not player.play_intent,
              f"mode={workspace._play_mode} play_intent={player.play_intent}")
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("T03i 暂停后音轨按钮恢复 ▶",
              not any(plays[k].isChecked() for k in plays),
              str({k: plays[k].isChecked() for k in plays}))
        # 再点顶部「播放」→ 严格切回原曲 + MIDI
        transport._btn_play.click()
        pump(app, 0.2)
        roles = sorted({s.role for s in player.sources})
        check("T03j 再点顶部键切回原曲+MIDI 混音",
              workspace._play_mode == "mix" and roles == ["midi", "original"],
              f"mode={workspace._play_mode} roles={roles}")
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("T03k 音轨按钮全部恢复 ▶",
              not any(plays[k].isChecked() for k in plays),
              str({k: plays[k].isChecked() for k in plays}))
        check("T03l 音轨波形进度线停止推进",
              all(getattr(stem_waves[k], "_playhead", -1.0) < 0.0
                  for k in stem_waves),
              str({k: getattr(stem_waves[k], "_playhead", -1.0)
                   for k in stem_waves}))
        check("T03m 顶部键接管原曲+MIDI",
              workspace._transport_owns is True
              and transport._btn_play.text() == "暂停",
              transport._btn_play.text())
        # 暂停后再点顶部键 → 继续原曲 + MIDI
        transport._btn_play.click()
        pump(app, 0.2)
        check("T03n 顶部键可暂停原曲+MIDI",
              workspace._play_mode == "mix" and not player.play_intent,
              f"mode={workspace._play_mode} play_intent={player.play_intent}")
        transport._btn_play.click()
        pump(app, 0.2)
        check("T03o 再点顶部键继续原曲+MIDI",
              workspace._play_mode == "mix" and player.play_intent,
              f"mode={workspace._play_mode} play_intent={player.play_intent}")

        window.close()
    finally:
        if window is not None:
            window._player.stop()
        tm.shutdown()
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\nP7 单轨 / 多轨勾选解耦：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    if failed:
        print("失败项：" + "；".join(failed))
        return 1
    print("P7 单轨 / 多轨勾选解耦回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
