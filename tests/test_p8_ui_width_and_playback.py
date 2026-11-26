# -*- coding: utf-8 -*-
"""P8 超长报错不撑宽窗口 + 音轨单播 / 多轨同播 + 顶部键切回原曲+MIDI。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p8_ui_width_and_playback.py

真机反馈的第 1、2、3 项合并回归：

1. 模型页卡片 / 主窗口状态栏 / 工作台状态标签注入 300 字符无空格 URL 报错后，
   窗口最小宽度不膨胀、窗口宽度不被拉长；完整报错进 tooltip。
2. 音轨 ▶ 三条规则：
   - 未勾选 → 只独播该轨，不自动勾选；
   - 独播中勾选复选框 → 不中途切轨，仍只播原轨，直到重新点 ▶；
   - 已勾选 → 全部已勾选轨同步混音，各轨按钮同步进入暂停态。
3. 「勾选音轨播放 → 顶部暂停 → 顶部播放」后播放源严格切回「原曲 + MIDI」，
   音轨按钮与音轨波形进度线全部复位，且原曲 / MIDI 音量按比例真实生效。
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
TARGET_W = 1024

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def pump(app, seconds: float = 0.05) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _long_url() -> str:
    """300+ 字符、无空格的报错 URL（真实故障里最长的那种）。"""
    return ("https://hf-mirror.com/gudgud1014/MR-MT3/resolve/main/mt3.pth"
            "?download=true&token=" + "a" * 300)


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
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p8_models_"))
    settings_backup = _models_fixture.install(model_tmp)

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p8_ui_"))
    window = None
    try:
        state = AppState()
        tm = TaskManager(model_manager=default_model_manager())
        window = MainWindow(state, tm, default_model_manager())
        workspace = window._workspace
        panel = workspace._panel
        player = window._player
        transport = workspace._transport
        window.show()
        pump(app)

        # ==================================================================
        # A. 超长无空格 URL 报错：不撑宽窗口、不挤压左列
        # ==================================================================
        long_text = "下载失败：" + _long_url()
        window._switch(2)          # 模型页
        pump(app, 0.2)
        page = window._models_page
        # 模型页有 1s 轮询（_tick）与 showEvent 会无条件 refresh()，把卡片状态
        # 覆盖回「未下载」等短文案。测试期间停掉轮询，保证注入的报错一直在。
        page._timer.stop()
        row = page._rows["aria_amt"]
        window.resize(TARGET_W, 768)
        pump(app, 0.3)
        base_w = window.size().width()
        base_min = window.minimumSizeHint().width()
        check(f"A0 基线窗口宽 {base_w} / 最小宽 {base_min} <= {TARGET_W}",
              base_w <= TARGET_W + 1 and base_min <= TARGET_W,
              f"size={base_w} min={base_min}")

        row.set_message(long_text)
        page._hint.set_full_text(long_text)
        window._set_status(long_text)
        panel.set_status(long_text)
        pump(app, 0.4)
        after_w = window.size().width()
        after_min = window.minimumSizeHint().width()
        check("A1 注入 300+ 字符无空格 URL 后窗口宽不被拉长",
              after_w <= base_w + 1, f"{base_w} -> {after_w}")
        check("A2 注入后主窗口最小宽度不膨胀",
              after_min <= TARGET_W, f"min {base_min} -> {after_min}")
        check("A3 模型卡片状态标签完整文本进 tooltip",
              row._status.toolTip() == long_text
              and row._status.full_text() == long_text,
              f"tooltip_len={len(row._status.toolTip())}")
        check("A4 状态栏完整文本进 tooltip",
              window._status_label.toolTip() == long_text
              and window._status_label.full_text() == long_text,
              f"tooltip_len={len(window._status_label.toolTip())}")
        check("A5 模型介绍左列未被挤成窄竖条",
              row._name.width() > 200 and row._desc.width() > 200,
              f"name={row._name.width()} desc={row._desc.width()}")
        check("A6 工作台状态标签完整文本进 tooltip",
              panel._status.toolTip() == long_text
              and panel._status.full_text() == long_text,
              f"tooltip_len={len(panel._status.toolTip())}")

        # ==================================================================
        # B. 音轨三规则 + C. 顶部键切回原曲+MIDI
        # ==================================================================
        item = state.add_file(AudioInfo(path=str(tmp / "song.wav"), duration=20.0,
                                        sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "song.wav")
        item.stems = _stems(tmp)
        render = tmp / "render.wav"
        shutil.copy(SAMPLE, render)
        project = MidiProject(tracks=[MidiTrack(name="Piano", notes=[
            MidiNote(start=0.0, end=0.5, pitch=60)])])
        item.results = [TranscriptionResult(
            task_id="t0801", engine="transkun", source="original",
            project=project, midi_path=tmp / "song.mid", render_path=render,
            variant="final", raw_note_count=1, final_note_count=1)]
        item.selected_result_id = item.results[0].result_id
        state.file_changed.emit(0)
        window._switch(0)
        workspace._set_active(0, force=True)
        pump(app, 0.2)

        # --- 规则 1：未勾选 drums ▶ → 只独播，不自动勾选 -------------------
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        plays["drums"].click()
        pump(app, 0.2)
        check("B1a 未勾选 drums 独播", _stem_keys(player) == ["drums"],
              str(_stem_keys(player)))
        check("B1b 独播不自动勾选",
              state.files[0].selected_stems == [],
              f"selected={state.files[0].selected_stems}")
        check("B1c drums 按钮进入暂停态",
              panel._stem_rows["drums"]["play"].isChecked())

        # --- 规则 3：独播中勾选 bass → 不中途切轨 ---------------------------
        panel._stem_rows["bass"]["check"].setChecked(True)
        pump(app, 0.2)
        check("B2a 独播中勾选 bass 仍只播 drums",
              _stem_keys(player) == ["drums"], str(_stem_keys(player)))
        check("B2b 独播中勾选后 drums 按钮仍保持暂停态",
              panel._stem_rows["drums"]["play"].isChecked(),
              f"checked={panel._stem_rows['drums']['play'].isChecked()}")
        check("B2c 独播中勾选不混入 bass 声部",
              [s.key for s in player.sources if s.role == "stem"] == ["drums"])

        # --- 规则 2：点已勾选 drums ▶ → 全部已勾选轨同步混音 ---------------
        # 此时 drums 未勾选、bass 已勾选；先勾上 drums 再点它的 ▶。
        panel._stem_rows["drums"]["check"].setChecked(True)
        pump(app, 0.2)
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        plays["drums"].click()
        pump(app, 0.2)
        check("B3a 点已勾选 drums ▶ 进入多轨混音",
              workspace._play_mode == "stem", workspace._play_mode)
        check("B3b 两条已勾选轨同时播放",
              _stem_keys(player) == ["drums", "bass"], str(_stem_keys(player)))
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("B3c 两个勾选轨按钮同步进入暂停态",
              plays["drums"].isChecked() and plays["bass"].isChecked(),
              f"drums={plays['drums'].isChecked()} bass={plays['bass'].isChecked()}")
        check("B3d 顶部键显示暂停（可整体暂停）",
              transport._btn_play.text() == "暂停", transport._btn_play.text())

        # --- 规则 3 续：混音中点任意一条暂停键 → 一起暂停 ------------------
        plays["bass"].click()
        pump(app, 0.2)
        check("B4a 点已勾选 bass 暂停键一起暂停",
              not player.play_intent, f"play_intent={player.play_intent}")
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("B4b 暂停后两个音轨按钮都回到 ▶",
              not plays["drums"].isChecked() and not plays["bass"].isChecked(),
              f"drums={plays['drums'].isChecked()} bass={plays['bass'].isChecked()}")

        # --- 规则 2 续：重新点已勾选 drums ▶ 恢复混音，再走顶部键 ----------
        plays["drums"].click()
        pump(app, 0.2)
        check("B5a 重按已勾选 drums ▶ 恢复多轨混音",
              _stem_keys(player) == ["drums", "bass"], str(_stem_keys(player)))

        # --- 顶部键：播放中点 ⏸ 先正常暂停 ---------------------------------
        stem_waves = {k: panel._stem_rows[k]["wave"] for k in panel._stem_rows}
        transport._btn_play.click()
        pump(app, 0.2)
        check("C1 播放中点顶部 ⏸ 正常暂停音轨混音",
              workspace._play_mode == "stem" and not player.play_intent,
              f"mode={workspace._play_mode} play_intent={player.play_intent}")

        # --- 顶部键：暂停后点 ▶ 严格切回原曲 + MIDI ------------------------
        transport._btn_play.click()
        pump(app, 0.2)
        roles = sorted({s.role for s in player.sources})
        check("C2 顶部键切回原曲+MIDI 混音",
              workspace._play_mode == "mix" and roles == ["midi", "original"],
              f"mode={workspace._play_mode} roles={roles}")
        plays = {k: panel._stem_rows[k]["play"] for k in panel._stem_rows}
        check("C3 音轨按钮全部恢复 ▶（不再推进）",
              not any(plays[k].isChecked() for k in plays),
              str({k: plays[k].isChecked() for k in plays}))
        check("C4 音轨波形进度线停止推进",
              all(getattr(stem_waves[k], "_playhead", -1.0) < 0.0
                  for k in stem_waves),
              str({k: getattr(stem_waves[k], "_playhead", -1.0)
                   for k in stem_waves}))
        check("C5 顶部键接管原曲+MIDI",
              workspace._transport_owns is True
              and transport._btn_play.text() == "暂停",
              transport._btn_play.text())

        # --- 原曲 / MIDI 音量与总音量真实生效 ------------------------------
        transport._mix_slider.setValue(0)
        pump(app, 0.1)
        check("C6 ORIG↔MIDI 拉到最左 = 只有原曲",
              abs(player.mix() - 0.0) < 1e-6, f"mix={player.mix()}")
        transport._mix_slider.setValue(1000)
        pump(app, 0.1)
        check("C7 ORIG↔MIDI 拉到最右 = 只有 MIDI",
              abs(player.mix() - 1.0) < 1e-6, f"mix={player.mix()}")
        transport._mix_slider.setValue(500)
        pump(app, 0.1)
        check("C8 ORIG↔MIDI 中间 = 等功率混合",
              abs(player.mix() - 0.5) < 1e-6, f"mix={player.mix()}")
        transport._master_vol.setValue(40)
        pump(app, 0.1)
        check("C9 总音量滑块实时生效",
              abs(player.master_volume() - 0.4) < 1e-6,
              f"master={player.master_volume()}")
        orig = [s for s in player.sources if s.role == "original"]
        midi = [s for s in player.sources if s.role == "midi"]
        check("C10 原曲与 MIDI 源都在且音量为正",
              bool(orig) and bool(midi)
              and all(s.volume > 0 for s in orig + midi),
              f"orig={len(orig)} midi={len(midi)} "
              f"vols={[round(s.volume, 3) for s in orig + midi]}")

        window.close()
    finally:
        if window is not None:
            window._player.stop()
        tm.shutdown()
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\nP8 UI 宽度 / 音轨规则 / 顶部键：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    if failed:
        print("失败项：" + "；".join(failed))
        return 1
    print("P8 UI 宽度 / 音轨规则 / 顶部键回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
