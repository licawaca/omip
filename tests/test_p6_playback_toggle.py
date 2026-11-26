# -*- coding: utf-8 -*-
"""P6 播放按钮回归：顶部键只控制混合；原曲 / 分轨行 ▶ ↔ ⏸ 原地切换。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p6_playback_toggle.py

覆盖点（真机反馈的第 2、3 项）：
- 顶部 ▷播放/⏸暂停 仅专属控制「原曲 + MIDI」混合；
  点原曲行 / 分轨行时顶部必须保持未激活的 ▷ 播放。
- 文件行 / 分轨行播放键统一为矢量 ▶ / ⏸ 图标（无 Emoji），
  用 isChecked() 表示暂停态；再次点击原地暂停 / 继续。
- 单轨独播不自动勾选复选框。
- 播放被其它模式打断或自然结束时按钮自动复位。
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

# Windows 控制台默认 GBK，按钮文案含 ▶ / ⏸ 需要 UTF-8 输出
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


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p6_toggle_models_"))
    settings_backup = _models_fixture.install(model_tmp)

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p6_toggle_"))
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

        file_btn = panel._file_play_btns[0]
        stem_btn = panel._stem_rows["drums"]["play"]

        # ------------------------------------------- T01 原曲行 ▶ ↔ ⏸
        check("T01a 初始为未选中（▶ 播放态）", not file_btn.isChecked(),
              f"checked={file_btn.isChecked()}")
        file_btn.click()
        pump(app, 0.2)
        check("T01b 点击后进入原曲模式", workspace._play_mode == "original",
              workspace._play_mode)
        check("T01c 原曲按钮进入 ⏸ 暂停态", file_btn.isChecked(),
              f"checked={file_btn.isChecked()}")
        check("T01d 原曲播放时顶部保持 ▷ 播放",
              transport._btn_play.text() == "播放", transport._btn_play.text())
        check("T01e 原曲播放时顶部为预览模式", transport._preview_mode is True)
        check("T01f 原曲播放时顶部不接管", workspace._transport_owns is False)
        file_btn.click()
        pump(app, 0.2)
        check("T01g 再点原曲原地暂停", not player.play_intent,
              f"play_intent={player.play_intent}")
        check("T01h 暂停后按钮回到 ▶ 播放态", not file_btn.isChecked(),
              f"checked={file_btn.isChecked()}")
        file_btn.click()
        pump(app, 0.2)
        check("T01i 再点继续播放", player.play_intent)
        check("T01j 继续后按钮为 ⏸ 暂停态", file_btn.isChecked(),
              f"checked={file_btn.isChecked()}")

        # ------------------------------------------- T02 分轨行 ▶ ↔ ⏸
        stem_btn.click()
        pump(app, 0.2)
        # 单轨独播不再自动勾选，行控件不会被重建；仍重新取一次以防万一
        stem_btn = panel._stem_rows["drums"]["play"]
        check("T02a 点击后进入分轨模式", workspace._play_mode == "stem",
              workspace._play_mode)
        check("T02a2 单轨独播不自动勾选 drums",
              "drums" not in state.files[0].selected_stems,
              f"selected={state.files[0].selected_stems}")
        check("T02b 分轨按钮进入 ⏸ 暂停态", stem_btn.isChecked(),
              f"checked={stem_btn.isChecked()}")
        check("T02c 分轨播放时顶部保持 ▷ 播放",
              transport._btn_play.text() == "播放", transport._btn_play.text())
        check("T02d 分轨播放时原曲按钮复位", not file_btn.isChecked(),
              f"checked={file_btn.isChecked()}")
        stem_btn.click()
        pump(app, 0.2)
        stem_btn = panel._stem_rows["drums"]["play"]
        check("T02e 再点分轨原地暂停", not player.play_intent)
        check("T02f 暂停后分轨按钮回到 ▶ 播放态", not stem_btn.isChecked(),
              f"checked={stem_btn.isChecked()}")
        stem_btn.click()
        pump(app, 0.2)
        stem_btn = panel._stem_rows["drums"]["play"]
        check("T02g 再点分轨继续", player.play_intent)
        check("T02h 继续后分轨按钮为 ⏸ 暂停态", stem_btn.isChecked(),
              f"checked={stem_btn.isChecked()}")

        # ------------------------------------------- T03 自然结束自动复位
        player.stop()
        pump(app, 0.2)
        check("T03a 自然结束原曲按钮复位", not file_btn.isChecked(),
              f"checked={file_btn.isChecked()}")
        check("T03b 自然结束分轨按钮复位", not stem_btn.isChecked(),
              f"checked={stem_btn.isChecked()}")
        check("T03c 自然结束顶部保持 ▷ 播放",
              transport._btn_play.text() == "播放", transport._btn_play.text())
        check("T03d 自然结束模式复位", workspace._play_mode == "none",
              workspace._play_mode)

        # ------------------------------------------- T04 顶部键只控制混合
        transport._btn_play.click()
        pump(app, 0.2)
        check("T04a 点顶部进入混合模式", workspace._play_mode == "mix",
              workspace._play_mode)
        check("T04b 混合时顶部变 ⏸ 暂停",
              transport._btn_play.text() == "暂停", transport._btn_play.text())
        check("T04c 混合时顶部接管", workspace._transport_owns is True)
        check("T04d 混合时原曲按钮复位", not file_btn.isChecked(),
              f"checked={file_btn.isChecked()}")
        transport._btn_play.click()
        pump(app, 0.2)
        check("T04e 再点顶部原地暂停", not player.play_intent)
        check("T04f 暂停后顶部回到 ▷ 播放",
              transport._btn_play.text() == "播放", transport._btn_play.text())

        window.close()
    finally:
        window._player.stop()
        tm.shutdown()
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\nP6 播放按钮：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    if failed:
        print("失败项：" + "；".join(failed))
        return 1
    print("P6 播放按钮回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
