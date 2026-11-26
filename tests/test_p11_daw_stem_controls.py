# -*- coding: utf-8 -*-
"""P11 DAW 风格 M / S 方钮、状态文案与列对齐回归。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p11_daw_stem_controls.py

锁定真机反馈的 3 项 UI 细化：

1. 音轨行的 M / S 是**固定尺寸可切换 QPushButton**（无勾选框 / 无 ✓），
   点亮前后尺寸零变化，音量滑块宽度完全不变（绝不挤压）。
2. 同一条音轨内 M / S 严格互斥；不同音轨之间允许多 M / 多 S。任何点击
   只原地更新状态并同步混音引擎信号，``_rebuild_stems`` 触发次数为 0。
3. 中间列显示转写状态（未转写 / N 音符 / 转写失败）而非浮点秒数，完整
   时长进 tooltip；「全选 / 取消全选」与标题栏等高且功能正常。
"""

from __future__ import annotations

import os
import pathlib
import re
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

from PySide6.QtWidgets import QPushButton  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import (  # noqa: E402
    SEP_FAILED,
    AppState,
    TranscriptionResult,
)

import _models_fixture  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"

RESULTS: list[tuple[str, bool, str]] = []
_DURATION_RE = re.compile(r"\d+(?:\.\d+)?\s*s")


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


def _result(source: str, notes: int, task_id: str) -> TranscriptionResult:
    project = MidiProject(tracks=[MidiTrack(name="Piano", notes=[
        MidiNote(start=0.0, end=0.5, pitch=60)])])
    return TranscriptionResult(
        task_id=task_id, engine="transkun", source=source, project=project,
        midi_path=pathlib.Path(f"/tmp/{task_id}.mid"),
        render_path=pathlib.Path(f"/tmp/{task_id}.wav"),
        variant="final", raw_note_count=notes, final_note_count=notes,
    )


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p11_models_"))
    settings_backup = _models_fixture.install(model_tmp)

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p11_stem_"))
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
        window.show()
        pump(app, 0.2)

        rows = panel._stem_rows
        check("T00 四条分离音轨行", len(rows) == 4, str(list(rows)))

        # --------------------- T01 M / S 固定尺寸可切换方钮 ---------------------
        for key, row in rows.items():
            mute, solo = row["mute"], row["solo"]
            check(f"T01a {key} M/S 为 QPushButton",
                  isinstance(mute, QPushButton) and isinstance(solo, QPushButton),
                  f"{type(mute).__name__}/{type(solo).__name__}")
            check(f"T01b {key} M/S 可切换且文字为单字母",
                  mute.isCheckable() and solo.isCheckable()
                  and mute.text() == "M" and solo.text() == "S",
                  f"{mute.text()}/{solo.text()}")
            check(f"T01c {key} M/S 固定 24×22",
                  mute.width() == 24 and mute.height() == 22
                  and solo.width() == 24 and solo.height() == 22,
                  f"M={mute.width()}×{mute.height()} "
                  f"S={solo.width()}×{solo.height()}")
            check(f"T01d {key} M/S 使用 DAW 专用样式名",
                  mute.objectName() == "stemMuteBtn"
                  and solo.objectName() == "stemSoloBtn",
                  f"{mute.objectName()}/{solo.objectName()}")
        vol_widths = {k: rows[k]["vol"].width() for k in rows}
        check("T01e 音量滑块统一固定 68px",
              all(w == 68 for w in vol_widths.values()), str(vol_widths))

        # --------------------- T02 同轨互斥 + 不重建 ---------------------
        rebuild_calls = [0]
        original_rebuild = panel._rebuild_stems

        def _counting_rebuild():
            rebuild_calls[0] += 1
            return original_rebuild()

        panel._rebuild_stems = _counting_rebuild

        mutes: list[tuple[str, bool]] = []
        solos: list[tuple[str, bool]] = []
        workspace.sourceMuteRequested.connect(
            lambda p, v: mutes.append((pathlib.Path(str(p)).name, bool(v))))
        workspace.sourceSoloRequested.connect(
            lambda p, v: solos.append((pathlib.Path(str(p)).name, bool(v))))

        m = rows["bass"]["mute"]
        s = rows["bass"]["solo"]
        m.click()
        pump(app, 0.15)
        check("T02a 点亮 M 后本轨 M=开 S=关",
              m.isChecked() and not s.isChecked(),
              f"M={m.isChecked()} S={s.isChecked()}")
        st = panel.stem_state("bass")
        check("T02b 面板状态与按钮一致（muted/solo）",
              st["muted"] is True and st["solo"] is False, str(st))
        check("T02c 点亮 M 不改变音量滑块宽度",
              rows["bass"]["vol"].width() == vol_widths["bass"],
              f"{rows['bass']['vol'].width()} vs {vol_widths['bass']}")

        s.click()
        pump(app, 0.15)
        check("T02d 点亮 S 自动取消本轨 M",
              s.isChecked() and not m.isChecked(),
              f"M={m.isChecked()} S={s.isChecked()}")
        st = panel.stem_state("bass")
        check("T02e 面板状态同步（solo=True/muted=False）",
              st["solo"] is True and st["muted"] is False, str(st))
        check("T02f 互斥切换后音量滑块宽度仍不变",
              rows["bass"]["vol"].width() == vol_widths["bass"],
              f"{rows['bass']['vol'].width()} vs {vol_widths['bass']}")

        # 引擎信号与按钮视觉一致：最后一次 M 关 + S 开
        last_mute = next((v for n, v in reversed(mutes) if n.endswith("bass.wav")), None)
        last_solo = next((v for n, v in reversed(solos) if n.endswith("bass.wav")), None)
        check("T02g 混音引擎收到 M/S 最终状态",
              last_mute is False and last_solo is True,
              f"mute={last_mute} solo={last_solo}")

        # 不同音轨之间允许同时多个 S
        rows["drums"]["solo"].click()
        rows["other"]["solo"].click()
        pump(app, 0.15)
        check("T02h 不同音轨可同时独奏",
              rows["drums"]["solo"].isChecked()
              and rows["other"]["solo"].isChecked()
              and rows["bass"]["solo"].isChecked(), "")
        # 复位，避免影响后续用例
        rows["drums"]["solo"].click()
        rows["other"]["solo"].click()
        rows["bass"]["solo"].click()
        pump(app, 0.15)

        check("T02i 全部 M/S 点击期间 _rebuild_stems 触发 0 次",
              rebuild_calls[0] == 0, f"calls={rebuild_calls[0]}")
        panel._rebuild_stems = original_rebuild

        # --------------------- T03 中间列为转写状态 ---------------------
        bad_duration = {
            k: rows[k]["info"].full_text() for k in rows
            if _DURATION_RE.search(rows[k]["info"].full_text())
        }
        check("T03a 初始中间列显示「未转写」而非浮点秒数",
              all(rows[k]["info"].full_text() == "未转写" for k in rows)
              and not bad_duration,
              str({k: rows[k]["info"].full_text() for k in rows}))
        check("T03b tooltip 含完整时长",
              all("20.00s" in rows[k]["holder"].toolTip() for k in rows),
              rows["bass"]["holder"].toolTip().replace("\n", " | "))

        item.results.append(_result("bass", 1790, "t0002"))
        workspace._update_stem_statuses(0)
        pump(app, 0.1)
        check("T03c 已转写音轨显示音符数",
              rows["bass"]["info"].full_text() == "1790 音符",
              rows["bass"]["info"].full_text())
        check("T03d 音符数 tooltip 保留完整时长",
              "1790 音符" in rows["bass"]["holder"].toolTip()
              and "20.00s" in rows["bass"]["holder"].toolTip(),
              rows["bass"]["holder"].toolTip().replace("\n", " | "))

        item.transcription_states["drums"] = SEP_FAILED
        workspace._update_stem_statuses(0)
        pump(app, 0.1)
        check("T03e 失败状态显示「转写失败」",
              rows["drums"]["info"].full_text() == "转写失败",
              rows["drums"]["info"].full_text())

        check("T03f 状态刷新不触发 _rebuild_stems",
              rebuild_calls[0] == 0, f"calls={rebuild_calls[0]}")

        # --------------------- T04 全选 / 取消全选 ---------------------
        before = rebuild_calls[0]
        btn = panel._btn_select_all
        keys = sorted(rows)
        check("T04a 标题栏与全选按钮近似等高",
              abs(btn.height() - panel._btn_stems.height()) <= 1,
              f"select={btn.height()} header={panel._btn_stems.height()}")
        btn.click()
        pump(app, 0.15)
        check("T04b 全选勾满所有音轨",
              all(rows[k]["check"].isChecked() for k in rows),
              str({k: rows[k]["check"].isChecked() for k in rows}))
        check("T04c 模型选中集合与按钮一致",
              sorted(item.selected_stems) == keys, str(item.selected_stems))
        check("T04d 按钮文案切为「取消全选」",
              btn.text() == "取消全选", btn.text())
        btn.click()
        pump(app, 0.15)
        check("T04e 再点清空全部分离音轨",
              all(not rows[k]["check"].isChecked() for k in rows), "")
        check("T04f 按钮文案切回「全选」",
              btn.text() == "全选", btn.text())
        check("T04g 全选操作不触发 _rebuild_stems",
              rebuild_calls[0] == before, f"delta={rebuild_calls[0] - before}")

        window.close()
    finally:
        if window is not None:
            window._player.stop()
        tm.shutdown()
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\nP11 DAW 风格 M/S 与状态列：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    if failed:
        print("失败项：" + "；".join(failed))
        return 1
    print("P11 DAW 风格 M/S 与状态列回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
