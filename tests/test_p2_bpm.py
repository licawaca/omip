"""P2 BPM 回归：自动估算（D01）、手动编辑（D02）、范围校验（D03）、点击行为（D04）。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p2_bpm.py

覆盖点：
- ``detect_bpm`` 对真实音频给出估算值与候选拍号，且置信度/提示不伪造精度。
- 导入后自动触发检测，结果写到 ``bpm_detected`` 并标记为估算。
- 界面只保留一个 BPM 控件（``_bpm``）：显示当前 MIDI 工程速度，手动修改写入
  ``tempo_override``，影响节拍网格与导出 tick 换算。
- 改 BPM 不移动已有音符。
- BpmBox 点击数字进入编辑而不是全选整个控件。
"""

from __future__ import annotations

import os
import shutil
import sys
import pathlib
import tempfile

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.bpm import BpmEstimate, bpm_candidates, detect_bpm  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState, TranscriptionResult  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"


def main() -> int:
    ensure_dirs()
    patch_runtime_env()

    # ---------------------------------------------------------- D01 检测本身
    est = detect_bpm(SAMPLE)
    assert isinstance(est, BpmEstimate)
    assert 20.0 <= est.bpm <= 400.0, est.bpm
    assert 0.0 <= est.confidence <= 1.0, est.confidence
    assert est.method == "librosa.beat", est.method
    assert "估算" in est.describe(), est.describe()
    for alt in est.alternatives:
        assert 30.0 <= alt <= 300.0, alt
        assert abs(alt - est.bpm) > 0.6, (alt, est.bpm)
    cands = bpm_candidates(est.bpm)
    assert cands and cands[0] == est.bpm, cands
    print(f"  D01 估算 = {est.bpm} BPM（可信度 {est.confidence:.2f}）：PASS")

    # 静音必须报错而不是伪造数值
    silent = pathlib.Path(tempfile.mkdtemp(prefix="midi_bpm_")) / "silent.wav"
    import numpy as np
    import soundfile as sf
    sf.write(silent, np.zeros(22050 * 2, dtype=np.float32), 22050)
    try:
        detect_bpm(silent)
    except ValueError:
        print("  D01 静音音频不返回伪值：PASS")
    else:
        raise AssertionError("静音音频应抛 ValueError")

    app = build_application([sys.argv[0]])
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace

    # 初始未加载音频：BPM 控件禁用并显示「—」，而不是默认可点的 120
    assert not workspace._bpm.spin_box().isEnabled(), "初始空状态 BPM 应禁用"
    assert workspace._bpm.spin_box().specialValueText() == "—"
    print("  D00 初始空状态 BPM 禁用并显示「—」：PASS")

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_bpm_"))
    song = tmp / "song.wav"
    shutil.copy(SAMPLE, song)
    try:
        item = state.add_file(AudioInfo(path=str(song), duration=20.0,
                                        sample_rate=44100, channels=2))
        state.file_changed.emit(0)
        workspace._set_active(0, force=True)

        # 自动检测：走真实的后台任务路径
        assert item.bpm_detected is None
        workspace._request_bpm_estimate(item)
        deadline = __import__("time").monotonic() + 60.0
        while item.bpm_detected is None and __import__("time").monotonic() < deadline:
            app.processEvents()
            __import__("time").sleep(0.02)
        assert item.bpm_detected is not None, "自动检测未写回 bpm_detected"
        assert item.bpm_user is None, "自动检测不得写用户值"
        assert item.bpm_is_estimate, "自动检测结果必须标记为估算"
        print(f"  D01 导入后自动检测并标记估算（{item.bpm_detected}）：PASS")

        # 没有 MIDI 结果时，唯一的 BPM 控件显示「—」且禁用
        assert not workspace._bpm.spin_box().isEnabled(), "无结果时 BPM 应禁用"
        assert workspace._bpm.spin_box().specialValueText() == "—"
        print("  D01 无结果时 BPM 禁用：PASS")

        # ---------------------------------------------------------- 工程 BPM
        project = MidiProject(tracks=[MidiTrack(name="Piano", notes=[
            MidiNote(start=1.0, end=1.5, pitch=60),
            MidiNote(start=2.0, end=2.5, pitch=62),
        ])])
        render = tmp / "render.wav"
        shutil.copy(SAMPLE, render)
        item.results = [TranscriptionResult(
            task_id="t9001", engine="transkun", source="original", project=project,
            midi_path=tmp / "a.mid", render_path=render,
            variant="final", raw_note_count=2, final_note_count=2,
        )]
        item.selected_result_id = item.results[0].result_id
        workspace._set_active(0, force=True)
        workspace._apply_result(item, item.results[0])
        notes_before = [(n.start, n.end) for n in project.tracks[0].notes]
        project_tempo_before = project.tempo
        assert workspace._bpm.value() == float(project.tempo)
        print("  D02 有结果时 BPM 显示工程速度：PASS")

        # ---------------------------------------------------------- D02 手动编辑
        workspace._bpm.spin_box().setValue(88)
        assert item.tempo_override == 88.0, item.tempo_override
        assert project.tempo == project_tempo_before, "改 BPM 不得就地改 project.tempo"
        notes_after = [(n.start, n.end) for n in project.tracks[0].notes]
        assert notes_before == notes_after, "改 BPM 不得移动音符绝对时间"
        assert workspace._roll._canvas.bpm() == 88.0, workspace._roll._canvas.bpm()
        print("  D02 手动改 BPM 写入 tempo_override 且不移动音符：PASS")

        # 范围校验
        workspace._bpm.spin_box().setValue(9999)
        assert workspace._bpm.value() <= 400.0, workspace._bpm.value()
        workspace._bpm.spin_box().setValue(88)
        print("  D03 BPM 输入范围校验：PASS")

        # 导出时使用 BPM
        out = tmp / "export.mid"
        import mido
        from midi_ai.core.midi_project import export_midi
        import dataclasses
        export_midi(dataclasses.replace(project, tempo=item.tempo_override), out)
        tempo_us = [m.tempo for m in mido.MidiFile(str(out)).tracks[0]
                    if m.type == "set_tempo"]
        assert tempo_us, "导出文件缺少 tempo 事件"
        assert abs(tempo_us[0] - int(round(60000000 / 88))) < 500, tempo_us[0]
        print("  D02 导出使用 BPM：PASS")

        # ---------------------------------------------------------- 点击行为
        spin = workspace._bpm.spin_box()
        spin.lineEdit().selectAll()
        box = workspace._bpm
        pos = QPointF(box._caption.rect().center())
        event = QMouseEvent(QEvent.Type.MouseButtonPress, pos, pos,
                            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                            Qt.KeyboardModifier.NoModifier)
        box.mousePressEvent(event)
        selected = spin.lineEdit().selectedText()
        assert not selected, f"点击后不应全选数字：{selected!r}"
        print("  D04 点击 BPM 只定位不整段选中：PASS")
    finally:
        QThreadPool.globalInstance().waitForDone(5000)
        tm.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)

    print("P2 BPM 回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
