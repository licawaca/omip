"""P7 真机体验修复回归：单实例提示、模型文案、结果下拉框、每次必弹确认。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p7_ui_fixes.py
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile
import time
import uuid

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.pages.workspace import (  # noqa: E402
    OPERATION_CONFIRM_TEXT,
    OPERATION_CONFIRM_TITLE,
)
from midi_ai.gui.state import AppState, SEP_DONE, TranscriptionResult  # noqa: E402
from midi_ai.single_instance import (  # noqa: E402
    ALREADY_RUNNING_TEXT,
    ALREADY_RUNNING_TITLE,
    SingleInstanceGuard,
    notify_already_running,
    set_already_running_factory,
)

import _models_fixture  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"


def settle(app, seconds: float = 0.3) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def _make_result(task_id: str, tmp: pathlib.Path, variant: str, notes: int) -> TranscriptionResult:
    project = MidiProject(
        tracks=[
            MidiTrack(
                name="Piano",
                notes=[MidiNote(start=float(i % 8), end=float(i % 8) + 0.4, pitch=60 + (i % 24)) for i in range(notes)],
            )
        ]
    )
    render = tmp / f"{task_id}_{variant}_render.wav"
    shutil.copy(SAMPLE, render)
    return TranscriptionResult(
        task_id=task_id,
        engine="transkun",
        source="original",
        project=project,
        midi_path=tmp / f"{task_id}.mid",
        render_path=render,
        variant=variant,
        raw_note_count=notes,
        final_note_count=notes,
    )


def test_single_instance_activation_and_notice(app) -> None:
    """第二实例发 ACTIVATE 唤起既有窗口，并只弹一次「已在运行」提示。"""
    token = uuid.uuid4().hex[:12]
    server_name = f"MIDI_AI_test_server_{token}"
    mutex_name = rf"Global\MIDI_AI_test_mutex_{token}"
    activated: list[int] = []

    guard1 = SingleInstanceGuard(
        server_name=server_name,
        mutex_name=mutex_name,
        on_activate=lambda: activated.append(1),
    )
    assert guard1.start() is True, "首个实例应接管"

    guard2 = SingleInstanceGuard(server_name=server_name, mutex_name=mutex_name)
    assert guard2.start() is False, "第二实例应识别出已有实例"
    settle(app, 0.4)
    assert activated == [1], f"主实例未收到 ACTIVATE：{activated}"

    noticed: list[tuple[str, str]] = []
    set_already_running_factory(lambda title, text: noticed.append((title, text)))
    try:
        notify_already_running(None)
    finally:
        set_already_running_factory(None)
    assert len(noticed) == 1, noticed
    assert noticed[0][0] == ALREADY_RUNNING_TITLE, noticed[0]
    assert noticed[0][1] == ALREADY_RUNNING_TEXT, noticed[0]
    assert "已在运行中" in noticed[0][1]

    guard1.stop()
    guard2.stop()
    print("  P7-T1 单实例唤起 + 单次「已在运行」提示：PASS")


def test_missing_model_text(app, window, workspace) -> None:
    """模型未下载弹窗：文案为「下载位置：」，无「期望位置」，按钮中文「确定」。"""
    import midi_ai.gui.pages.workspace as workspace_module

    created: list[QMessageBox] = []
    real_open = QMessageBox.open

    def spy_open(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        created.append(self)
        return real_open(self, *args, **kwargs)

    QMessageBox.open = spy_open  # type: ignore[assignment]
    real_find = workspace_module.find_model_weight
    workspace_module.find_model_weight = lambda key: None  # type: ignore[assignment]
    try:
        assert workspace._require_model("transkun") is False
    finally:
        QMessageBox.open = real_open  # type: ignore[assignment]
        workspace_module.find_model_weight = real_find  # type: ignore[assignment]

    assert created, "没有弹出模型未下载提示"
    box = created[-1]
    assert box.windowTitle() == "模型尚未下载", box.windowTitle()
    text = box.text()
    assert "下载位置：" in text, text
    assert "期望位置" not in text, text
    buttons = [b.text() for b in box.buttons()]
    assert "确定" in buttons, buttons
    assert "OK" not in buttons, buttons
    print("  P7-T2 「下载位置：」+ 中文「确定」按钮：PASS")


def test_result_combo_labels(app, workspace) -> None:
    """下拉框隐藏 t0006 编号、中文短文案、完整信息进 tooltip、宽度自适应。"""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p7_labels_"))
    item = workspace._state.add_file(
        AudioInfo(path=str(tmp / "a.wav"), duration=20.0, sample_rate=44100, channels=2)
    )
    shutil.copy(SAMPLE, tmp / "a.wav")
    item.results = [
        _make_result("t0006", tmp, "final", 1805),
        _make_result("t0006", tmp, "raw", 1846),
    ]
    item.selected_result_id = item.results[0].result_id
    workspace._set_active(0, force=True)
    settle(app, 0.2)

    labels = [workspace._result_box.itemText(i) for i in range(workspace._result_box.count())]
    assert any("后处理版（1805 音符）" == text for text in labels), labels
    assert any("原始输出（1846 音符）" == text for text in labels), labels
    assert all("t0006" not in text for text in labels), labels

    tooltips = [
        workspace._result_box.itemData(i, Qt.ItemDataRole.ToolTipRole)
        for i in range(workspace._result_box.count())
    ]
    assert any("t0006" in tip for tip in tooltips), tooltips
    assert any("原始 1846" in tip for tip in tooltips), tooltips

    view = workspace._result_box.view()
    fm = workspace._result_box.fontMetrics()
    content = max(fm.horizontalAdvance(text) for text in labels)
    assert view.minimumWidth() >= max(workspace._result_box.width(), content + 28), (
        view.minimumWidth(),
        content + 28,
    )
    print("  P7-T3 转写版本下拉框文案 / tooltip / 自适应宽度：PASS")


def test_operation_confirm_every_click(app, workspace) -> None:
    """每次点击都弹卡顿确认；取消不提交，确定才提交（连续两次也要各弹一次）。"""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p7_confirm_"))
    workspace._state.clear()
    item = workspace._state.add_file(
        AudioInfo(path=str(tmp / "a.wav"), duration=20.0, sample_rate=44100, channels=2)
    )
    shutil.copy(SAMPLE, tmp / "a.wav")
    item.selected_engine = "transkun"
    workspace._set_active(0, force=True)
    settle(app, 0.2)

    calls: list[tuple[str, str, str]] = []
    submitted: list[str] = []

    class _StubTask:
        id = "stub-transcribe"
        kind = "transcribe"
        label = "转写"
        is_active = False
        progress = 1.0
        meta: dict = {}

    def fake_submit(kind, label, fn, key=None, meta=None):  # noqa: ANN002, ANN003
        submitted.append(kind)
        return _StubTask()

    real_submit = workspace._tm.submit
    workspace._tm.submit = fake_submit  # type: ignore[assignment]
    try:
        # 未分轨时点击转写：先提示「请先分离音轨」
        workspace.set_confirm_hook(lambda title, text, ok: calls.append((title, text, ok)) or False)
        workspace._start_transcribe(0)
        settle(app, 0.1)
        assert len(calls) == 1 and calls[0][0] == "请先分离音轨" and calls[0][2] == "立即分离音轨", calls
        assert submitted == [], submitted

        # 补上分轨结果后，每次点击转写都必弹卡顿确认
        from midi_ai.core.separation import Stem  # noqa: PLC0415
        piano_wav = tmp / "piano.wav"
        other_wav = tmp / "other.wav"
        shutil.copy(SAMPLE, piano_wav)
        shutil.copy(SAMPLE, other_wav)
        item.stems = [
            Stem(key="piano", name="piano", path=piano_wav, duration=20.0, sample_rate=44100, channels=2),
            Stem(key="other", name="other", path=other_wav, duration=20.0, sample_rate=44100, channels=2),
        ]
        item.selected_source = "piano"
        calls.clear()
        workspace._start_transcribe(0)
        workspace._start_transcribe(0)
        settle(app, 0.15)
        ops = [c for c in calls if c[0] == OPERATION_CONFIRM_TITLE]
        assert len(ops) == 2, calls  # 连续两次点击，每次必弹
        assert all(c[2] == "确定" for c in ops), ops
        assert all(OPERATION_CONFIRM_TEXT in c[1] for c in ops), ops
        assert submitted == [], "点「取消」仍然提交了任务"

        calls.clear()
        workspace.set_confirm_hook(lambda title, text, ok: calls.append((title, text, ok)) or True)
        workspace._start_transcribe(0)
        settle(app, 0.15)
        assert len([c for c in calls if c[0] == OPERATION_CONFIRM_TITLE]) == 1, calls
        assert submitted == ["transcribe"], submitted

        # 分离音轨同样每次必弹（先清空分轨避免触发「已有分离结果」）
        item.stems = []
        calls.clear()
        workspace.set_confirm_hook(lambda title, text, ok: calls.append((title, text, ok)) or False)
        workspace._start_separate(0)
        workspace._start_separate(0)
        settle(app, 0.15)
        ops = [c for c in calls if c[0] == OPERATION_CONFIRM_TITLE]
        assert len(ops) == 2, calls
        assert all(c[2] == "确定" for c in ops), ops

        calls.clear()
        workspace.set_confirm_hook(lambda title, text, ok: calls.append((title, text, ok)) or True)
        workspace._start_separate(0)
        settle(app, 0.15)
        assert submitted == ["transcribe", "separate"], submitted
    finally:
        workspace._tm.submit = real_submit  # type: ignore[assignment]
        workspace.set_confirm_hook(None)

    print("  P7-T4 卡顿确认每次必弹 + 取消/确定语义：PASS")


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p7_models_"))
    settings_backup = _models_fixture.install(model_tmp)
    try:
        state = AppState()
        tm = __import__("midi_ai.core.tasks", fromlist=["TaskManager"]).TaskManager(
            model_manager=default_model_manager()
        )
        window = MainWindow(state, tm, default_model_manager())
        workspace = window._workspace
        window.show()
        window.resize(1320, 860)
        settle(app, 0.2)

        test_single_instance_activation_and_notice(app)
        test_missing_model_text(app, window, workspace)
        test_result_combo_labels(app, workspace)
        test_operation_confirm_every_click(app, workspace)
    finally:
        _models_fixture.restore(settings_backup)
    print("\nP7 ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
