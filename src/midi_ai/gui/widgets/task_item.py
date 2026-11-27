"""任务列表条目：状态 + 进度 + 取消。"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...core.tasks import Task, TaskState

_STATE_LABEL = {
    TaskState.PENDING: ("排队中", "muted"),
    TaskState.RUNNING: ("运行中", ""),
    TaskState.DONE: ("完成", "success"),
    TaskState.FAILED: ("失败", "danger"),
    TaskState.CANCELLED: ("已取消", "warning"),
}


class TaskItem(QWidget):
    cancelRequested = Signal(str)

    def __init__(self, task: Task, parent: QWidget | None = None):
        super().__init__(parent)
        self.task_id = task.id

        self._title = QLabel(task.label)
        self._title.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self._state = QLabel("")
        self._stage = QLabel("")
        self._stage.setObjectName("muted")
        self._message = QLabel("")
        self._message.setObjectName("muted")
        self._message.setWordWrap(True)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setTextVisible(True)

        self._cancel_btn = QPushButton("取消")
        self._cancel_btn.setObjectName("ghost")
        self._cancel_btn.setFixedWidth(60)
        self._cancel_btn.clicked.connect(self._on_cancel)

        header = QHBoxLayout()
        header.addWidget(self._title, 1)
        header.addWidget(self._state)
        header.addWidget(self._cancel_btn)

        right = QVBoxLayout()
        right.addLayout(header)
        right.addWidget(self._stage)
        right.addWidget(self._bar)
        right.addWidget(self._message)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.addLayout(right)
        self.setObjectName("card")

        self.update_from(task)

    def _on_cancel(self) -> None:
        self.cancelRequested.emit(self.task_id)

    def update_from(self, task: Task) -> None:
        label, css = _STATE_LABEL.get(task.state, ("未知", "muted"))
        if self._state.text() != label:
            self._state.setText(label)
        if self._state.objectName() != css:
            self._state.setObjectName(css)
            self._state.style().unpolish(self._state)
            self._state.style().polish(self._state)

        if task.state == TaskState.RUNNING:
            if task.progress < 0:
                rng_min, rng_max, val = 0, 0, 0
            else:
                rng_min, rng_max, val = 0, 100, int(task.progress * 100)
        elif task.state == TaskState.DONE:
            rng_min, rng_max, val = 0, 100, 100
        else:
            rng_min, rng_max, val = 0, 100, 0

        if self._bar.minimum() != rng_min or self._bar.maximum() != rng_max:
            self._bar.setRange(rng_min, rng_max)
        if self._bar.value() != val:
            self._bar.setValue(val)

        stage_text = task.stage or ""
        if self._stage.text() != stage_text:
            self._stage.setText(stage_text)
        msg = task.message or task.error or ""
        if self._message.text() != msg:
            self._message.setText(msg)
        msg_obj = "danger" if task.state == TaskState.FAILED else "muted"
        if self._message.objectName() != msg_obj:
            self._message.setObjectName(msg_obj)
            self._message.style().unpolish(self._message)
            self._message.style().polish(self._message)
        show_cancel = task.state in (TaskState.PENDING, TaskState.RUNNING)
        if self._cancel_btn.isHidden() == show_cancel:
            self._cancel_btn.setVisible(show_cancel)
