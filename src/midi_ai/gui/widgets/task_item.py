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
        self._state.setText(label)
        self._state.setObjectName(css)
        self._state.setStyleSheet("")

        if task.state == TaskState.RUNNING:
            if task.progress < 0:
                self._bar.setRange(0, 0)  # 不定进度
                self._bar.setValue(0)
            else:
                self._bar.setRange(0, 100)
                self._bar.setValue(int(task.progress * 100))
        elif task.state == TaskState.DONE:
            self._bar.setRange(0, 100)
            self._bar.setValue(100)
        else:
            self._bar.setRange(0, 100)
            self._bar.setValue(0)

        self._stage.setText(task.stage or "")
        msg = task.message or task.error or ""
        self._message.setText(msg)
        self._message.setObjectName("danger" if task.state == TaskState.FAILED else "muted")
        self._cancel_btn.setVisible(task.state in (TaskState.PENDING, TaskState.RUNNING))
