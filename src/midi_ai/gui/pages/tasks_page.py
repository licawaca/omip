"""任务页：全部任务列表 + 状态 + 进度 + 取消 + 缓存统计与清理（P0-7）。"""

from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...core.cache import CATEGORIES, clean_cache, format_size, scan_cache
from ...core.tasks import TaskManager
from ..state import AppState
from ..style import COLORS
from ..widgets.task_item import TaskItem


class _CacheSignals(QObject):
    done = Signal(object)


class _CacheWorker(QRunnable):
    """后台扫描/清理缓存，避免阻塞 GUI。"""

    def __init__(self, mode: str, output_dir: str = "", protected: list[str] | None = None):
        super().__init__()
        self._mode = mode
        self._output_dir = output_dir or None
        self._protected = protected or []
        self.signals = _CacheSignals()

    def run(self) -> None:
        try:
            if self._mode == "scan":
                result = scan_cache(self._output_dir)
            else:
                result = clean_cache(
                    self._output_dir,
                    protected_paths=self._protected,
                )
        except Exception as exc:  # noqa: BLE001
            result = exc
        try:
            self.signals.done.emit(result)
        except RuntimeError:
            pass


class TasksPage(QWidget):
    def __init__(
        self,
        task_manager: TaskManager,
        state: AppState | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._tm = task_manager
        self._state = state
        self._dead = False
        self._alive = [True]
        self._scan_seq = 0
        self._clear_status_on_scan = True
        self._items: dict[str, TaskItem] = {}
        self._protected_provider = None
        self._cache_workers: set[_CacheWorker] = set()
        alive = self._alive
        self.destroyed.connect(lambda *_args: alive.__setitem__(0, False))

        header = QHBoxLayout()
        title = QLabel("任务队列")
        title.setObjectName("title")
        self._clear_btn = QPushButton("清除已完成")
        self._clear_btn.setObjectName("ghost")
        self._cancel_all_btn = QPushButton("全部取消")
        self._cancel_all_btn.setObjectName("ghost")
        header.addWidget(title, 1)
        header.addWidget(self._cancel_all_btn)
        header.addWidget(self._clear_btn)

        self._list = QWidget()
        self._list_layout = QVBoxLayout(self._list)
        self._list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._list_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._list)

        cache_box = self._build_cache_box()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(12)
        outer.addLayout(header)
        outer.addWidget(scroll, 1)
        outer.addWidget(cache_box)

        self._clear_btn.clicked.connect(self._on_clear_finished)
        self._cancel_all_btn.clicked.connect(self._tm.cancel_all)
        self._tm.signals.task_added.connect(self._on_added)
        self._tm.signals.task_updated.connect(self._on_updated)
        self._tm.signals.task_finished.connect(self._on_updated)

        for task in self._tm.tasks():
            self._add_item(task)

        self._refresh_cache()

    # ------------------------------------------------------------------
    # 缓存（P0-7）
    # ------------------------------------------------------------------
    def _build_cache_box(self) -> QGroupBox:
        box = QGroupBox("缓存")
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self._cache_total = QLabel("缓存占用：计算中…")
        self._cache_cleanable = QLabel("可清理：计算中…")
        form.addRow(self._cache_total)
        form.addRow(self._cache_cleanable)

        self._cache_rows: dict[str, QLabel] = {}
        for category in CATEGORIES:
            label = QLabel("—")
            label.setObjectName("muted")
            form.addRow(category.label, label)
            self._cache_rows[category.key] = label

        self._cache_status = QLabel("")
        self._cache_status.setObjectName("muted")
        form.addRow("", self._cache_status)

        buttons = QHBoxLayout()
        self._cache_refresh = QPushButton("刷新统计")
        self._cache_refresh.setObjectName("ghost")
        self._cache_clean = QPushButton("清理缓存")
        buttons.addWidget(self._cache_refresh)
        buttons.addWidget(self._cache_clean)
        buttons.addStretch(1)
        form.addRow("", buttons)

        layout = QVBoxLayout(box)
        layout.addLayout(form)

        self._cache_refresh.clicked.connect(self._refresh_cache)
        self._cache_clean.clicked.connect(self._confirm_clean)
        return box

    def set_protected_paths_provider(self, provider) -> None:
        """注入「正在使用的文件」提供者，清理时跳过这些文件。"""
        self._protected_provider = provider

    def _output_dir(self) -> str:
        if self._state is not None:
            return self._state.settings.output_dir or ""
        return ""

    def _refresh_cache(self, clear_status: bool = True) -> None:
        self._scan_seq += 1
        seq = self._scan_seq
        self._clear_status_on_scan = bool(clear_status)
        self._cache_total.setText("缓存占用：计算中…")
        self._cache_cleanable.setText("可清理：计算中…")
        self._cache_refresh.setEnabled(False)
        worker = _CacheWorker("scan", self._output_dir())
        worker.signals.setParent(self)
        self._cache_workers.add(worker)
        worker.signals.done.connect(lambda res, s=seq, w=worker: self._finish_scan_worker(s, w, res))
        QThreadPool.globalInstance().start(worker)

    def _finish_scan_worker(self, seq: int, worker: _CacheWorker, result) -> None:
        self._cache_workers.discard(worker)
        if self._dead or not self._alive[0] or seq != self._scan_seq:
            return
        self._on_cache_scanned(result)

    def _on_destroyed(self, *_args) -> None:
        self._dead = True
        self._alive[0] = False

    def _on_cache_scanned(self, result) -> None:
        if self._dead or not self._alive[0]:
            return
        self._cache_refresh.setEnabled(True)
        if isinstance(result, Exception):
            self._cache_status.setText(f"统计失败：{type(result).__name__}: {result}")
            return
        self._cache_total.setText(f"缓存占用：{format_size(result.total_size)}（{result.total_count} 个文件）")
        self._cache_cleanable.setText(f"可清理：{format_size(result.cleanable_size)}")
        for key, label in self._cache_rows.items():
            stat = result.categories.get(key)
            label.setText(f"{format_size(stat.size)}（{stat.count} 个）" if stat else "—")
        if self._clear_status_on_scan:
            self._cache_status.setText("")

    def _confirm_clean(self) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("清理缓存")
        box.setText(
            "将清理可安全删除的缓存文件（解码缓存、分离音轨、转写中间结果、"
            "MIDI 试听 WAV、历史日志）。\n"
            "不会删除原始音频、导出的 MIDI、SoundFont 与模型文件。"
        )
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.buttonClicked.connect(self._on_clean_answer)
        box.open()

    def _on_clean_answer(self, button) -> None:
        if button != self.sender().button(QMessageBox.StandardButton.Yes):
            return
        self._start_clean()

    def _start_clean(self) -> None:
        protected = self._protected_provider() if self._protected_provider else []
        self._cache_clean.setEnabled(False)
        self._cache_status.setText("清理中…")
        worker = _CacheWorker("clean", self._output_dir(), protected)
        worker.signals.setParent(self)
        self._cache_workers.add(worker)
        worker.signals.done.connect(lambda res, w=worker: self._finish_clean_worker(w, res))
        QThreadPool.globalInstance().start(worker)

    def _finish_clean_worker(self, worker: _CacheWorker, result) -> None:
        self._cache_workers.discard(worker)
        if self._dead or not self._alive[0]:
            return
        self._on_cache_cleaned(result)

    def _on_cache_cleaned(self, result) -> None:
        if self._dead or not self._alive[0]:
            return
        self._cache_clean.setEnabled(True)
        if isinstance(result, Exception):
            self._cache_status.setText(f"清理失败：{type(result).__name__}: {result}")
            return
        parts = [f"已清理 {result.removed_count} 个文件，释放 {format_size(result.removed_bytes)}"]
        if result.skipped:
            parts.append(f"{len(result.skipped)} 个文件因占用/最近修改被跳过")
        if result.failed:
            parts.append(f"{len(result.failed)} 个文件清理失败")
        self._cache_status.setText("，".join(parts))
        self._refresh_cache(clear_status=False)

    def _on_clear_finished(self) -> None:
        self._tm.clear_finished()
        alive_ids = {t.id for t in self._tm.tasks()}
        for tid in list(self._items):
            if tid not in alive_ids:
                widget = self._items.pop(tid)
                self._list_layout.removeWidget(widget)
                widget.deleteLater()
        self._refresh_counts()

    # ------------------------------------------------------------------
    def _add_item(self, task) -> None:
        if task.id in self._items:
            return
        item = TaskItem(task, self._list)
        item.cancelRequested.connect(self._tm.cancel)
        self._items[task.id] = item
        # 插到末尾 stretch 之前：任务卡片从顶部依次向下排，stretch 只吸收
        # 底部剩余空间（避免卡片沉到窗口最底部）。
        self._list_layout.insertWidget(max(0, self._list_layout.count() - 1), item)
        self._refresh_counts()

    def _on_added(self, task_id: str) -> None:
        task = self._tm.get(task_id)
        if task:
            self._add_item(task)

    def _on_updated(self, task_id: str) -> None:
        task = self._tm.get(task_id)
        item = self._items.get(task_id)
        if task and item:
            item.update_from(task)
        self._refresh_counts()

    def _refresh_counts(self) -> None:
        active = len(self._tm.active_tasks())
        self._cancel_all_btn.setEnabled(active > 0)
        self._clear_btn.setEnabled(len(self._tm.tasks()) > active)
