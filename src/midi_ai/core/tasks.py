"""任务管理：串行队列 + 状态机 + 真实进度 + 取消。

- 所有耗时任务在单个 ``QThread`` worker 中串行执行，GUI 主线程零阻塞。
- 状态机：pending → running → done / failed / cancelled。
- 进度来自真实处理回调（分段计数、渲染帧数），无法精确计算时为 -1（不定进度）。
- 任务结束后按需释放模型显存。
- 任务唯一性：``Task.key``（``song_id + operation + stem_id``）+ ``submit(unique=True)``
  在任务管理层做原子性检查，重复提交直接抛 ``TaskConflict``，不依赖按钮禁用。
"""

from __future__ import annotations

import atexit
import math
import queue
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from PySide6.QtCore import QObject, QThread, Signal

from ..config import patch_runtime_env
from ..exceptions import MidiAiError, TaskCancelled
from ..logging_setup import get_logger
from .model_manager import ModelManager, default_model_manager

log = get_logger("tasks")


class TaskState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskConflict(RuntimeError):
    """同一唯一性键上已有活动任务，拒绝重复提交。"""

    def __init__(self, key: str, existing: "Task"):
        super().__init__(f"任务已存在：{key} -> {existing.id}（{existing.label}）")
        self.key = key
        self.existing_id = existing.id
        self.existing_label = existing.label


@dataclass
class Task:
    id: str
    kind: str
    label: str
    state: TaskState = TaskState.PENDING
    progress: float = 0.0  # -1 = 不定进度
    stage: str = ""
    message: str = ""
    error: str = ""
    result: Any = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    duration: float | None = None
    cancel_flag: bool = False
    # 唯一性键：song_id + operation + stem_id；空串表示不参与去重
    key: str = ""
    # 附加元数据（song_id / operation / stem_id），供 GUI 精确回溯
    meta: dict = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.state in (TaskState.PENDING, TaskState.RUNNING)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "state": self.state.value,
            "progress": self.progress,
            "stage": self.stage,
            "message": self.message,
            "error": self.error,
            "duration": self.duration,
            "key": self.key,
        }


class TaskSignals(QObject):
    task_added = Signal(str)
    task_updated = Signal(str)
    task_finished = Signal(str)
    log_message = Signal(str, str)
    task_rejected = Signal(str, str)  # (key, existing_task_id)


def _safe_emit(signal: Any, *args: Any) -> None:
    try:
        signal.emit(*args)
    except RuntimeError:
        pass
    except Exception:  # noqa: BLE001
        log.debug("任务信号发射异常", exc_info=True)


class TaskContext:
    """传给任务函数的上下文。"""

    # 后台任务向 UI 发进度信号的最小间隔：防止信号队列拥堵主事件循环
    _UI_MIN_INTERVAL_S = 0.12

    def __init__(self, task: Task, signals: TaskSignals):
        self.task = task
        self.signals = signals
        self._last_emit = 0.0
        self._last_progress = float("nan")
        self._last_stage = ""

    def _emit_throttled(self) -> None:
        now = time.monotonic()
        if now - self._last_emit < self._UI_MIN_INTERVAL_S:
            return
        self._last_emit = now
        _safe_emit(self.signals.task_updated, self.task.id)

    def update_progress(self, frac: float, stage: str = "") -> None:
        f = float(frac)
        frac = -1.0 if (not math.isfinite(f) or f < 0) else max(0.0, min(1.0, f))
        stage_changed = bool(stage) and stage != self._last_stage
        if stage:
            self.task.stage = stage
        self.task.progress = frac
        # 大阶段切换（非 "X/Y 段" 计数）或完成瞬间立即发；高频分段进度按 >=120ms 节流
        now = time.monotonic()
        is_major_stage = stage_changed and ("/" not in stage) and ("%" not in stage)
        progress_changed = abs(frac - self._last_progress) >= 0.005 or (
            frac != self._last_progress and frac in (0.0, 1.0)
        )
        if (
            self._last_emit == 0.0
            or frac >= 1.0
            or is_major_stage
            or (now - self._last_emit >= self._UI_MIN_INTERVAL_S and (progress_changed or stage_changed))
        ):
            self._last_emit = now
            self._last_progress = frac
            if stage:
                self._last_stage = stage
            _safe_emit(self.signals.task_updated, self.task.id)

    def set_stage(self, stage: str) -> None:
        if stage == self.task.stage:
            return
        self.task.stage = stage
        self._emit_throttled()

    def set_message(self, message: str) -> None:
        if message == self.task.message:
            return
        self.task.message = message
        self._emit_throttled()

    def is_cancelled(self) -> bool:
        return self.task.cancel_flag

    def check_cancel(self) -> None:
        if self.task.cancel_flag:
            raise TaskCancelled("任务已取消")

    def log(self, message: str, level: str = "info") -> None:
        _safe_emit(self.signals.log_message, level, message)


class _TaskWorker(QThread):
    def __init__(self, manager: "TaskManager"):
        super().__init__(parent=manager)
        self.manager = manager
        self._queue: queue.Queue = queue.Queue()
        self._stop_flag = False

    def submit(self, task: Task, fn: Callable[[TaskContext], Any]) -> None:
        self._queue.put((task, fn))

    def stop(self) -> None:
        self._stop_flag = True
        self._queue.put((None, None))

    def run(self) -> None:  # noqa: D401
        # 让 demucs / pydub 能找到 ffmpeg；禁止联网检查权重
        patch_runtime_env()
        log.info("任务 worker 已启动（thread=%s）", threading.current_thread().name)

        while not self._stop_flag:
            try:
                task, fn = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if task is None:
                break
            try:
                self._run_one(task, fn)
            except BaseException:  # noqa: BLE001 - worker 线程本身绝不能死
                log.error("任务执行器内部异常（已拦截）：%s",
                          getattr(task, "label", "?"), exc_info=True)
                try:
                    mgr = self.manager
                    task.state = TaskState.FAILED
                    task.stage = "失败"
                    task.error = "任务执行器内部异常"
                    task.finished_at = time.time()
                    _safe_emit(mgr.signals.task_finished, task.id)
                    _safe_emit(mgr.signals.task_updated, task.id)
                except Exception:  # noqa: BLE001
                    log.debug("异常收尾失败", exc_info=True)

    def _run_one(self, task: Task, fn: Callable[[TaskContext], Any]) -> None:
        mgr = self.manager
        with mgr._lock:
            if task.cancel_flag or task.state == TaskState.CANCELLED:
                task.state = TaskState.CANCELLED
                task.stage = task.stage or "已取消"
                need_emit = task.finished_at is None
                if need_emit:
                    task.finished_at = time.time()
                cancelled_before_start = True
            else:
                need_emit = False
                cancelled_before_start = False
                task.state = TaskState.RUNNING
                task.started_at = time.time()
                task.progress = -1.0
                task.stage = "等待中"
                task.error = ""
        if cancelled_before_start:
            if need_emit:
                _safe_emit(mgr.signals.task_finished, task.id)
                _safe_emit(mgr.signals.task_updated, task.id)
            log.info("任务排队期间已取消：%s", task.label)
            return
        _safe_emit(mgr.signals.task_updated, task.id)

        ctx = TaskContext(task, mgr.signals)
        try:
            result = fn(ctx)
            if task.cancel_flag:
                raise TaskCancelled("任务已取消")
            with mgr._lock:
                task.result = result
                task.state = TaskState.DONE
                task.progress = 1.0
                task.stage = "已完成"
        except TaskCancelled as exc:
            with mgr._lock:
                task.state = TaskState.CANCELLED
                task.error = str(exc) or "用户取消"
                task.stage = "已取消"
            log.info("任务取消：%s", task.label)
        except BaseException as exc:  # noqa: BLE001
            with mgr._lock:
                task.state = TaskState.FAILED
                task.error = f"{type(exc).__name__}: {exc}"
                task.stage = "失败"
            log.error("任务失败：%s | %s", task.label, task.error, exc_info=True)
        finally:
            with mgr._lock:
                task.finished_at = time.time()
                if task.started_at:
                    task.duration = task.finished_at - task.started_at
            if mgr.unload_after_task:
                try:
                    mgr.model_manager.unload_all()
                except Exception:
                    log.debug("模型释放失败", exc_info=True)
            # 所有终态都发 task_finished，GUI 才能统一收尾
            _safe_emit(mgr.signals.task_finished, task.id)
            _safe_emit(mgr.signals.task_updated, task.id)


class TaskManager(QObject):
    def __init__(
        self,
        parent: QObject | None = None,
        model_manager: ModelManager | None = None,
        unload_after_task: bool = True,
    ):
        super().__init__(parent)
        self.signals = TaskSignals(self)
        self.model_manager = model_manager or default_model_manager()
        self.unload_after_task = unload_after_task
        self._lock = threading.RLock()
        self._tasks: dict[str, Task] = {}
        self._order: list[str] = []
        self._seq = 0
        self._worker = _TaskWorker(self)
        self._worker_started = False
        weak_self = weakref.ref(self)

        def _on_exit() -> None:
            mgr = weak_self()
            if mgr is not None:
                mgr._emergency_stop()

        self._atexit_cb = _on_exit
        try:
            atexit.register(self._atexit_cb)
        except Exception:  # noqa: BLE001
            pass

    def _ensure_worker(self) -> None:
        with self._lock:
            if not self._worker.isRunning():
                self._worker._stop_flag = False
                self._worker.start(QThread.Priority.LowPriority)
                self._worker_started = True

    def _emergency_stop(self) -> None:
        try:
            self.cancel_all()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._worker.stop()
            if not self._worker.wait(2000):
                self._worker.terminate()
                self._worker.wait(500)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    def find_active(self, key: str) -> Task | None:
        """按唯一性键查找仍在排队/运行的任务。"""
        if not key:
            return None
        with self._lock:
            for tid in list(self._order):
                task = self._tasks.get(tid)
                if task is not None and task.key == key and task.is_active:
                    return task
        return None

    def submit(
        self,
        kind: str,
        label: str,
        fn: Callable[[TaskContext], Any],
        *,
        key: str = "",
        meta: dict | None = None,
    ) -> Task:
        """提交任务。

        ``key`` 非空时做原子性唯一性检查：同一键上已有 PENDING/RUNNING 任务则抛
        ``TaskConflict``，不会创建第二个任务。检查与插入在同一段同步代码内完成，
        连续点击也只会有一次成功。
        """
        with self._lock:
            if key:
                existing = self.find_active(key)
                if existing is not None:
                    existing_id = existing.id
                    existing_obj = existing
                    existing_err = TaskConflict(key, existing_obj)
                else:
                    existing_err = None
            else:
                existing_err = None
            if existing_err is None:
                self._seq += 1
                task = Task(id=f"t{self._seq:04d}", kind=kind, label=label, key=key, meta=dict(meta or {}))
                self._tasks[task.id] = task
                self._order.append(task.id)
        if existing_err is not None:
            _safe_emit(self.signals.task_rejected, key, existing_err.existing_id)
            raise existing_err
        _safe_emit(self.signals.task_added, task.id)
        self._ensure_worker()
        self._worker.submit(task, fn)
        log.info("任务已提交：%s (%s)", label, task.id)
        return task

    def cancel(self, task_id: str) -> None:
        emit_finished = False
        emit_updated = False
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            if task.state == TaskState.PENDING:
                task.cancel_flag = True
                task.state = TaskState.CANCELLED
                task.stage = "已取消"
                task.finished_at = time.time()
                emit_finished = True
                emit_updated = True
            elif task.state == TaskState.RUNNING:
                task.cancel_flag = True
                task.stage = "正在取消…"
                emit_updated = True
        # 立即发终态，GUI 不必等 worker 排到这条任务才恢复按钮
        if emit_finished:
            _safe_emit(self.signals.task_finished, task_id)
        if emit_updated:
            _safe_emit(self.signals.task_updated, task_id)

    def cancel_all(self) -> None:
        with self._lock:
            tids = list(self._order)
        for tid in tids:
            self.cancel(tid)

    def get(self, task_id: str) -> Task | None:
        with self._lock:
            return self._tasks.get(task_id)

    def tasks(self) -> list[Task]:
        with self._lock:
            out: list[Task] = []
            for tid in list(self._order):
                t = self._tasks.get(tid)
                if t is not None:
                    out.append(t)
            return out

    def active_tasks(self) -> list[Task]:
        return [t for t in self.tasks() if t.is_active]

    def clear_finished(self) -> None:
        with self._lock:
            kept: list[str] = []
            for tid in self._order:
                t = self._tasks.get(tid)
                if t is not None and t.is_active:
                    kept.append(tid)
                else:
                    self._tasks.pop(tid, None)
            self._order = kept

    def shutdown(self) -> None:
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.cancel_all()
        except Exception:  # noqa: BLE001
            log.debug("cancel_all 异常", exc_info=True)
        try:
            self._worker.stop()
        except Exception:  # noqa: BLE001
            log.debug("worker.stop 异常", exc_info=True)
        try:
            if not self._worker.wait(3000):
                self._worker.terminate()
                self._worker.wait(1000)
        except Exception:  # noqa: BLE001 - 关闭路径绝不能抛给 Qt 事件循环
            log.debug("worker 关闭异常", exc_info=True)
        with self._lock:
            self._worker_started = False
