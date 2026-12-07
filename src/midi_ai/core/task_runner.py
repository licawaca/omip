"""纯 Python 无 Qt 任务调度器（供 FastAPI 后端与无头推理进程复用）。

- 完全不依赖 ``PySide6``；
- GPU 推理与音频处理在单工作线程内串行执行，严防显存竞争；
- 支持任务唯一性键去重（``TaskConflict``）、实时取消标志与线程安全事件订阅；
- 事件字典均为纯 JSON 可序列化结构，直接推送给 WebSocket 客户端。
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

from ..config import mask_secret, patch_runtime_env
from ..exceptions import MidiAiError, TaskCancelled
from ..logging_setup import get_logger
from .model_manager import ModelManager, default_model_manager

log = get_logger("task_runner")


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
    progress: float = 0.0
    stage: str = ""
    message: str = ""
    error: str = ""
    result: Any = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    duration: float | None = None
    cancel_flag: bool = False
    key: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.state in (TaskState.PENDING, TaskState.RUNNING)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "state": self.state.value,
            "progress": self.progress,
            "stage": self.stage,
            "message": mask_secret(self.message),
            "error": mask_secret(self.error),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration": self.duration,
            "key": self.key,
            "meta": dict(self.meta),
        }


EventCb = Callable[[dict[str, Any]], None]


class TaskContext:
    """传给后台任务函数的线程安全进度与取消上下文。"""

    _UI_MIN_INTERVAL_S = 0.10

    def __init__(self, task: Task, emit_fn: EventCb) -> None:
        self.task = task
        self._emit_fn = emit_fn
        self._last_emit = 0.0
        self._last_progress = float("nan")
        self._last_stage = ""

    def _emit_throttled(self) -> None:
        now = time.monotonic()
        if now - self._last_emit < self._UI_MIN_INTERVAL_S:
            return
        self._last_emit = now
        self._emit_fn({"type": "task_updated", "task": self.task.to_dict()})

    def update_progress(self, frac: float, stage: str = "") -> None:
        f = float(frac)
        frac = -1.0 if (not math.isfinite(f) or f < 0) else max(0.0, min(1.0, f))
        stage_changed = bool(stage) and stage != self._last_stage
        if stage:
            self.task.stage = stage
        self.task.progress = frac
        now = time.monotonic()
        is_major = stage_changed and ("/" not in stage) and ("%" not in stage)
        progress_changed = abs(frac - self._last_progress) >= 0.005 or (
            frac != self._last_progress and frac in (0.0, 1.0)
        )
        if (
            self._last_emit == 0.0
            or frac >= 1.0
            or is_major
            or (now - self._last_emit >= self._UI_MIN_INTERVAL_S and (progress_changed or stage_changed))
        ):
            self._last_emit = now
            self._last_progress = frac
            if stage:
                self._last_stage = stage
            self._emit_fn({"type": "task_updated", "task": self.task.to_dict()})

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
        self._emit_fn({
            "type": "log_message",
            "level": level,
            "message": mask_secret(message),
            "task_id": self.task.id,
        })

    def emit_event(self, payload: dict[str, Any]) -> None:
        """向实时 WS 广播通道发送自定义结构化事件（如流式音符预览）。"""
        self._emit_fn(payload)


class TaskRunner:
    """纯 Python 串行任务队列管理器（无任何 Qt 依赖）。"""

    def __init__(self, model_manager: ModelManager | None = None) -> None:
        self._mm = model_manager or default_model_manager()
        self._lock = threading.RLock()
        self._sub_lock = threading.RLock()
        self._tasks: dict[str, Task] = {}
        self._order: list[str] = []
        self._subscribers: dict[int, EventCb] = {}
        self._next_sub_id = 1
        self._queue: queue.Queue[tuple[Task | None, Callable[[TaskContext], Any] | None]] = queue.Queue()
        self._stop_flag = False
        self._worker = threading.Thread(
            target=self._run_loop, name="omip-task-runner", daemon=True
        )
        self._worker.start()

        ref = weakref.ref(self)
        atexit.register(lambda: (obj := ref()) is not None and obj.stop())

    def subscribe(self, cb: EventCb) -> Callable[[], None]:
        with self._sub_lock:
            sid = self._next_sub_id
            self._next_sub_id += 1
            self._subscribers[sid] = cb

        def _unsub() -> None:
            with self._sub_lock:
                self._subscribers.pop(sid, None)

        return _unsub

    def _emit(self, payload: dict[str, Any]) -> None:
        with self._sub_lock:
            subs = list(self._subscribers.values())
        for cb in subs:
            try:
                cb(payload)
            except Exception:  # noqa: BLE001
                log.debug("TaskRunner 订阅回调异常", exc_info=True)

    def _run_loop(self) -> None:
        patch_runtime_env()
        log.info("TaskRunner 后台线程启动（thread=%s）", threading.current_thread().name)
        while not self._stop_flag:
            try:
                task, fn = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if task is None or fn is None:
                self._queue.task_done()
                break

            ctx = TaskContext(task, self._emit)
            try:
                if task.cancel_flag:
                    task.state = TaskState.CANCELLED
                    task.stage = "已取消"
                    task.finished_at = time.time()
                    task.duration = 0.0
                    continue

                task.state = TaskState.RUNNING
                task.started_at = time.time()
                task.stage = "准备中"
                self._emit({"type": "task_updated", "task": task.to_dict()})
                log.info("任务开始：[%s] %s", task.kind, task.label)

                result = fn(ctx)
                if task.cancel_flag:
                    raise TaskCancelled("任务已取消")

                task.result = result
                task.state = TaskState.DONE
                task.progress = 1.0
                if not task.stage or task.stage == "准备中":
                    task.stage = "完成"
                task.finished_at = time.time()
                task.duration = task.finished_at - task.started_at
                log.info("任务完成：[%s] %s（%.2fs）", task.kind, task.label, task.duration)
            except TaskCancelled as exc:
                task.state = TaskState.CANCELLED
                task.stage = "已取消"
                task.error = str(exc) or "用户取消"
                task.finished_at = time.time()
                task.duration = (task.finished_at - task.started_at) if task.started_at else 0.0
                log.info("任务取消：[%s] %s", task.kind, task.label)
            except MidiAiError as exc:
                task.state = TaskState.FAILED
                task.stage = "失败"
                task.error = mask_secret(str(exc))
                task.finished_at = time.time()
                task.duration = (task.finished_at - task.started_at) if task.started_at else 0.0
                log.error("任务失败：[%s] %s → %s", task.kind, task.label, task.error)
            except Exception as exc:  # noqa: BLE001
                task.state = TaskState.FAILED
                task.stage = "异常"
                task.error = mask_secret(f"{type(exc).__name__}: {exc}")
                task.finished_at = time.time()
                task.duration = (task.finished_at - task.started_at) if task.started_at else 0.0
                log.exception("任务未捕获异常：[%s] %s", task.kind, task.label)
            finally:
                self._emit({"type": "task_finished", "task": task.to_dict()})
                self._queue.task_done()

    def submit(
        self,
        kind: str,
        label: str,
        fn: Callable[[TaskContext], Any],
        *,
        key: str = "",
        meta: dict[str, Any] | None = None,
        unique: bool = True,
        replace_existing: bool = False,
    ) -> Task:
        replaced_snaps: list[dict[str, Any]] = []
        with self._lock:
            if unique and key:
                for t in self._tasks.values():
                    if t.key == key and t.is_active and not t.cancel_flag:
                        if replace_existing:
                            t.cancel_flag = True
                            t.stage = "已由新请求取代"
                            replaced_snaps.append(t.to_dict())
                        else:
                            self._emit({
                                "type": "task_rejected",
                                "key": key,
                                "existing_id": t.id,
                            })
                            raise TaskConflict(key, t)

            tid = uuid.uuid4().hex[:10]
            task = Task(
                id=tid,
                kind=kind,
                label=label,
                key=key,
                meta=dict(meta or {}),
            )
            self._tasks[tid] = task
            self._order.append(tid)
            self._queue.put((task, fn))

        for snap in replaced_snaps:
            self._emit({"type": "task_updated", "task": snap})
        self._emit({"type": "task_added", "task": task.to_dict()})
        return task

    def cancel_by_key(self, key: str) -> list[str]:
        if not key:
            return []
        snaps: list[dict[str, Any]] = []
        ids: list[str] = []
        with self._lock:
            for t in self._tasks.values():
                if t.key == key and t.is_active and not t.cancel_flag:
                    t.cancel_flag = True
                    t.stage = "正在取消…"
                    ids.append(t.id)
                    snaps.append(t.to_dict())
        for snap in snaps:
            self._emit({"type": "task_updated", "task": snap})
        return ids

    def cancel_by_song(self, song_id: str) -> list[str]:
        if not song_id:
            return []
        prefix = f"{song_id}:"
        snaps: list[dict[str, Any]] = []
        ids: list[str] = []
        with self._lock:
            for t in self._tasks.values():
                if not t.is_active:
                    continue
                if t.meta.get("song_id") == song_id or t.key.startswith(prefix):
                    t.cancel_flag = True
                    t.stage = "曲目已移除，正在取消…"
                    ids.append(t.id)
                    snaps.append(t.to_dict())
        for snap in snaps:
            self._emit({"type": "task_updated", "task": snap})
        return ids

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or not task.is_active:
                return False
            task.cancel_flag = True
            task.stage = "正在取消…"
            snap = task.to_dict()
        self._emit({"type": "task_updated", "task": snap})
        return True

    def cancel_all(self) -> int:
        with self._lock:
            targets = [t for t in self._tasks.values() if t.is_active]
            snaps: list[dict[str, Any]] = []
            for t in targets:
                t.cancel_flag = True
                t.stage = "正在取消…"
                snaps.append(t.to_dict())
        for snap in snaps:
            self._emit({"type": "task_updated", "task": snap})
        return len(snaps)

    def get(self, task_id: str) -> Task | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self) -> list[Task]:
        with self._lock:
            return [self._tasks[tid] for tid in self._order if tid in self._tasks]

    def has_active(self) -> bool:
        with self._lock:
            return any(t.is_active for t in self._tasks.values())

    def clear_finished(self) -> int:
        with self._lock:
            done_ids = [tid for tid, t in self._tasks.items() if not t.is_active]
            for tid in done_ids:
                self._tasks.pop(tid, None)
            self._order = [tid for tid in self._order if tid in self._tasks]
            return len(done_ids)

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_flag = True
        self.cancel_all()
        self._queue.put((None, None))
        if self._worker.is_alive():
            self._worker.join(timeout=timeout)
