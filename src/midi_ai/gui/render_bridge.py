"""QProcess 独立子进程 MIDI 渲染桥。

为什么需要它：TinySoundFont 合成（numpy + C 扩展）在 Python 线程里会抢 GIL，
主界面在渲染期间明显卡顿甚至假死。这里把整个合成 + RMS 归一化 + WAV 落盘放进
``core/render_worker.py`` 子进程（用当前 ``.venv`` 的 ``pythonw.exe`` / ``python.exe``
拉起），主进程只通过 stdout 的 JSON 行收进度；切换版本 / 重新转写 / 切歌 /
关闭软件时直接 ``kill()``，毫秒级回收，绝不堆积。

线程模型：``RenderBridge`` 活在主线程，工作线程通过信号把 ``RenderTicket`` 投递
过来（queued connection），然后阻塞等待 ``ticket.wait()``；主线程照常跑事件循环，
因此 UI 始终可响应。取消经 ``cancel()`` / ``kill_all()`` 直接杀子进程。
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import threading
import time
from typing import Callable

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal, Slot

from ..config import PACKAGE_DIR, PROJECT_ROOT
from ..exceptions import RenderError, TaskCancelled
from ..logging_setup import get_logger

log = get_logger("render_bridge")

#: 渲染子进程入口模块（随包分发，打包态由 _MEIPASS 提供）
RENDER_WORKER_MODULE = "midi_ai.core.render_worker"


def render_python() -> str:
    """渲染子进程解释器：优先项目 .venv 的 pythonw.exe（无控制台黑框）。"""
    candidates = [
        PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe",
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        pathlib.Path(sys.executable),
    ]
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return str(pathlib.Path(sys.executable))


def _package_parent() -> str:
    """让子进程能 import ``midi_ai``：开发态 src\\，打包态 _MEIPASS。"""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return str(pathlib.Path(meipass))
    return str(PACKAGE_DIR.parent)


class RenderTicket:
    """一次渲染请求的句柄（跨线程安全：内部用 Event 等待）。"""

    def __init__(self, kind: str, params: dict) -> None:
        self.kind = kind
        self.params = params
        self.done = threading.Event()
        self.result: dict | None = None
        self.error: str | None = None
        self.killed = False
        self.results: list[str] = []
        self.progress_cb: Callable[[float, str], None] | None = None

    # ------------------------------------------------------------------
    def out_paths(self) -> list[str]:
        if self.kind == "batch":
            return [str(e["out"]) for e in self.params.get("entries", [])]
        out = self.params.get("out")
        return [str(out)] if out else []

    def wait(
        self,
        cancel_cb: Callable[[], bool] | None = None,
        timeout: float | None = None,
        poll: float = 0.03,
    ) -> dict:
        """阻塞直到完成；``cancel_cb`` 为真时立即杀子进程并抛 ``TaskCancelled``。"""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if self.done.wait(poll):
                if self.error:
                    raise RenderError(self.error)
                assert self.result is not None
                return self.result
            if cancel_cb is not None and cancel_cb():
                self.killed = True
                raise TaskCancelled("用户取消渲染")
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"渲染超时：{self.out_paths()}")


class RenderBridge(QObject):
    """管理唯一一个渲染子进程（单飞：新任务直接顶替旧任务）。"""

    #: (ticket, fraction, stage)
    progress = Signal(object, float, str)
    #: (ticket,)
    finished = Signal(object)
    #: 工作线程 → 主线程的提交信号
    requestReceived = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._process: QProcess | None = None
        self._ticket: RenderTicket | None = None
        self._manifest: pathlib.Path | None = None
        self._stdout_buf = b""
        self._stderr_buf = b""
        self._lock = threading.Lock()
        self._cache: dict[str, list[str]] = {}
        #: 实际拉起过子进程的次数（测试断言缓存命中 / 单飞用）
        self.spawned = 0
        self.cache_hits = 0
        self.requestReceived.connect(self._on_request)

    # ------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self._ticket is not None

    def submit(self, kind: str, params: dict) -> RenderTicket:
        """提交渲染（可从任意线程调用；真正启动在主线程）。"""
        ticket = RenderTicket(kind, params)
        self.requestReceived.emit(ticket)
        return ticket

    def cancel(self, ticket: RenderTicket) -> None:
        """取消指定任务：直接 kill 子进程。"""
        with self._lock:
            if self._ticket is ticket and self._process is not None:
                ticket.killed = True
                log.info("取消渲染子进程：%s", ticket.out_paths())
                self._process.kill()

    def kill_all(self) -> None:
        """终止当前渲染（切换 / 重转 / 切歌 / 关闭软件时调用）。"""
        with self._lock:
            ticket = self._ticket
            proc = self._process
        if ticket is not None:
            ticket.killed = True
            ticket.error = "渲染已终止"
        if proc is not None:
            log.info("终止渲染子进程（kill_all）")
            proc.kill()

    def stop(self) -> None:
        """兼容别名。"""
        self.kill_all()

    # ------------------------------------------------------------------
    def _cache_key(self, ticket: RenderTicket) -> str:
        payload = {k: v for k, v in ticket.params.items()}
        payload["kind"] = ticket.kind
        try:
            blob = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        except (TypeError, ValueError):
            return ""
        import hashlib  # noqa: PLC0415

        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def _cache_hit(self, ticket: RenderTicket) -> bool:
        key = self._cache_key(ticket)
        if not key:
            return False
        cached = self._cache.get(key)
        if not cached:
            return False
        paths = ticket.out_paths()
        if paths and all(pathlib.Path(p).is_file() for p in paths):
            ticket.result = {
                "out": paths[-1],
                "outs": paths,
                "cached": True,
                "stats": {},
            }
            ticket.results = list(paths)
            ticket.done.set()
            self.cache_hits += 1
            self.progress.emit(ticket, 1.0, "命中渲染缓存")
            if ticket.progress_cb:
                ticket.progress_cb(1.0, "命中渲染缓存")
            self.finished.emit(ticket)
            return True
        return False

    @Slot(object)
    def _on_request(self, ticket: RenderTicket) -> None:
        with self._lock:
            if self._ticket is not None:
                # 单飞策略：旧任务被新任务顶替，立刻回收旧子进程。
                old = self._ticket
                old.killed = True
                old.error = "被新的渲染任务取代"
                if self._process is not None:
                    self._process.kill()
            self._ticket = ticket
            self._stdout_buf = b""
            self._stderr_buf = b""

        if self._cache_hit(ticket):
            with self._lock:
                if self._ticket is ticket:
                    self._ticket = None
            return

        try:
            self._start_process(ticket)
        except Exception as exc:  # noqa: BLE001 - 启动失败必须回传等待方
            log.exception("启动渲染子进程失败：%s", exc)
            ticket.error = f"启动渲染子进程失败：{exc}"
            ticket.done.set()
            self.finished.emit(ticket)
            with self._lock:
                if self._ticket is ticket:
                    self._ticket = None

    def _build_args(self, ticket: RenderTicket) -> list[str]:
        p = ticket.params
        args = [
            "-m",
            RENDER_WORKER_MODULE,
            "--soundfont",
            str(p.get("soundfont") or ""),
            "--sample-rate",
            str(int(p.get("sample_rate") or 44100)),
            "--tail-seconds",
            str(float(p.get("tail_seconds") or 0.0)),
            "--gain",
            str(float(p.get("gain") or 1.0)),
            "--target-peak",
            str(float(p.get("target_peak") or 0.95)),
            "--max-gain",
            str(float(p.get("max_gain") or 64.0)),
            "--target-rms-dbfs",
            str(float(p.get("target_rms_dbfs") or -13.0)),
            "--max-gain-db",
            str(float(p.get("max_gain_db") or 36.0)),
            "--limiter-knee",
            str(float(p.get("limiter_knee") or 0.75)),
            "--limiter-ceiling",
            str(float(p.get("limiter_ceiling") or 0.95)),
            "--silence-floor",
            str(float(p.get("silence_floor") or 1e-3)),
            "--max-polyphony",
            str(int(p.get("max_polyphony") or 96)),
        ]
        if p.get("normalize") is False:
            args.append("--no-normalize")
        if ticket.kind == "batch":
            fd, name = tempfile.mkstemp(prefix="midi_render_", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"entries": p.get("entries", [])}, fh, ensure_ascii=True)
            self._manifest = pathlib.Path(name)
            args += ["--manifest", str(self._manifest)]
        else:
            args += ["--midi", str(p["midi"]), "--out", str(p["out"])]
        return args

    def _start_process(self, ticket: RenderTicket) -> None:
        env = QProcessEnvironment.systemEnvironment()
        parent = _package_parent()
        old_path = env.value("PYTHONPATH", "")
        env.insert("PYTHONPATH", parent + (os.pathsep + old_path if old_path else ""))

        proc = QProcess(self)
        proc.setProgram(render_python())
        proc.setArguments(self._build_args(ticket))
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(lambda: self._read_stdout(proc, ticket))
        proc.readyReadStandardError.connect(lambda: self._read_stderr(proc))
        proc.errorOccurred.connect(
            lambda err, _p=proc, _t=ticket: self._on_error(_p, _t, err)
        )
        proc.finished.connect(
            lambda code, status, _p=proc, _t=ticket: self._on_finished(
                _p, _t, code, status
            )
        )
        with self._lock:
            self._process = proc
        proc.start()
        self.spawned += 1
        log.info(
            "渲染子进程已启动（%s）：%s",
            render_python(),
            ticket.out_paths(),
        )

    # ------------------------------------------------------------------
    def _read_stdout(self, proc: QProcess, ticket: RenderTicket) -> None:
        self._stdout_buf += bytes(proc.readAllStandardOutput())
        while b"\n" in self._stdout_buf:
            line, self._stdout_buf = self._stdout_buf.split(b"\n", 1)
            if not line.strip():
                continue
            try:
                obj = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            kind = obj.get("type")
            if kind == "progress":
                frac = float(obj.get("fraction", 0.0))
                stage = str(obj.get("stage", ""))
                self.progress.emit(ticket, frac, stage)
                if ticket.progress_cb:
                    try:
                        ticket.progress_cb(frac, stage)
                    except Exception:  # noqa: BLE001 - 进度回调不得拖垮子进程
                        log.debug("渲染进度回调异常", exc_info=True)
            elif kind == "item_done":
                ticket.results.append(str(obj.get("out", "")))
            elif kind == "done":
                ticket.result = obj
            elif kind == "error":
                ticket.error = str(obj.get("message", "渲染失败"))

    def _read_stderr(self, proc: QProcess) -> None:
        self._stderr_buf += bytes(proc.readAllStandardError())

    def _on_error(self, proc: QProcess, ticket: RenderTicket, err) -> None:
        # FailedToStart / Crashed 都会走到这里；正常退出不进此分支。
        if ticket.done.is_set():
            return
        if err == QProcess.ProcessError.FailedToStart:
            ticket.error = "渲染子进程启动失败"
            self._finalize(proc, ticket, -1, QProcess.ExitStatus.NormalExit)

    def _on_finished(
        self,
        proc: QProcess,
        ticket: RenderTicket,
        code: int,
        status: QProcess.ExitStatus,
    ) -> None:
        self._read_stdout(proc, ticket)
        self._finalize(proc, ticket, code, status)

    def _finalize(
        self,
        proc: QProcess,
        ticket: RenderTicket,
        code: int,
        status: QProcess.ExitStatus,
    ) -> None:
        stderr = self._stderr_buf.decode("utf-8", "replace").strip()
        if self._manifest is not None:
            try:
                self._manifest.unlink()
            except OSError:
                pass
            self._manifest = None
        with self._lock:
            if self._process is proc:
                self._process = None
            if self._ticket is ticket:
                self._ticket = None

        if ticket.done.is_set():
            self.finished.emit(ticket)
            return
        if ticket.killed:
            ticket.error = ticket.error or "渲染已取消"
        elif ticket.error is None:
            if code != 0 or status != QProcess.ExitStatus.NormalExit:
                detail = stderr.splitlines()[-1] if stderr else f"exit={code}"
                ticket.error = f"渲染子进程异常退出：{detail}"
            elif ticket.result is None:
                ticket.error = "渲染子进程没有返回结果"
        ticket.done.set()
        if ticket.result is not None and not ticket.error:
            key = self._cache_key(ticket)
            if key and ticket.results:
                self._cache[key] = list(ticket.results)
        self.finished.emit(ticket)
