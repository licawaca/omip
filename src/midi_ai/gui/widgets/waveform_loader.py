"""波形加载：在后台线程计算峰值，避免阻塞界面。

每条音轨（原曲 / 各分离音轨）各自独立缓存一份峰值，互不覆盖。
``forget()`` 让该路径的缓存与在飞任务失效：重新分离后音轨文件会被覆盖，
必须 forget 才能拿到新波形，避免旧波形残留。
"""

from __future__ import annotations

import pathlib
import threading

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, Signal

from ...core.audio import waveform_peaks
from ...logging_setup import get_logger

log = get_logger("waveform")


class _Job(QRunnable):
    def __init__(self, path: str, buckets: int, generation: int, callback) -> None:
        super().__init__()
        self.path = path
        self.buckets = buckets
        self.generation = generation
        self.callback = callback

    def run(self) -> None:
        try:
            peaks = waveform_peaks(self.path, buckets=self.buckets)
        except Exception as exc:  # noqa: BLE001 - 波形失败不能拖垮界面
            log.warning("波形计算失败：%s（%s）", self.path, exc)
            peaks = np.zeros((self.buckets, 2), dtype=np.float32)
        try:
            self.callback(self.path, self.generation, peaks)
        except RuntimeError as exc:
            # 加载器已销毁（应用退出/页面重建），放弃本次结果
            log.debug("波形回调放弃：%s（%s）", self.path, exc)


class WaveformLoader(QObject):
    ready = Signal(str, np.ndarray)

    def __init__(self, buckets: int = 800, parent: QObject | None = None):
        super().__init__(parent)
        self.buckets = buckets
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._pool.setThreadPriority(QThread.Priority.LowPriority)
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._loaded: set[str] = set()
        self._peaks: dict[str, np.ndarray] = {}
        self._generation: dict[str, int] = {}
        self._epoch = 0
        # 应用退出 / 页面销毁时在飞任务仍在跑，回调必须能安全放弃
        alive = [True]
        self._alive = alive
        self.destroyed.connect(lambda *_a, a=alive: a.__setitem__(0, False))

    @property
    def _dead(self) -> bool:
        return not self._alive[0]

    def _mark_dead(self, *_args) -> None:
        self._alive[0] = False

    @staticmethod
    def _key(path: str | pathlib.Path) -> str:
        try:
            return str(pathlib.Path(path).resolve())
        except OSError:
            return str(path)

    def load(self, path: str | pathlib.Path) -> None:
        key = self._key(path)
        with self._lock:
            if not self._alive[0] or key in self._in_flight or key in self._loaded:
                return
            gen = self._generation.get(key, 0) + 1
            self._generation[key] = gen
            self._in_flight.add(key)
            token = (self._epoch, gen)
        self._pool.start(_Job(key, self.buckets, token, self._done))

    def _done(self, path: str, generation, peaks: np.ndarray) -> None:
        with self._lock:
            if isinstance(generation, tuple):
                epoch, gen = generation
            else:
                epoch, gen = self._epoch, generation
            if not self._alive[0] or epoch != self._epoch or self._generation.get(path) != gen:
                return
            self._in_flight.discard(path)
            self._loaded.add(path)
            self._peaks[path] = peaks
        try:
            self.ready.emit(path, peaks)
        except RuntimeError:
            log.debug("波形结果丢弃（加载器已销毁）：%s", path)

    def cached(self, path: str | pathlib.Path) -> np.ndarray | None:
        """已算好的峰值（没有则返回 None）。"""
        key = self._key(path)
        with self._lock:
            return self._peaks.get(key)

    def forget(self, path: str | pathlib.Path) -> None:
        """丢弃缓存并使在飞任务失效；下次 ``load()`` 会重新计算。"""
        key = self._key(path)
        with self._lock:
            self._generation[key] = self._generation.get(key, 0) + 1
            self._in_flight.discard(key)
            self._loaded.discard(key)
            self._peaks.pop(key, None)

    def forget_all(self) -> None:
        """释放全部峰值缓存，并让所有在飞任务的结果失效。"""
        with self._lock:
            self._epoch += 1
            for key in set(self._peaks) | set(self._in_flight) | set(self._loaded):
                self._generation[key] = self._generation.get(key, 0) + 1
            self._in_flight.clear()
            self._loaded.clear()
            self._peaks.clear()

    def wait_for_all(self, timeout_ms: int = 5000) -> None:
        self._pool.waitForDone(timeout_ms)
