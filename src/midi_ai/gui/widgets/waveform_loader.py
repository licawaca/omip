"""波形加载：在后台线程计算峰值，避免阻塞界面。

每条音轨（原曲 / 各分离音轨）各自独立缓存一份峰值，互不覆盖。
``forget()`` 让该路径的缓存与在飞任务失效：重新分离后音轨文件会被覆盖，
必须 forget 才能拿到新波形，避免旧波形残留。
"""

from __future__ import annotations

import pathlib

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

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
        self._in_flight: set[str] = set()
        self._loaded: set[str] = set()
        self._peaks: dict[str, np.ndarray] = {}
        self._generation: dict[str, int] = {}
        # 应用退出 / 页面销毁时在飞任务仍在跑，回调必须能安全放弃
        self._dead = False
        self.destroyed.connect(self._mark_dead)

    def _mark_dead(self, *_args) -> None:
        self._dead = True

    @staticmethod
    def _key(path: str | pathlib.Path) -> str:
        try:
            return str(pathlib.Path(path).resolve())
        except OSError:
            return str(path)

    def load(self, path: str | pathlib.Path) -> None:
        key = self._key(path)
        if key in self._in_flight or key in self._loaded:
            return
        self._generation[key] = self._generation.get(key, 0) + 1
        self._in_flight.add(key)
        self._pool.start(_Job(key, self.buckets, self._generation[key], self._done))

    def _done(self, path: str, generation: int, peaks: np.ndarray) -> None:
        self._in_flight.discard(path)
        if self._dead:
            # 加载器已随窗口/页面销毁，结果无处投递
            return
        if self._generation.get(path) != generation:
            # 期间被 forget() 过，结果已过期，直接丢弃
            return
        self._loaded.add(path)
        self._peaks[path] = peaks
        try:
            self.ready.emit(path, peaks)
        except RuntimeError:
            # 竞争窗口：C++ 对象刚被销毁（应用退出）
            log.debug("波形结果丢弃（加载器已销毁）：%s", path)

    def cached(self, path: str | pathlib.Path) -> np.ndarray | None:
        """已算好的峰值（没有则返回 None）。"""
        return self._peaks.get(self._key(path))

    def forget(self, path: str | pathlib.Path) -> None:
        """丢弃缓存并使在飞任务失效；下次 ``load()`` 会重新计算。"""
        key = self._key(path)
        self._generation[key] = self._generation.get(key, 0) + 1
        self._in_flight.discard(key)
        self._loaded.discard(key)
        self._peaks.pop(key, None)

    def forget_all(self) -> None:
        """释放全部峰值缓存，并让所有在飞任务的结果失效。

        重新导入 / 清空工程时调用：numpy 峰值数组是长时间使用后内存增长的主要
        来源之一，必须主动清空而不是等 GC 兜底。
        """
        for key in list(self._peaks):
            self._generation[key] = self._generation.get(key, 0) + 1
        self._in_flight.clear()
        self._loaded.clear()
        self._peaks.clear()

    def wait_for_all(self, timeout_ms: int = 5000) -> None:
        self._pool.waitForDone(timeout_ms)
