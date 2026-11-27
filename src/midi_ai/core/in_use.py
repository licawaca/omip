"""正在使用的文件登记。

缓存清理（``core.cache.clean_cache``）在删除任何文件前必须查询本登记表。
两类调用方会登记：

- ``gui.player.AudioPlayer``：正在播放的音频（原曲 / 分离音轨 / MIDI 试听）。
- 转写任务：任务独占工作目录与本次任务的输出文件。

这样即使清理逻辑的“最近修改时间”或“文件占用”判断失效，
运行中的任务也不会因为缓存清理丢掉输入文件。
"""

from __future__ import annotations

import os
import pathlib
import threading

_lock = threading.Lock()
_paths: dict[str, int] = {}


def _key(path: str | pathlib.Path) -> str:
    try:
        resolved = str(pathlib.Path(path).resolve())
    except OSError:
        resolved = str(path)
    return os.path.normcase(os.path.normpath(resolved))


def register(path: str | pathlib.Path) -> str:
    """登记一个正在使用的路径（引用计数），返回可用于 ``unregister`` 的键。"""
    key = _key(path)
    with _lock:
        _paths[key] = _paths.get(key, 0) + 1
    return key


def unregister(key: str) -> None:
    """撤销一次登记（传入 ``register`` 返回的键；引用计数归零时移除）。"""
    with _lock:
        cnt = _paths.get(key, 0)
        if cnt <= 1:
            _paths.pop(key, None)
        else:
            _paths[key] = cnt - 1


def unregister_path(path: str | pathlib.Path) -> None:
    unregister(_key(path))


def is_registered(path: str | pathlib.Path) -> bool:
    target = _key(path)
    with _lock:
        if target in _paths:
            return True
        return any(
            target.startswith(reg.rstrip(os.sep) + os.sep)
            for reg in _paths
            if reg
        )


def snapshot() -> list[str]:
    with _lock:
        return sorted(_paths)


def clear() -> None:
    with _lock:
        _paths.clear()
