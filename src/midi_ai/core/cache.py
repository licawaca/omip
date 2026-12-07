"""缓存统计与安全清理（P0-7）。

只清理白名单内的可再生缓存；用户原始音频、导出的 MIDI、SoundFont、
模型权重与正在使用的文件一律不动。
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys
import time
from dataclasses import dataclass, field

from ..config import CACHE_DIR, LOG_DIR, OUTPUT_DIR, user_data_dir
from ..logging_setup import get_logger
from .in_use import is_registered, snapshot as _in_use_snapshot

log = get_logger("cache")


@dataclass(frozen=True)
class CacheCategory:
    key: str
    label: str
    base: str  # "cache" | "logs" | "output"
    patterns: tuple[str, ...]
    description: str = ""


CATEGORIES: tuple[CacheCategory, ...] = (
    CacheCategory(
        "decode", "音频解码缓存", "cache",
        ("**/*.wav", "**/*.f32", "**/*.f32.tmp"),
        "解码后的 PCM 临时文件，可重新解码",
    ),
    CacheCategory(
        "separation", "音轨分离缓存", "output",
        ("stems/**/*",),
        "分离出的分轨 WAV，可重新分离",
    ),
    CacheCategory(
        "dereverb", "去混响预处理缓存", "output",
        ("dereverb/**/*",),
        "去混响干声中间 WAV，可重新生成",
    ),
    CacheCategory(
        "transcription", "转写中间结果", "output",
        ("**/*_raw.mid",),
        "模型原始输出 MIDI，可重新转写",
    ),
    CacheCategory(
        "render", "MIDI 试听 WAV", "output",
        ("**/*_preview*.wav", "**/*.f32.tmp", "**/*.wav.tmp", "**/*.sanitized.mid"),
        "MIDI 软件合成试听音频，可重新渲染",
    ),
    CacheCategory(
        "logs", "日志文件", "logs",
        ("*.log*",),
        "历史日志（当天正在写入的日志会跳过）",
    ),
    CacheCategory(
        "spectrograms", "雷达声学特征缓存", "cache",
        ("spectrograms/**/*.json",),
        "错音/漏音雷达所用的 88 键声学特征缓存，可重新计算",
    ),
    CacheCategory(
        "gguf_checkpoints", "GGUF 断点草稿", "output",
        ("gguf_checkpoints/**/*.partial.json",),
        "暂停 GGUF 转写残留的断点草稿",
    ),
)


@dataclass
class CategoryStat:
    key: str
    label: str
    size: int = 0
    count: int = 0


@dataclass
class CacheReport:
    categories: dict[str, CategoryStat] = field(default_factory=dict)
    items: list[tuple[str, pathlib.Path, int]] = field(default_factory=list)

    @property
    def total_size(self) -> int:
        return sum(stat.size for stat in self.categories.values())

    @property
    def total_count(self) -> int:
        return sum(stat.count for stat in self.categories.values())

    @property
    def cleanable_size(self) -> int:
        return self.total_size

    def category(self, key: str) -> CategoryStat:
        return self.categories.get(key, CategoryStat(key, key))


@dataclass
class CleanReport:
    removed_bytes: int = 0
    removed_count: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    by_category: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failed


def format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def _base_dirs(output_dir: str | pathlib.Path | None = None) -> dict[str, pathlib.Path]:
    out = pathlib.Path(output_dir) if output_dir else pathlib.Path(OUTPUT_DIR)
    return {
        "cache": pathlib.Path(CACHE_DIR),
        "logs": pathlib.Path(LOG_DIR),
        "output": out,
    }


def scan_cache(output_dir: str | pathlib.Path | None = None) -> CacheReport:
    """扫描白名单缓存，返回分类统计与文件清单（不删除任何东西）。"""
    bases = _base_dirs(output_dir)
    report = CacheReport()
    seen: set[pathlib.Path] = set()
    for category in CATEGORIES:
        stat = CategoryStat(category.key, category.label)
        base = bases.get(category.base)
        if base is None or not base.exists():
            report.categories[category.key] = stat
            continue
        for pattern in category.patterns:
            try:
                matches = base.glob(pattern)
            except (OSError, ValueError):
                continue
            for path in matches:
                try:
                    if not path.is_file() or path.is_symlink():
                        continue
                    resolved = path.resolve()
                except OSError:
                    continue
                if resolved in seen:
                    continue
                seen.add(resolved)
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                stat.size += size
                stat.count += 1
                report.items.append((category.key, path, size))
        report.categories[category.key] = stat
    return report


def _norm_resolved(path: str | pathlib.Path) -> str:
    try:
        resolved = str(pathlib.Path(path).resolve())
    except OSError:
        resolved = str(path)
    return os.path.normcase(os.path.normpath(resolved))


def _active_log_files() -> set[str]:
    paths: set[str] = set()
    loggers: list[logging.Logger] = [logging.getLogger()]
    for obj in logging.Logger.manager.loggerDict.values():
        if isinstance(obj, logging.Logger):
            loggers.append(obj)
    for lgr in loggers:
        for h in getattr(lgr, "handlers", ()):
            base = getattr(h, "baseFilename", None)
            if base:
                paths.add(_norm_resolved(base))
    return paths


def _is_in_use(path: pathlib.Path, active_logs: set[str] | None = None) -> bool:
    """检测文件是否正在被当前进程或外部进程占用。"""
    if active_logs is not None and _norm_resolved(path) in active_logs:
        return True
    if sys.platform == "win32":
        try:
            import ctypes  # noqa: PLC0415
            from ctypes import wintypes  # noqa: PLC0415

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileW.argtypes = [
                wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            ]
            k32.CreateFileW.restype = ctypes.c_void_p
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.restype = wintypes.BOOL
            # GENERIC_READ | GENERIC_WRITE, dwShareMode=0 (独占探测), OPEN_EXISTING
            handle = k32.CreateFileW(str(path), 0xC0000000, 0, None, 3, 0x80, None)
            invalid = ctypes.c_void_p(-1).value
            if handle is None or handle == invalid:
                return True
            k32.CloseHandle(handle)
            return False
        except OSError:
            return True
        except Exception:  # noqa: BLE001
            pass
    try:
        fd = os.open(str(path), os.O_RDWR)
    except OSError:
        return True
    try:
        os.close(fd)
    except OSError:
        pass
    return False


def _is_under_any(resolved: str, roots: set[str]) -> bool:
    if resolved in roots:
        return True
    return any(
        resolved.startswith(r.rstrip(os.sep) + os.sep)
        for r in roots
        if r
    )


def _active_session_protected_paths() -> list[pathlib.Path]:
    """从持久化会话文件中读取当前工作台曲目的分轨/MIDI/渲染试听产物路径，防止缓存清理误删。"""
    session_file = user_data_dir() / "session_state.json"
    if not session_file.is_file():
        return []
    try:
        import json  # noqa: PLC0415

        data = json.loads(session_file.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    raw_songs = data.get("songs")
    if not isinstance(raw_songs, list):
        return []
    out: list[pathlib.Path] = []
    for item in raw_songs:
        if not isinstance(item, dict):
            continue
        for key in ("rendered_wav_path", "backing_wav_path", "dereverb_wav_path"):
            val = str(item.get(key) or "").strip()
            if val:
                out.append(pathlib.Path(val))
        by_mode = item.get("rendered_wav_by_mode")
        if isinstance(by_mode, dict):
            for val in by_mode.values():
                sval = str(val or "").strip()
                if sval:
                    out.append(pathlib.Path(sval))
        for key in ("raw_midi_path", "processed_midi_path", "edited_midi_path"):
            val = str(item.get(key) or "").strip()
            if val:
                p = pathlib.Path(val)
                out.append(p)
                out.append(p.with_name(p.name + ".meta.json"))
        for st in item.get("stems") or []:
            if not isinstance(st, dict):
                continue
            sp = str(st.get("path") or "").strip()
            if sp:
                out.append(pathlib.Path(sp))
    return out


def clean_cache(
    output_dir: str | pathlib.Path | None = None,
    categories: list[str] | None = None,
    protected_paths: list[str | pathlib.Path] | None = None,
    min_age_seconds: float = 60.0,
    protect_active_session: bool = True,
) -> CleanReport:
    """按白名单清理缓存。

    ``categories`` 传 ``None`` 表示清理全部分类；传空列表 ``[]`` 不清理任何分类。
    ``protected_paths`` 中的文件（正在播放/当前结果）会被跳过；
    ``protect_active_session=True`` 且操作默认输出目录时还会自动保护 ``session_state.json`` 中记录的活跃工程产物。
    最近 ``min_age_seconds`` 内修改的文件也跳过，避免误删正在写入的缓存。
    """
    report = CleanReport()
    if categories is None:
        wanted: set[str] | None = None
    else:
        wanted = {str(c).strip() for c in categories if str(c).strip()}
        if not wanted:
            return report

    protected = {
        _norm_resolved(p)
        for p in (protected_paths or [])
        if p
    }
    is_default_output = (
        output_dir is None
        or _norm_resolved(output_dir) == _norm_resolved(OUTPUT_DIR)
    )
    if protect_active_session and is_default_output:
        for p in _active_session_protected_paths():
            protected.add(_norm_resolved(p))
    active_logs = _active_log_files()
    now = time.time()

    for key, path, _size in scan_cache(output_dir).items:
        if wanted is not None and key not in wanted:
            continue
        resolved = _norm_resolved(path)
        if _is_under_any(resolved, protected) or is_registered(path):
            report.skipped.append((str(path), "正在使用（in_use 登记）"))
            continue
        try:
            st = path.stat()
            if now - st.st_mtime < min_age_seconds:
                report.skipped.append((str(path), "最近修改"))
                continue
            if _is_in_use(path, active_logs):
                report.skipped.append((str(path), "文件被占用"))
                continue
            size = st.st_size
            path.unlink()
        except PermissionError as exc:
            report.skipped.append((str(path), f"文件被占用（{exc.strerror or 'PermissionError'}）"))
            continue
        except OSError as exc:
            report.failed.append((str(path), f"{type(exc).__name__}: {exc}"))
            continue
        report.removed_bytes += size
        report.removed_count += 1
        report.by_category[key] = report.by_category.get(key, 0) + size

    # 清理后顺手移除空目录（仅限本次清理涉及的白名单目录内）
    _prune_empty_dirs(output_dir, wanted=wanted, protected=protected)
    log.info(
        "缓存清理完成：删除 %d 个文件，释放 %s，失败 %d，跳过 %d（当前 in_use 登记 %d 项）",
        report.removed_count, format_size(report.removed_bytes), len(report.failed),
        len(report.skipped), len(_in_use_snapshot()),
    )
    return report


def _prune_empty_dirs(
    output_dir: str | pathlib.Path | None = None,
    *,
    wanted: set[str] | None = None,
    protected: set[str] | None = None,
) -> None:
    if wanted is not None and not wanted:
        return
    bases = _base_dirs(output_dir)
    roots: list[pathlib.Path] = []
    if wanted is None or "separation" in wanted:
        roots.append(bases["output"] / "stems")
    if wanted is None or "dereverb" in wanted:
        roots.append(bases["output"] / "dereverb")
    if wanted is None or "decode" in wanted:
        roots.append(bases["cache"])
    if wanted is None or "logs" in wanted:
        roots.append(bases["logs"])
    prot = protected or set()
    for base in roots:
        try:
            if not base.exists():
                continue
            dirs = sorted(base.rglob("*"), key=lambda p: len(p.parts), reverse=True)
        except OSError:
            continue
        for dirpath in dirs:
            try:
                if dirpath.is_symlink() or not dirpath.is_dir():
                    continue
                resolved = _norm_resolved(dirpath)
                if _is_under_any(resolved, prot) or is_registered(dirpath):
                    continue
                if not any(dirpath.iterdir()):
                    dirpath.rmdir()
            except OSError:
                pass


def cache_summary(output_dir: str | pathlib.Path | None = None) -> str:
    report = scan_cache(output_dir)
    parts = [f"{stat.label} {format_size(stat.size)}" for stat in report.categories.values()]
    return "；".join(parts) if parts else "无缓存"
