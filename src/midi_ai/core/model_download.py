"""模型权重下载：镜像优先 + 多线程分片 + 断点续传 + 原子落盘 + 进度回调。

设计要点：

- **国内镜像优先 + 逐跳代理判断**：``MODEL_DOWNLOAD_SOURCES`` 里国内镜像排在
  官方直链之前；``_open_with_fallback`` 按重定向每一跳的域名独立决定直连或
  系统代理，避免镜像 308/302 跳到海外域名后仍沿用无代理直连而卡死。
- **多线程 Range 分片并发**：大文件（默认 >= 8 MB）且远端支持 ``Range`` 时，
  启用并发分片拉取（默认 6 线程 × 2 MB），通过滑动窗口按序落盘到 ``.part``，
  保证 ``.part`` 始终是连续前缀，100% 兼容断点续传与单线程回退。
- **慢源自动切换**：存在备用镜像时，若当前源持续低于速率下限（默认 150 KB/s），
  保留 ``.part`` 自动切下一个源继续；若所有源均慢或失败，再回退到最快的可用源。
- **临时文件** ``<name>.part``：下载 / 复制全程只写它，全部完成后才
  ``os.replace`` 原子落盘。
- **断点续传**：单次尝试失败（超时 / 断网 / 5xx）不删 ``.part``，而是按
  指数退避重试，并在请求里带 ``Range: bytes=<offset>-`` 从断点继续；
  换下载源（无 SHA256 时）或校验失败时才丢弃残片。
- **校验**：落盘前校验 ``Content-Length`` / ``expected_size`` / safetensors 或
  PyTorch ZIP 结构；源配置了 ``sha256`` 时强制校验，不匹配即删除并报错。
- **永不裸抛**：``download_model`` 把连接 / 写入 / 校验 / 取消 / 未知异常
  统一收敛成 ``ModelDownloadError`` 或 ``ModelDownloadCancelled``。
"""

from __future__ import annotations

import collections
import hashlib
import heapq
import importlib
import os
import pathlib
import shutil
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable

from ..config import (
    MODEL_DOWNLOAD_SOURCES,
    MODEL_WEIGHT_RELATIVE,
    load_hf_token,
    mask_secret,
    model_root_dir,
    safetensors_required_size,
    torch_zip_integrity,
    weight_file_complete,
)
from ..logging_setup import get_logger

log = get_logger("model_download")

Progress = Callable[[float, str], None]
# 单次 socket（连接 / 分块读取）超时：>= 60s，覆盖慢镜像上大文件的静默。
DEFAULT_TIMEOUT = 120
# 首次建立连接时的快速超时（秒），避免坏源干等两分钟导致界面卡住。
_CONNECT_TIMEOUT = 20
_CHUNK = 1 << 16
_MB = 1 << 20
# 每个下载源允许的「无进展」失败次数；每次尝试都从 .part 断点续传。
MAX_ATTEMPTS = 5
# 有进展的中途断流（CDN 提前关连接）不计入失败次数，但总续传段数封顶，防止死循环。
MAX_RESUME_SEGMENTS = 24
# 重试指数退避基数（秒）：1.5 / 3 / 6 / 12 …
RETRY_BASE_DELAY = 1.5
# 并发分片下载参数（大文件且支持 Range 时自动启用，显著突破单连接限速）
PARALLEL_WORKERS = 6
PARALLEL_CHUNK_SIZE = 2 << 20        # 2 MB / 分片
PARALLEL_MIN_SIZE = 8 << 20          # >= 8 MB 启用并发分片
# 单分片超时必须明显短于慢源判定窗口：避免单个连接卡死触发整源切源重下
PARALLEL_CHUNK_TIMEOUT = 12          # 单分片连接/读取超时（秒）
PARALLEL_CHUNK_RETRIES = 4           # 单分片最大重试次数
# 单分片拖尾判定：整体很快但某个 2 MB 分片龟速超过 12s 时单独断开重试该分片
_STRAGGLER_SECONDS = 12.0
_STRAGGLER_MIN_BPS = 64 << 10        # 64 KB/s
_STRAGGLER_FAST_MIRROR_BPS = 512 << 10
# 慢源自动切换参数（仅在仍有未尝试的备用源、且进度 < 85% 时生效）
SLOW_ABORT_BYTES_PER_SEC = 150 << 10  # 150 KB/s
SLOW_GRACE_SECONDS = 25.0             # 收到首批字节后的观察期（秒）
SLOW_WINDOW_SECONDS = 20.0            # 滑动测速窗口（秒）
_SLOW_MAX_PROGRESS_RATIO = 0.85       # 进度 >= 85% 时不再因瞬时抖动弃源重下
_MAX_REDIRECTS = 10
# 明确永久不可用的 HTTP 状态码：立即切下一个镜像源，不再原地退避白等。
_NON_RETRYABLE_HTTP = frozenset({400, 401, 403, 404, 410, 451})
# 国内直连镜像域名：优先绕开失效的系统代理直连，直连失败时再回退系统代理。
_DIRECT_FIRST_HOSTS = (
    "modelscope.cn",
    "hf-mirror.com",
    "hf-cdn.sufy.com",
    "aifasthub.com",
    "gitee.com",
    "mirrors.aliyun.com",
    "127.0.0.1",
    "localhost",
)

_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) omip"


def _build_request_headers(
    extra_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    headers = {"User-Agent": _USER_AGENT}
    if extra_headers:
        headers.update(extra_headers)
    return headers


class ModelDownloadError(RuntimeError):
    """模型下载失败（连接 / 写入 / 校验 / 未知错误）。"""


class ModelDownloadCancelled(ModelDownloadError):
    """用户取消或任务被中止。"""


class _IncompleteDownload(ModelDownloadError):
    """连接提前断开、文件未收全：保留 ``.part``，下次请求按 Range 续传。"""


class _CorruptDownload(ModelDownloadError):
    """下载内容与预期不符（超长 / 文件头损坏）：已丢弃残片，应切换下载源。"""


class _SlowSource(ModelDownloadError):
    """当前下载源持续过慢且仍有备用源：保留 ``.part``，切换到下一个镜像。"""

    def __init__(self, message: str, avg_bps: float = 0.0) -> None:
        super().__init__(message)
        self.avg_bps = avg_bps


class _ParallelUnsupported(ModelDownloadError):
    """远端在分片请求上不支持 Range 206：保留已落盘前缀并退回单流下载。"""


@dataclass
class DownloadOutcome:
    key: str
    path: pathlib.Path
    source: str
    size: int
    sha256: str


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _fmt(num_bytes: int) -> str:
    return f"{num_bytes / _MB:.1f} MB"


def partial_path(dest: os.PathLike | str) -> pathlib.Path:
    """目标文件对应的 ``.part`` 临时文件路径。"""
    dest = pathlib.Path(dest)
    return dest.with_name(dest.name + ".part")


def source_path(dest: os.PathLike | str) -> pathlib.Path:
    """``.part`` 对应的来源标记：记录残片是从哪个 URL 下载的。

    续传前比对来源，避免把 A 源的半截内容拼到 B 源后面造成文件损坏。
    """
    dest = pathlib.Path(dest)
    return dest.with_name(dest.name + ".part.url")


def read_source(dest: os.PathLike | str) -> str:
    """读取残片来源 URL；无标记 / 读不到返回空串。"""
    try:
        return source_path(dest).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _write_source(dest: os.PathLike | str, url: str) -> None:
    try:
        source_path(dest).write_text(url, encoding="utf-8")
    except OSError as exc:  # noqa: BLE001 - 标记写失败不影响下载本身
        log.debug("写入下载来源标记失败：%s", exc)


def discard_part(dest: os.PathLike | str) -> None:
    """删除残缺的 ``.part`` 与来源标记；不存在 / 无权限只记日志，绝不抛出。"""
    for path in (partial_path(dest), source_path(dest)):
        try:
            path.unlink()
            log.debug("已清理下载临时文件：%s", path)
        except FileNotFoundError:
            pass
        except OSError as exc:  # noqa: BLE001 - 清理失败不能盖住真正的下载错误
            log.debug("清理下载临时文件失败 %s：%s", path, exc)


def _check_stop(stop_event: threading.Event | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise ModelDownloadCancelled("下载已取消")


def _sleep_interruptible(seconds: float, stop_event: threading.Event | None) -> None:
    """退避等待；用户在等待期间取消会立刻抛 ``ModelDownloadCancelled``。"""
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        _check_stop(stop_event)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.2, remaining))


def _report(progress: Progress | None, ratio: float, text: str) -> None:
    """进度回调兜底：回调自身抛异常绝不能中断下载。"""
    if progress is None:
        return
    try:
        progress(max(-1.0, min(1.0, ratio)), text)
    except Exception:  # noqa: BLE001 - 进度回调异常不能中断下载
        log.debug("下载进度回调异常", exc_info=True)


def sha256_of(
    path: os.PathLike | str,
    stop_event: threading.Event | None = None,
) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            _check_stop(stop_event)
            digest.update(chunk)
    return digest.hexdigest()


def cleanup_stale_parts(root: os.PathLike | str | None = None) -> int:
    """清理模型目录里所有 ``.part`` 残片，返回删除数量。"""
    base = pathlib.Path(root) if root is not None else model_root_dir()
    removed = 0
    try:
        candidates = list(base.rglob("*.part"))
        candidates.extend(base.rglob("*.part.url"))
    except OSError:
        return 0
    for part in candidates:
        try:
            part.unlink()
            removed += 1
        except OSError:
            continue
    return removed


# ---------------------------------------------------------------------------
# 单文件下载 / 复制
# ---------------------------------------------------------------------------


def _is_real_urlopen() -> bool:
    return getattr(urllib.request.urlopen, "__module__", "") == "urllib.request"


def _url_host(url: str) -> str:
    try:
        return (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:  # noqa: BLE001
        return ""


def _is_direct_first(url: str) -> bool:
    host = _url_host(url)
    return any(host == h or host.endswith("." + h) for h in _DIRECT_FIRST_HOSTS)


def _is_ssl_handshake_failure(exc: BaseException | None) -> bool:
    cur = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLError):
            return True
        if isinstance(cur, urllib.error.URLError) and isinstance(
            cur.reason, (ssl.SSLError, ConnectionRefusedError)
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """拦截自动重定向，让上层按每一跳的目标域名独立决定直连或走系统代理。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ARG002
        return None


def _open_one_hop(
    request: urllib.request.Request,
    url: str,
    timeout: int,
    stop_event: threading.Event | None = None,
):
    """对单跳 URL 按域名决定直连优先或系统代理优先，失败后自动互切。"""
    host = _url_host(url)
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    has_proxy = bool(urllib.request.getproxies()) and not is_loopback
    prefer_direct = _is_direct_first(url)

    def _open_direct():
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirectHandler()
        )
        return opener.open(request, timeout=timeout)

    def _open_default():
        opener = urllib.request.build_opener(_NoRedirectHandler())
        return opener.open(request, timeout=timeout)

    if prefer_direct:
        try:
            return _open_direct()
        except (urllib.error.HTTPError, ModelDownloadCancelled):
            raise
        except Exception as first_exc:
            if not has_proxy:
                raise
            _check_stop(stop_event)
            log.debug("直连 %s 失败，尝试系统代理：%s", host, first_exc)
            return _open_default()

    try:
        return _open_default()
    except (urllib.error.HTTPError, ModelDownloadCancelled):
        raise
    except Exception as first_exc:
        if not has_proxy:
            raise
        _check_stop(stop_event)
        log.debug("代理访问 %s 失败，尝试直连：%s", host, first_exc)
        return _open_direct()


def _open_with_fallback(
    request: urllib.request.Request,
    url: str,
    timeout: int,
    stop_event: threading.Event | None = None,
):
    """打开下载连接：逐跳追踪重定向，每一跳按目标域名独立选择直连/系统代理。

    避免国内镜像（如 hf-mirror.com）返回 308/302 跳到海外域名（huggingface.co /
    us.aws.cdn.hf.co）时，urllib 沿用同一个无代理 opener 导致在海外域名上直连卡死。
    """
    if not _is_real_urlopen():
        return urllib.request.urlopen(request, timeout=timeout)

    current_url = url
    base_headers = {
        k: v for k, v in request.header_items() if k.lower() != "host"
    }
    method = request.get_method()

    for hop in range(_MAX_REDIRECTS + 1):
        _check_stop(stop_event)
        hop_req = urllib.request.Request(
            current_url, headers=dict(base_headers), method=method
        )
        try:
            return _open_one_hop(hop_req, current_url, timeout, stop_event=stop_event)
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                loc = exc.headers.get("Location") if exc.headers else None
                try:
                    exc.close()
                except Exception:  # noqa: BLE001
                    pass
                if loc:
                    if hop >= _MAX_REDIRECTS:
                        raise ModelDownloadError("重定向次数过多") from exc
                    next_url = urllib.parse.urljoin(
                        current_url, loc.strip().replace(" ", "%20")
                    )
                    prev_host = _url_host(current_url)
                    next_host = _url_host(next_url)
                    if next_host != prev_host:
                        log.debug(
                            "下载重定向 %d：%s → %s", exc.code, prev_host, next_host
                        )
                    current_url = next_url
                    continue
            raise

    raise ModelDownloadError("重定向次数过多")


def _set_response_timeout(response, timeout: int) -> None:  # noqa: ANN001
    """把已连通响应的底层 socket 读取超时调整为指定值。"""
    try:
        raw_sock = getattr(getattr(response, "fp", None), "raw", None)
        sock = getattr(raw_sock, "_sock", None)
        if sock is not None and hasattr(sock, "settimeout"):
            sock.settimeout(timeout)
    except Exception:  # noqa: BLE001
        pass


def _close_response_quietly(response) -> None:  # noqa: ANN001
    """安静关闭响应（应在拥有该 response 的工作线程内调用）。"""
    try:
        raw_sock = getattr(getattr(response, "fp", None), "raw", None)
        sock = getattr(raw_sock, "_sock", None)
        if sock is not None and hasattr(sock, "close"):
            sock.close()
    except Exception:  # noqa: BLE001
        pass
    try:
        response.close()
    except Exception:  # noqa: BLE001
        pass


def _abort_response_socket(response) -> None:  # noqa: ANN001
    """跨线程毫秒级中断阻塞读：shutdown + _real_close，绝不跨线程调用 response.close() 死锁 BufferedReader。"""
    try:
        raw_sock = getattr(getattr(response, "fp", None), "raw", None)
        sock = getattr(raw_sock, "_sock", None)
        if sock is None:
            return
        try:
            if hasattr(sock, "shutdown"):
                sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        real_close = getattr(socket.socket, "_real_close", None)
        if callable(real_close):
            real_close(sock)
        elif hasattr(sock, "close"):
            sock.close()
    except Exception:  # noqa: BLE001
        pass


def _replace_with_retry(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Windows 下短暂文件锁（杀软扫描等）时带退避重试的原子替换。"""
    last_err: OSError | None = None
    for i in range(6):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.08 * (i + 1))
    if last_err is not None:
        raise last_err


class _SpeedTracker:
    """线程安全的滑动窗口速率统计器，用于实时速率显示与慢源自动切换。"""

    def __init__(self, max_window: float = 25.0) -> None:
        self._max_window = max(5.0, float(max_window))
        self._lock = threading.Lock()
        self._samples: collections.deque[tuple[float, int]] = collections.deque()
        self.first_byte_at: float | None = None
        self.total_bytes: int = 0

    def add(self, n_bytes: int, now: float | None = None) -> None:
        if n_bytes <= 0:
            return
        ts = time.monotonic() if now is None else now
        with self._lock:
            if self.first_byte_at is None:
                self.first_byte_at = ts
            self.total_bytes += n_bytes
            self._samples.append((ts, n_bytes))
            cutoff = ts - self._max_window
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()

    def overall_bps(self, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else now
        with self._lock:
            if self.first_byte_at is None or self.total_bytes <= 0:
                return 0.0
            return self.total_bytes / max(0.25, ts - self.first_byte_at)

    def recent_bps(self, window: float = 4.0, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else now
        cutoff = ts - window
        with self._lock:
            if self.first_byte_at is None:
                return 0.0
            total = 0
            for sample_ts, n in self._samples:
                if sample_ts >= cutoff:
                    total += n
            elapsed = max(0.25, min(window, ts - self.first_byte_at))
            return total / elapsed

    def is_slow(
        self,
        threshold_bps: float,
        grace_seconds: float,
        window_seconds: float,
        now: float | None = None,
    ) -> tuple[bool, float]:
        if threshold_bps <= 0:
            return False, 0.0
        ts = time.monotonic() if now is None else now
        with self._lock:
            if self.first_byte_at is None or (ts - self.first_byte_at) < grace_seconds:
                return False, 0.0
            cutoff = ts - window_seconds
            total = 0
            for sample_ts, n in self._samples:
                if sample_ts >= cutoff:
                    total += n
            elapsed = max(0.25, min(window_seconds, ts - self.first_byte_at))
            recent = total / elapsed
            overall = (
                self.total_bytes / max(0.25, ts - self.first_byte_at)
                if self.total_bytes > 0
                else 0.0
            )
        # 仅当「近期窗口速度」与「整段平均速度」同时低于阈值才判为慢源，
        # 避免高速源在末尾因单分片短暂抖动被误杀并触发从 0 重下。
        return (recent < threshold_bps and overall < threshold_bps), recent


def _parse_content_range(value: str | None) -> tuple[int | None, int]:
    """从 ``Content-Range: bytes a-b/T`` 解析 ``(起始偏移 a, 文件总长 T)``。"""
    if not value:
        return None, 0
    try:
        spec = value.strip()
        if spec.lower().startswith("bytes "):
            spec = spec[6:].strip()
        span, tail = spec.rsplit("/", 1)
        total = int(tail.strip()) if tail.strip() and tail.strip() != "*" else 0
        start_str = span.split("-", 1)[0].strip()
        start = int(start_str) if start_str and start_str != "*" else None
        return start, total
    except (IndexError, ValueError):
        return None, 0


def _verify_part(
    part: pathlib.Path,
    dest: pathlib.Path,
    done: int,
    total: int,
    expected_size: int | None,
) -> None:
    """落盘前的完整性闸门：未收全 → 保留残片续传；内容不符 → 丢弃并切源。

    以前这里缺失校验：CDN 在 304 MB / 446 MB 处干净地关闭连接时
    ``response.read`` 只会返回 ``b""``，半截文件被直接重命名为正式权重，
    导致加载时报 ``incomplete metadata, file not fully covered``。
    """
    if total > 0 and done < total:
        raise _IncompleteDownload(
            f"连接提前断开（已接收 {_fmt(done)} / {_fmt(total)}）")
    if total > 0 and done > total:
        discard_part(dest)
        raise _CorruptDownload(
            f"接收字节超过声明大小（{done:,} 字节，应为 {total:,} 字节）")
    if expected_size:
        if done < expected_size:
            raise _IncompleteDownload(
                f"文件未收全（已接收 {_fmt(done)} / {_fmt(expected_size)}）")
        if done > expected_size:
            discard_part(dest)
            raise _CorruptDownload(
                f"文件大小异常（{done:,} 字节，应为 {int(expected_size):,} 字节）")
    suffix = dest.suffix.lower()
    if suffix == ".safetensors":
        required = safetensors_required_size(part)
        if required is None:
            discard_part(dest)
            raise _CorruptDownload("下载内容不是有效的 safetensors 权重（文件头损坏）")
        if done < required:
            raise _IncompleteDownload(
                f"权重未收全（已接收 {_fmt(done)} / {_fmt(required)}）")
        if done > required:
            discard_part(dest)
            raise _CorruptDownload("safetensors 权重尾部有多余数据")
    elif suffix in (".pt", ".pth", ".th", ".ckpt"):
        ok_zip, why_zip = torch_zip_integrity(part)
        if not ok_zip:
            if total <= 0 and not expected_size:
                raise _IncompleteDownload(f"{why_zip}，尝试断点续传")
            discard_part(dest)
            raise _CorruptDownload(why_zip)


def _download_parallel(
    origin_url: str,
    cdn_url: str,
    dest: pathlib.Path,
    part: pathlib.Path,
    start_offset: int,
    total: int,
    progress: Progress | None,
    timeout: int,
    stop_event: threading.Event | None,
    speed_tracker: _SpeedTracker,
    slow_abort_speed: float = 0.0,
    slow_grace_seconds: float | None = None,
    workers: int | None = None,
    chunk_size: int | None = None,
    added_counter: list[int] | None = None,
) -> tuple[int, int]:
    """多线程并发拉取 ``[start_offset, total)``，通过滑动窗口按序落盘到 ``.part``。

    关键设计保证：
    - 仅由主线程顺序写盘，``.part`` 任何时刻都是完整的连续前缀，完全兼容断点续传与单流回退；
    - 失败分片进入最小堆优先重试，杜绝队头阻塞导致滑动窗口死锁；
    - 若直连 CDN 签名 URL 在中途过期（401/403/410），单次加锁从原始 URL 重新解析后继续；
    - 取消 / 慢源切换 / 致命错误时主动关闭所有在途响应 socket，立即唤醒阻塞线程。
    """
    grace = SLOW_GRACE_SECONDS if slow_grace_seconds is None else slow_grace_seconds
    eff_workers = PARALLEL_WORKERS if workers is None else workers
    eff_chunk = PARALLEL_CHUNK_SIZE if chunk_size is None else chunk_size

    chunks: list[tuple[int, int]] = []
    pos = start_offset
    while pos < total:
        end = min(pos + eff_chunk - 1, total - 1)
        chunks.append((pos, end))
        pos = end + 1
    if not chunks:
        return start_offset, 0

    n_workers = max(1, min(int(eff_workers), len(chunks)))
    window_size = max(n_workers * 3, n_workers + 2)
    chunk_timeout = min(timeout, PARALLEL_CHUNK_TIMEOUT)

    lock = threading.Lock()
    cond = threading.Condition(lock)
    resolve_lock = threading.Lock()
    abort_event = threading.Event()

    next_assign = 0
    next_write = 0
    ready: dict[int, bytes] = {}
    ready_bytes = 0
    retry_heap: list[int] = []
    retry_counts: dict[int, int] = {}
    in_flight: dict[int, int] = {}
    active_responses: set = set()
    cdn_url_box = [cdn_url]
    abort_exc: BaseException | None = None

    committed_bytes = start_offset
    added_bytes = 0
    max_display_done = start_offset

    def _close_all_active() -> None:
        with lock:
            resps = list(active_responses)
        for resp in resps:
            _abort_response_socket(resp)

    def _refresh_cdn_url(failed_target: str, probe_start: int) -> str:
        with resolve_lock:
            if cdn_url_box[0] != failed_target:
                return cdn_url_box[0]
            probe_req = urllib.request.Request(
                origin_url,
                headers={
                    "User-Agent": _USER_AGENT,
                    "Range": f"bytes={probe_start}-{probe_start}",
                },
            )
            resp = _open_with_fallback(
                probe_req, origin_url, min(timeout, _CONNECT_TIMEOUT), stop_event=abort_event
            )
            try:
                new_url = resp.geturl() if hasattr(resp, "geturl") else origin_url
            finally:
                _close_response_quietly(resp)
            cdn_url_box[0] = new_url
            log.debug("分片下载重新解析 CDN 地址：%s → %s", _url_host(origin_url), _url_host(new_url))
            return new_url

    def _worker() -> None:
        nonlocal next_assign, ready_bytes, abort_exc
        while True:
            with cond:
                while (
                    not abort_event.is_set()
                    and next_write < len(chunks)
                    and not retry_heap
                    and (next_assign >= len(chunks) or (next_assign - next_write) >= window_size)
                ):
                    cond.wait(timeout=0.2)
                if abort_event.is_set() or next_write >= len(chunks):
                    return
                if retry_heap:
                    idx = heapq.heappop(retry_heap)
                else:
                    idx = next_assign
                    next_assign += 1
                in_flight[idx] = 0
                target_url = cdn_url_box[0]

            start, end = chunks[idx]
            expected_len = end - start + 1
            resp = None
            try:
                req = urllib.request.Request(
                    target_url,
                    headers={
                        "User-Agent": _USER_AGENT,
                        "Range": f"bytes={start}-{end}",
                    },
                )
                resp = _open_with_fallback(
                    req, target_url, chunk_timeout, stop_event=abort_event
                )
                _set_response_timeout(resp, chunk_timeout)
                with lock:
                    if abort_event.is_set():
                        return
                    active_responses.add(resp)

                status = getattr(resp, "status", 200)
                if status != 206:
                    raise _ParallelUnsupported(
                        f"服务器返回 HTTP {status}，切回单线程下载"
                    )
                cr_start, cr_total = _parse_content_range(
                    resp.headers.get("Content-Range")
                )
                if cr_total > 0 and cr_total != total:
                    raise _ParallelUnsupported(
                        f"分片总长变化（期望 {total}，实际 {cr_total}），切回单线程下载"
                    )
                if cr_start is not None and cr_start != start:
                    raise _ParallelUnsupported(
                        f"分片起始偏移不符（期望 {start}，实际 {cr_start}），切回单线程下载"
                    )

                buf = bytearray()
                read_fn = getattr(resp, "read1", resp.read)
                chunk_t0 = time.monotonic()
                while True:
                    if abort_event.is_set() or (stop_event is not None and stop_event.is_set()):
                        abort_event.set()
                        return
                    piece = read_fn(_CHUNK)
                    if not piece:
                        break
                    if abort_event.is_set() or (stop_event is not None and stop_event.is_set()):
                        abort_event.set()
                        return
                    buf.extend(piece)
                    if len(buf) > expected_len:
                        raise _ParallelUnsupported(
                            f"分片 #{idx} 长度超出预期（>{expected_len}），切回单线程下载"
                        )
                    n = len(piece)
                    now_piece = time.monotonic()
                    with lock:
                        in_flight[idx] = len(buf)
                        speed_tracker.add(n, now_piece)
                        overall_now = speed_tracker.overall_bps(now_piece)
                        used_retries = retry_counts.get(idx, 0)
                    chunk_elapsed = now_piece - chunk_t0
                    if (
                        chunk_elapsed >= _STRAGGLER_SECONDS
                        and len(buf) < expected_len
                        and (len(buf) / chunk_elapsed) < _STRAGGLER_MIN_BPS
                        and overall_now >= _STRAGGLER_FAST_MIRROR_BPS
                        and used_retries < PARALLEL_CHUNK_RETRIES
                    ):
                        raise _IncompleteDownload(
                            f"分片 #{idx} 拖尾过慢（{len(buf) / chunk_elapsed / 1024:.0f} KB/s），重连重试"
                        )

                if abort_event.is_set():
                    return
                if len(buf) != expected_len:
                    raise _IncompleteDownload(
                        f"分片 #{idx} 连接提前断开（{len(buf)}/{expected_len} 字节）"
                    )

                with cond:
                    in_flight.pop(idx, None)
                    ready[idx] = bytes(buf)
                    ready_bytes += len(buf)
                    cond.notify_all()
            except BaseException as exc:  # noqa: BLE001
                with cond:
                    in_flight.pop(idx, None)
                if abort_event.is_set() or isinstance(exc, ModelDownloadCancelled):
                    return
                if isinstance(exc, _ParallelUnsupported):
                    with cond:
                        if abort_exc is None:
                            abort_exc = exc
                        abort_event.set()
                        cond.notify_all()
                    return
                if isinstance(exc, urllib.error.HTTPError):
                    if exc.code in (401, 403, 410) and target_url != origin_url:
                        try:
                            _refresh_cdn_url(target_url, start)
                        except urllib.error.HTTPError as r_exc:
                            if r_exc.code in _NON_RETRYABLE_HTTP:
                                err = ModelDownloadError(f"HTTP {r_exc.code}：{r_exc.reason}")
                                err.__cause__ = r_exc
                                with cond:
                                    if abort_exc is None:
                                        abort_exc = err
                                    abort_event.set()
                                    cond.notify_all()
                                return
                        except Exception as r_exc:  # noqa: BLE001
                            log.debug("重新解析 CDN 地址失败：%s", r_exc)
                    elif exc.code in _NON_RETRYABLE_HTTP:
                        err = ModelDownloadError(f"HTTP {exc.code}：{exc.reason}")
                        err.__cause__ = exc
                        with cond:
                            if abort_exc is None:
                                abort_exc = err
                            abort_event.set()
                            cond.notify_all()
                        return

                with cond:
                    retry_counts[idx] = retry_counts.get(idx, 0) + 1
                    cnt = retry_counts[idx]
                if cnt <= PARALLEL_CHUNK_RETRIES:
                    log.debug(
                        "分片 #%d 第 %d/%d 次重试：%s",
                        idx, cnt, PARALLEL_CHUNK_RETRIES, exc,
                    )
                    delay = min(0.4 * cnt, 2.0)
                    if abort_event.wait(delay):
                        return
                    with cond:
                        heapq.heappush(retry_heap, idx)
                        cond.notify_all()
                else:
                    with cond:
                        if abort_exc is None:
                            abort_exc = ModelDownloadError(
                                f"分片 #{idx} 连续失败（{PARALLEL_CHUNK_RETRIES} 次）：{exc}"
                            )
                        abort_event.set()
                        cond.notify_all()
                    return
            finally:
                if resp is not None:
                    with lock:
                        active_responses.discard(resp)
                    _close_response_quietly(resp)

    log.info(
        "启用多线程分片下载：%s（%d 线程 × %s，待下 %s）",
        _url_host(cdn_url) or _url_host(origin_url),
        n_workers,
        _fmt(eff_chunk),
        _fmt(total - start_offset),
    )

    threads = [
        threading.Thread(
            target=_worker, name=f"model-dl-{i + 1}", daemon=True
        )
        for i in range(n_workers)
    ]
    for t in threads:
        t.start()

    last_ui = 0.0
    try:
        with part.open("ab" if start_offset > 0 else "wb") as fh:
            while True:
                if stop_event is not None and stop_event.is_set():
                    abort_event.set()
                    _close_all_active()
                    with cond:
                        cond.notify_all()
                    raise ModelDownloadCancelled("下载已取消")

                to_write: list[bytes] = []
                with cond:
                    while next_write in ready:
                        block = ready.pop(next_write)
                        ready_bytes -= len(block)
                        to_write.append(block)
                        next_write += 1
                    if to_write:
                        cond.notify_all()
                    cur_exc = abort_exc
                    done_all = next_write >= len(chunks)
                    cur_ready_bytes = ready_bytes
                    in_flight_sum = sum(in_flight.values())
                    if not to_write and not done_all and cur_exc is None:
                        cond.wait(timeout=0.12)

                for block in to_write:
                    fh.write(block)
                    committed_bytes += len(block)
                    added_bytes += len(block)
                    if added_counter is not None:
                        added_counter[0] += len(block)

                now = time.monotonic()
                if (now - last_ui) >= 0.15 or done_all:
                    last_ui = now
                    with lock:
                        speed_bps = speed_tracker.recent_bps(4.0, now)
                        first_at = speed_tracker.first_byte_at
                    cap_bytes = total if done_all else max(0, total - 1)
                    raw_display = min(
                        cap_bytes, committed_bytes + cur_ready_bytes + in_flight_sum
                    )
                    max_display_done = max(max_display_done, raw_display)
                    elapsed = (now - first_at) if first_at is not None else 0.0
                    speed_mb = speed_bps / _MB
                    speed_txt = f" · {speed_mb:.1f} MB/s" if elapsed >= 0.3 else ""
                    ratio_now = 1.0 if done_all else min(max_display_done / total, 0.99)
                    _report(
                        progress,
                        ratio_now,
                        f"{_fmt(max_display_done)} / {_fmt(total)}{speed_txt}",
                    )

                if done_all:
                    break

                if cur_exc is not None:
                    abort_event.set()
                    _close_all_active()
                    with cond:
                        cond.notify_all()
                    raise cur_exc

                if slow_abort_speed > 0 and committed_bytes < int(total * _SLOW_MAX_PROGRESS_RATIO):
                    if stop_event is not None and stop_event.is_set():
                        abort_event.set()
                        _close_all_active()
                        with cond:
                            cond.notify_all()
                        raise ModelDownloadCancelled("下载已取消")
                    with lock:
                        is_slow, avg_bps = speed_tracker.is_slow(
                            slow_abort_speed, grace, SLOW_WINDOW_SECONDS, now
                        )
                    if is_slow:
                        abort_event.set()
                        _close_all_active()
                        with cond:
                            cond.notify_all()
                        raise _SlowSource(
                            f"下载速度过慢（{avg_bps / 1024:.0f} KB/s < "
                            f"{slow_abort_speed / 1024:.0f} KB/s）",
                            avg_bps=avg_bps,
                        )
    finally:
        abort_event.set()
        _close_all_active()
        with cond:
            cond.notify_all()
        total_wait = 0.5 if (stop_event is not None and stop_event.is_set()) else 1.5
        deadline = time.monotonic() + total_wait
        for t in threads:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            t.join(timeout=rem)

    return committed_bytes, added_bytes


def download_url(
    url: str,
    dest: os.PathLike | str,
    progress: Progress | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    expected_sha256: str | None = None,
    stop_event: threading.Event | None = None,
    attempts: int = MAX_ATTEMPTS,
    expected_size: int | None = None,
    slow_abort_speed: float = 0.0,
    slow_grace_seconds: float | None = None,
    extra_headers: dict[str, str] | None = None,
) -> DownloadOutcome:
    """从 URL 下载到 ``dest``，写 ``.part`` 临时文件，完成后原子重命名。

    大文件且远端支持 ``Range`` 时自动启用多线程分片并发（按序滑动窗口写盘，
    保证 ``.part`` 始终为连续前缀）；不支持 ``Range`` 或小文件自动退回单流下载。
    单次尝试失败（连接超时 / 分块读取超时 / 断网 / 写入失败 / 连接提前断开）
    不会删除 ``.part``：按指数退避重试，并用 ``Range: bytes=<offset>-`` 从断点
    续传。``attempts`` 只统计「没有任何进展」的失败；中途断流但已有新数据
    写入时立即续传、不消耗失败次数（总段数以 ``MAX_RESUME_SEGMENTS`` 封顶）。
    落盘前强制校验 ``Content-Length`` / ``expected_size`` / safetensors 文件头，
    半截文件绝不会被重命名成正式权重。
    """
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = partial_path(dest)
    attempts = max(1, int(attempts))
    host = _url_host(url) or "下载源"
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    last_error: Exception | None = None
    failures = 0
    iterations = 0
    max_iterations = attempts + MAX_RESUME_SEGMENTS
    finished = False
    force_single_stream = False
    grace = SLOW_GRACE_SECONDS if slow_grace_seconds is None else slow_grace_seconds
    tracker = _SpeedTracker(max_window=max(SLOW_WINDOW_SECONDS + 5.0, 20.0))

    while failures < attempts and iterations < max_iterations:
        iterations += 1
        attempt = failures + 1
        # 进入循环即可能已被取消（例如 UI 先点了取消）：此时也要清掉残片。
        if stop_event is not None and stop_event.is_set():
            discard_part(dest)
            raise ModelDownloadCancelled("下载已取消")
        _check_stop(stop_event)
        # 断点续传起点：
        # - 同源残片 / 无来源标记（旧版半截回收）/ 配有 expected_sha256（各镜像同文件）：允许直接 Range 续传；
        # - 无 SHA256 且换了新源：本次不带 Range（从头下），但绝不在新源连接成功前删除旧 .part，
        #   防止切换备用源也失败（例如临时断网/代理断开）时把几百 MB 的已下载进度白白清空。
        offset = 0
        try:
            offset = part.stat().st_size if part.is_file() else 0
        except OSError:
            offset = 0
        previous = read_source(dest)
        can_resume = bool(offset) and (
            not previous or previous == url or bool(expected_sha256)
        )
        req_offset = offset if can_resume else 0

        session_bytes = 0
        parallel_added = [0]
        got_body = False
        allow_parallel = (
            PARALLEL_WORKERS > 1
            and _is_real_urlopen()
            and not force_single_stream
            and (
                (expected_size is not None and expected_size >= PARALLEL_MIN_SIZE)
                or (expected_size is None and not is_loopback)
            )
        )
        try:
            # 超长残片直接清理重下，避免构造 bytes=500-400 的倒置 Range
            if expected_size and req_offset > int(expected_size):
                discard_part(dest)
                req_offset = 0
                try:
                    if part.exists():
                        req_offset = part.stat().st_size
                except OSError:
                    req_offset = 0
            # 残片其实已经完整（上次收完但校验前被打断）：先验 SHA256 再原子落盘
            if req_offset and expected_size and req_offset == expected_size:
                _verify_part(part, dest, req_offset, expected_size, expected_size)
                digest = sha256_of(part, stop_event=stop_event)
                if expected_sha256 and digest.lower() != expected_sha256.lower():
                    discard_part(dest)
                    raise ModelDownloadError(
                        f"SHA256 校验失败（期望 {expected_sha256[:12]}…，实际 {digest[:12]}…）"
                    )
                _replace_with_retry(part, dest)
                final_digest = digest
                finished = True
                break

            headers = _build_request_headers(extra_headers)
            if allow_parallel:
                first_end = req_offset + PARALLEL_CHUNK_SIZE - 1
                if expected_size and first_end >= expected_size:
                    first_end = expected_size - 1
                headers["Range"] = f"bytes={req_offset}-{first_end}"
            elif req_offset:
                headers["Range"] = f"bytes={req_offset}-"

            if iterations == 1:
                _report(progress, -1.0, f"连接 {host}…")
            elif req_offset:
                _report(progress, -1.0, f"{host} 断点续传（已下载 {_fmt(req_offset)}）…")
            else:
                _report(progress, -1.0, f"{host} 重试 {attempt}/{attempts}…")

            connect_timeout = min(timeout, _CONNECT_TIMEOUT) if req_offset == 0 else timeout
            request = urllib.request.Request(url, headers=headers)
            try:
                response = _open_with_fallback(
                    request, url, connect_timeout, stop_event=stop_event
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and req_offset == 0 and allow_parallel:
                    # 某些服务对小文件的有界 Range 返回 416：立刻切回无 Range 单流，不计失败
                    force_single_stream = True
                    continue
                if exc.code == 416 and req_offset:
                    cr_416 = exc.headers.get("Content-Range") if exc.headers else None
                    _s416, total_416 = _parse_content_range(cr_416)
                    if total_416 > 0 and req_offset == total_416:
                        _verify_part(part, dest, req_offset, total_416, expected_size)
                        digest = sha256_of(part, stop_event=stop_event)
                        if expected_sha256 and digest.lower() != expected_sha256.lower():
                            discard_part(dest)
                            raise ModelDownloadError(
                                f"SHA256 校验失败（期望 {expected_sha256[:12]}…，实际 {digest[:12]}…）"
                            )
                        _replace_with_retry(part, dest)
                        final_digest = digest
                        finished = True
                        break
                    if previous and previous != url:
                        # 跨镜像续传收到 416：不破坏原镜像残片，直接切下一个镜像
                        raise _CorruptDownload("备用镜像不支持从当前偏移续传") from exc
                    # 同源续传起点越界：残片与远端不匹配，丢弃后从头下载。
                    discard_part(dest)
                    raise ModelDownloadError("续传位置无效，将从头重新下载") from exc
                err = ModelDownloadError(f"HTTP {exc.code}：{exc.reason}")
                if exc.code in _NON_RETRYABLE_HTTP:
                    # 404 / 403 等明确源不可用：立刻切下一个镜像，不浪费退避重试
                    log.warning("下载源不可用（HTTP %d），立即切源：%s", exc.code, url)
                raise err from exc
            except ModelDownloadCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ModelDownloadError(f"连接失败：{exc}") from exc

            # 单流使用 2s 短 socket 超时轮询，以便取消信号至多 2s 内立即响应
            poll_slice = min(float(timeout), 2.0) if stop_event is not None else float(timeout)
            _set_response_timeout(response, int(max(1, round(poll_slice))))

            def _read_with_cancel(resp_obj, read_fn_inner):  # noqa: ANN001
                elapsed_wait = 0.0
                while True:
                    _check_stop(stop_event)
                    try:
                        return read_fn_inner(_CHUNK)
                    except (TimeoutError, socket.timeout) as t_exc:
                        elapsed_wait += poll_slice
                        _check_stop(stop_event)
                        if elapsed_wait >= float(timeout):
                            raise t_exc

            final_url = response.geturl() if hasattr(response, "geturl") else url
            is_bounded_206 = False
            with response:
                status = getattr(response, "status", 200)
                try:
                    length = int(response.headers.get("Content-Length") or 0)
                except (TypeError, ValueError):
                    length = 0
                cr_start, cr_total = _parse_content_range(
                    response.headers.get("Content-Range"))
                if allow_parallel and status == 206 and cr_total <= 0:
                    force_single_stream = True
                    continue
                is_bounded_206 = (
                    allow_parallel
                    and status == 206
                    and cr_total > 0
                    and (cr_start is None or cr_start == req_offset)
                )

                if is_bounded_206:
                    if expected_size and cr_total != int(expected_size):
                        if req_offset == 0:
                            discard_part(dest)
                        raise _CorruptDownload(
                            f"远端文件大小异常（{cr_total:,} 字节，应为 {int(expected_size):,} 字节）"
                        )
                    mode = "ab" if req_offset else "wb"
                    done = req_offset
                    total = cr_total
                    _write_source(dest, url)
                    last_ui = 0.0
                    read_fn = getattr(response, "read1", response.read)
                    with part.open(mode) as fh:
                        while True:
                            _check_stop(stop_event)
                            chunk = _read_with_cancel(response, read_fn)
                            if not chunk:
                                break
                            got_body = True
                            fh.write(chunk)
                            n_bytes = len(chunk)
                            done += n_bytes
                            session_bytes += n_bytes
                            tracker.add(n_bytes)
                            now = time.monotonic()
                            if (now - last_ui) >= 0.15 or done >= total:
                                last_ui = now
                                elapsed = (
                                    now - tracker.first_byte_at
                                    if tracker.first_byte_at is not None
                                    else 0.0
                                )
                                speed_mb = tracker.recent_bps(4.0, now) / _MB
                                speed_txt = f" · {speed_mb:.1f} MB/s" if elapsed >= 0.3 else ""
                                _report(
                                    progress,
                                    min(done / total, 0.99),
                                    f"{_fmt(done)} / {_fmt(total)}{speed_txt}",
                                )
                else:
                    if (
                        req_offset
                        and status == 206
                        and (cr_start is None or cr_start == req_offset)
                    ):
                        mode = "ab"
                        done = req_offset
                        total = cr_total or (req_offset + length if length else 0)
                    elif req_offset and status == 206 and cr_start is not None and cr_start != req_offset and cr_start != 0:
                        raise _CorruptDownload(
                            f"分片起始偏移不匹配（期望 {req_offset}，实际 {cr_start}）"
                        )
                    else:
                        if expected_size and length and length != int(expected_size):
                            if req_offset == 0:
                                discard_part(dest)
                            raise _CorruptDownload(
                                f"远端文件大小异常（{length:,} 字节，应为 {int(expected_size):,} 字节）"
                            )
                        # 不支持续传或从 0 全量重下：此时已核对大小并保护好已有续传断点
                        mode = "wb"
                        done = 0
                        total = length
                    _write_source(dest, url)
                    if not total and expected_size:
                        total = int(expected_size)
                    if total <= 0:
                        _report(progress, -1.0, f"已下载 {_fmt(done)}")
                    t_start = time.monotonic()
                    last_ui = 0.0
                    read_fn = getattr(response, "read1", response.read)
                    with part.open(mode) as fh:
                        while True:
                            _check_stop(stop_event)
                            chunk = _read_with_cancel(response, read_fn)
                            if not chunk:
                                break
                            got_body = True
                            fh.write(chunk)
                            n_bytes = len(chunk)
                            done += n_bytes
                            session_bytes += n_bytes
                            tracker.add(n_bytes)
                            now = time.monotonic()
                            if (now - last_ui) >= 0.15 or (total and done >= total):
                                last_ui = now
                                elapsed = max(0.05, now - t_start)
                                speed_mb = (
                                    tracker.recent_bps(4.0, now) / _MB
                                    if tracker.first_byte_at is not None
                                    else (session_bytes / _MB) / elapsed
                                )
                                speed_txt = f" · {speed_mb:.1f} MB/s" if elapsed >= 0.3 else ""
                                if total:
                                    _report(
                                        progress,
                                        min(done / total, 0.99),
                                        f"{_fmt(done)} / {_fmt(total)}{speed_txt}",
                                    )
                                else:
                                    _report(progress, -1.0, f"已下载 {_fmt(done)}{speed_txt}")
                            if slow_abort_speed > 0 and (
                                not total or done < int(total * _SLOW_MAX_PROGRESS_RATIO)
                            ):
                                is_slow, avg_bps = tracker.is_slow(
                                    slow_abort_speed,
                                    grace,
                                    SLOW_WINDOW_SECONDS,
                                    now,
                                )
                                if is_slow:
                                    raise _SlowSource(
                                        f"下载速度过慢（{avg_bps / 1024:.0f} KB/s < "
                                        f"{slow_abort_speed / 1024:.0f} KB/s）",
                                        avg_bps=avg_bps,
                                    )

            if is_bounded_206 and done < total:
                if session_bytes == 0:
                    raise _IncompleteDownload("首分片连接提前断开（未收到数据）")
                use_workers = (
                    PARALLEL_WORKERS
                    if (total >= PARALLEL_MIN_SIZE and (total - done) >= PARALLEL_CHUNK_SIZE)
                    else 1
                )
                done, added = _download_parallel(
                    origin_url=url,
                    cdn_url=final_url,
                    dest=dest,
                    part=part,
                    start_offset=done,
                    total=total,
                    progress=progress,
                    timeout=timeout,
                    stop_event=stop_event,
                    speed_tracker=tracker,
                    slow_abort_speed=slow_abort_speed,
                    slow_grace_seconds=grace,
                    workers=use_workers,
                    chunk_size=PARALLEL_CHUNK_SIZE,
                    added_counter=parallel_added,
                )
                session_bytes += added
                parallel_added[0] = 0

            _verify_part(part, dest, done, total, expected_size)
            if expected_sha256:
                _report(progress, 0.999, "校验文件完整性…")
            final_digest = sha256_of(part, stop_event=stop_event)
            if expected_sha256 and final_digest.lower() != expected_sha256.lower():
                discard_part(dest)
                raise ModelDownloadError(
                    f"SHA256 校验失败（期望 {expected_sha256[:12]}…，实际 {final_digest[:12]}…）"
                )
            _replace_with_retry(part, dest)
            finished = True
            break
        except ModelDownloadCancelled:
            discard_part(dest)
            raise
        except _SlowSource:
            # 保留 .part 供备用镜像续传，由上层切换下一个源
            raise
        except _ParallelUnsupported as exc:
            # 远端不支持并发分片：保留已写入的连续前缀，切回单流继续下载
            force_single_stream = True
            log.info("切换回单线程下载：%s（%s）", url, exc)
            continue
        except _CorruptDownload as exc:
            # 内容与预期不符：换下一个镜像源（注意跨镜像 416 不删原残片）。
            last_error = exc
            log.warning("下载 %s 校验失败，切换下载源：%s", url, exc)
            break
        except BaseException as exc:  # noqa: BLE001 - 保留 .part 供下次续传
            if stop_event is not None and stop_event.is_set():
                discard_part(dest)
                raise ModelDownloadCancelled("下载已取消") from exc
            last_error = exc
            delta_written = session_bytes + parallel_added[0]
            progressed = delta_written > 0
            if not progressed:
                failures += 1
            log.warning(
                "下载 %s 第 %d 段失败（无进展失败 %d/%d，本段 %s）：%s",
                url, iterations, failures, attempts, _fmt(delta_written), exc)
            # 永久 HTTP 错误（404/403 等）直接跳出，让上层切下一个镜像源
            cause = exc.__cause__
            if (
                isinstance(cause, urllib.error.HTTPError)
                and cause.code in _NON_RETRYABLE_HTTP
            ):
                break
            # TLS 握手即断链（本段 0 字节未下到）：最多快速重试 1 次后立刻切源，不再死等 1 分钟
            if not got_body and _is_ssl_handshake_failure(exc):
                if failures >= 2:
                    log.warning("下载源 TLS 握手持续失败，立即切源：%s", url)
                    break
                _sleep_interruptible(0.8, stop_event)
                continue
            if progressed:
                # 有进展的中途断流：短暂停顿后立即按 Range 续传。
                _sleep_interruptible(0.5, stop_event)
            elif failures < attempts:
                _sleep_interruptible(
                    RETRY_BASE_DELAY * (2 ** (failures - 1)), stop_event)
            continue

    if not finished:
        if last_error is None:
            last_error = ModelDownloadError("下载未完成：续传次数已用尽")
        raise last_error

    # 落盘成功，来源标记不再需要（残片已不存在）。
    try:
        source_path(dest).unlink()
    except OSError:
        pass

    _report(progress, 1.0, dest.name)
    return DownloadOutcome(
        key="", path=dest, source=f"url:{url}",
        size=dest.stat().st_size, sha256=final_digest)


def copy_from_package(
    package: tuple[str, str],
    dest: os.PathLike | str,
    progress: Progress | None = None,
    stop_event: threading.Event | None = None,
) -> DownloadOutcome:
    """从已安装 Python 包内复制权重（transkun / basic-pitch 内置权重兜底）。"""
    module_name, relative = package
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        raise ModelDownloadError(f"无法导入 {module_name}：{exc}") from exc
    src = pathlib.Path(module.__file__).resolve().parent / relative
    if not src.is_file() or src.stat().st_size == 0:
        raise ModelDownloadError(f"包内权重不存在或为空：{src}")

    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = partial_path(dest)
    total = src.stat().st_size
    copied = 0
    try:
        with src.open("rb") as reader, part.open("wb") as writer:
            while True:
                _check_stop(stop_event)
                chunk = reader.read(_CHUNK)
                if not chunk:
                    break
                writer.write(chunk)
                copied += len(chunk)
                _report(
                    progress,
                    (copied / total) if total else 1.0,
                    f"{_fmt(copied)} / {_fmt(total)}",
                )
        os.replace(part, dest)
    except BaseException:
        discard_part(dest)
        raise

    _report(progress, 1.0, dest.name)
    return DownloadOutcome(
        key="", path=dest, source=f"package:{src}",
        size=dest.stat().st_size, sha256=sha256_of(dest))


# ---------------------------------------------------------------------------
# 对外主入口
# ---------------------------------------------------------------------------


def _target_complete(dest: pathlib.Path, expected_size: int | None) -> tuple[bool, str]:
    """已落盘的目标文件是否完整可用（存在 / 大小 / safetensors 文件头）。"""
    ok, reason = weight_file_complete(dest)
    if not ok:
        return False, reason
    if expected_size:
        try:
            size = dest.stat().st_size
        except OSError as exc:
            return False, f"无法读取：{exc}"
        if size != int(expected_size):
            return False, f"大小不符（{_fmt(size)} / {_fmt(int(expected_size))}）"
    return True, ""


def _salvage_incomplete_target(
    dest: pathlib.Path,
    expected_size: int | None,
    reason: str,
) -> None:
    """处理旧版本留下的「半截正式文件」：能续传就转成 ``.part``，否则删除。

    旧版下载器在连接提前断开时会把半截文件直接改名为正式权重。这里把它
    回收为 ``.part``（不写来源标记，任一镜像都可续传，最终由大小 / SHA256
    把关），用户重新点击「下载模型」时只需补齐剩余部分。
    """
    part = partial_path(dest)
    try:
        size = dest.stat().st_size
    except OSError:
        return
    target = int(expected_size) if expected_size else 0
    if dest.suffix.lower() == ".safetensors":
        required = safetensors_required_size(dest)
        if required is not None and (not target or required == target):
            target = required
        elif required is None:
            target = 0  # 文件头都坏了，无法续传
    resumable = 0 < size < target if target else False
    log.warning("检测到不完整的模型文件 %s：%s（%s）", dest, reason,
                "转为断点续传残片" if resumable else "删除后重新下载")
    try:
        if resumable:
            part_size = part.stat().st_size if part.is_file() else -1
            if part_size >= size:
                dest.unlink()
            else:
                try:
                    source_path(dest).unlink()
                except OSError:
                    pass
                os.replace(dest, part)
        else:
            dest.unlink()
    except OSError as exc:  # noqa: BLE001
        log.warning("处理不完整模型文件失败 %s：%s", dest, exc)


def _download_single_target(
    dest: pathlib.Path,
    urls: list[str],
    expected_sha256: str | None,
    package: tuple[str, str] | None,
    progress: Progress | None,
    timeout: int,
    stop_event: threading.Event | None,
    expected_size: int | None = None,
    extra_headers: dict[str, str] | None = None,
) -> DownloadOutcome:
    """下载或复制单个目标文件：优先续传已有 .part 来源，再按镜像顺序兜底。"""
    if dest.is_file():
        ok, reason = _target_complete(dest, expected_size)
        if ok:
            digest = sha256_of(dest, stop_event=stop_event)
            if expected_sha256 and digest.lower() != expected_sha256.lower():
                log.warning("已存在模型文件 %s SHA256 不匹配，重新下载", dest)
                try:
                    dest.unlink()
                except OSError:
                    pass
            else:
                _report(progress, 1.0, dest.name)
                return DownloadOutcome(
                    key="", path=dest, source="cached",
                    size=dest.stat().st_size, sha256=digest)
        else:
            _salvage_incomplete_target(dest, expected_size, reason)

    errors: list[str] = []
    outcome: DownloadOutcome | None = None
    ordered_urls = list(urls)
    marker = read_source(dest)
    # 无 SHA256 时优先续传同一来源，避免换源覆写已有残片；
    # 有 SHA256 时各镜像文件字节完全一致，保持国内高速镜像优先并直接跨镜像续传。
    if not expected_sha256 and marker in ordered_urls:
        ordered_urls.remove(marker)
        ordered_urls.insert(0, marker)

    slow_candidates: list[tuple[float, str]] = []
    for idx, url in enumerate(ordered_urls):
        has_more = (idx < len(ordered_urls) - 1) or bool(slow_candidates)
        slow_limit = (
            SLOW_ABORT_BYTES_PER_SEC
            if (has_more and _is_real_urlopen() and SLOW_ABORT_BYTES_PER_SEC > 0)
            else 0.0
        )
        if idx > 0:
            _report(progress, -1.0, f"切换备用源 ({idx + 1}/{len(ordered_urls)})…")
        try:
            outcome = download_url(
                url, dest, progress, timeout, expected_sha256,
                stop_event=stop_event, expected_size=expected_size,
                slow_abort_speed=slow_limit,
                extra_headers=extra_headers,
            )
            break
        except ModelDownloadCancelled:
            raise
        except _SlowSource as exc:
            _check_stop(stop_event)
            slow_candidates.append((exc.avg_bps, url))
            errors.append(mask_secret(f"{url} → {exc}"))
            log.warning("下载源过慢，保留断点切换备用源：%s（%s）", url, mask_secret(str(exc)))
        except Exception as exc:  # noqa: BLE001
            errors.append(mask_secret(f"{url} → {exc}"))
            log.warning("模型下载失败：%s", mask_secret(str(exc)))

    # 若其余备用源全部不可用，但此前有可连通只是偏慢的源：按最快顺序回退并关闭慢速中断
    if outcome is None and slow_candidates:
        slow_candidates.sort(key=lambda item: item[0], reverse=True)
        for avg_bps, url in slow_candidates:
            _check_stop(stop_event)
            host = _url_host(url) or "备用源"
            _report(
                progress,
                -1.0,
                f"回退至可用源 {host}（{avg_bps / 1024:.0f} KB/s）…",
            )
            try:
                outcome = download_url(
                    url, dest, progress, timeout, expected_sha256,
                    stop_event=stop_event, expected_size=expected_size,
                    slow_abort_speed=0.0,
                    extra_headers=extra_headers,
                )
                break
            except ModelDownloadCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                errors.append(mask_secret(f"{url}（慢源回退） → {exc}"))
                log.warning("慢源回退下载失败：%s", mask_secret(str(exc)))

    if outcome is None and package:
        try:
            outcome = copy_from_package(package, dest, progress, stop_event)
        except ModelDownloadCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            errors.append(f"package:{package[0]} → {exc}")

    if outcome is None:
        raise ModelDownloadError("全部下载源均失败：" + "；".join(errors))
    return outcome


def download_model(
    key: str,
    progress: Progress | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    stop_event: threading.Event | None = None,
) -> DownloadOutcome:
    """下载 ``key`` 对应权重到模型存放根目录（支持单文件与多文件模型）。

    顺序：URL 镜像列表 → 包内复制兜底。已存在且非空时直接返回。
    网络失败会保留 ``.part`` 供下次断点续传；取消 / 校验失败 / 未知异常
    会清理残片，并把错误统一成 ``ModelDownloadError`` /
    ``ModelDownloadCancelled`` 抛出。
    """
    spec = MODEL_DOWNLOAD_SOURCES[key]
    root = model_root_dir()
    dest = root / MODEL_WEIGHT_RELATIVE[key]
    multi_files = spec.get("files")
    extra_headers: dict[str, str] | None = None
    if spec.get("requires_token"):
        token = load_hf_token()
        if not token:
            raise ModelDownloadError("该受限模型需要配置 Hugging Face Read Token 并同意协议后方可下载。")
        extra_headers = {"Authorization": f"Bearer {token}"}
    elif spec.get("optional_token"):
        token = load_hf_token()
        if token:
            extra_headers = {"Authorization": f"Bearer {token}"}

    try:
        if multi_files:
            total_parts = len(multi_files)
            total_size = 0
            first_outcome: DownloadOutcome | None = None
            for idx, entry in enumerate(multi_files):
                _check_stop(stop_event)
                sub_dest = root / pathlib.Path(entry["rel"])

                def _sub_progress(
                    r: float,
                    text: str,
                    _i: int = idx,
                    _n: int = total_parts,
                ) -> None:
                    prefix = f"[{_i + 1}/{_n}] "
                    if r >= 0:
                        _report(progress, (_i + r) / _n, prefix + text)
                    else:
                        _report(progress, (_i / _n) if _i > 0 else -1.0, prefix + text)

                sub_out = _download_single_target(
                    sub_dest,
                    list(entry.get("urls", [])),
                    entry.get("sha256"),
                    None,
                    _sub_progress,
                    timeout,
                    stop_event,
                    entry.get("expected_size"),
                    extra_headers=extra_headers,
                )
                total_size += sub_out.size
                if first_outcome is None:
                    first_outcome = sub_out

            _copy_extra_files(spec.get("extra", []), dest.parent)
            _report(progress, 1.0, f"{total_parts} 个权重文件就绪")
            assert first_outcome is not None
            return DownloadOutcome(
                key=key,
                path=dest,
                source=first_outcome.source,
                size=total_size,
                sha256=first_outcome.sha256,
            )

        outcome = _download_single_target(
            dest,
            list(spec.get("urls", [])),
            spec.get("sha256"),
            spec.get("package"),
            progress,
            timeout,
            stop_event,
            spec.get("expected_size"),
            extra_headers=extra_headers,
        )
        _copy_extra_files(spec.get("extra", []), dest.parent)
        outcome.key = key
        return outcome
    except ModelDownloadCancelled:
        if multi_files:
            for entry in multi_files:
                discard_part(root / pathlib.Path(entry["rel"]))
        else:
            discard_part(dest)
        raise
    except ModelDownloadError as exc:
        err_s = str(exc)
        if spec.get("requires_token") and ("403" in err_s or "Forbidden" in err_s):
            hf_repo = str(spec.get("hf_repo") or "MuScriptor/muscriptor-medium")
            raise ModelDownloadError(
                f"HTTP 403（未同意仓库协议）：您的 Hugging Face 账号尚未同意 {hf_repo} 的许可协议，"
                f"请打开 https://huggingface.co/{hf_repo} 点击「Agree and access repository」后重试下载。"
            ) from exc
        if spec.get("optional_token") and extra_headers:
            if any(code in err_s for code in ("401", "403", "Unauthorized", "Forbidden")):
                log.warning("可选 HF Token 返回鉴权拒绝（可能已过期），剥离 Authorization 头匿名重试：%s", key)
                if not multi_files:
                    outcome = _download_single_target(
                        dest,
                        list(spec.get("urls", [])),
                        spec.get("sha256"),
                        spec.get("package"),
                        progress,
                        timeout,
                        stop_event,
                        spec.get("expected_size"),
                        extra_headers=None,
                    )
                    _copy_extra_files(spec.get("extra", []), dest.parent)
                    outcome.key = key
                    return outcome
        # 保留 .part + 来源标记：用户再次点击下载时按 Range 断点续传。
        raise
    except BaseException as exc:  # noqa: BLE001 - 未知异常也要收敛成明确错误
        if multi_files:
            for entry in multi_files:
                discard_part(root / pathlib.Path(entry["rel"]))
        else:
            discard_part(dest)
        raise ModelDownloadError(
            f"未知错误：{type(exc).__name__}: {exc}") from exc


def _copy_extra_files(
    extras: list[tuple[str, str]],
    dest_dir: pathlib.Path,
) -> None:
    """把随包附带的小文件（如 Transkun 的 2.0.conf）复制到模型目录。

    这些文件体积很小且没有独立下载源，缺失不应阻断主权重下载；
    失败只记日志，由后续加载阶段给出明确报错。
    """
    for module_name, relative in extras:
        target: pathlib.Path | None = None
        try:
            module = importlib.import_module(module_name)
            src = pathlib.Path(module.__file__).resolve().parent / relative
            if not src.is_file() or src.stat().st_size == 0:
                log.warning("包内附带文件缺失：%s", src)
                continue
            target = dest_dir / pathlib.Path(relative).name
            if target.is_file() and target.stat().st_size > 0:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            shutil.copyfile(src, part)
            os.replace(part, target)
        except Exception as exc:  # noqa: BLE001
            if target is not None:
                discard_part(target)
            log.warning("复制包内附带文件失败（%s）：%s", relative, exc)
