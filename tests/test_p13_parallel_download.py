# -*- coding: utf-8 -*-
"""P13 模型下载提速：多线程 Range 分片 + 逐跳重定向代理 + 慢源自动切换。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p13_parallel_download.py

覆盖点：
- M1 乱序到达的多线程 Range 分片按序滑动窗口落盘，字节与 SHA256 严格一致；
- M2 并发下载中单个分片中途断流自动重试并无损合盘；
- M3 已有连续前缀 .part 时，并发分片仅下载剩余字节并无缝拼接；
- M4 远端忽略 Range 返回 200 时，同一连接直接无缝退回单流下载（零多余请求）；
- M5 并发下载中途取消，工作线程迅速退出并清理 .part；
- M6 逐跳重定向按每跳域名独立决定直连/代理（hf-mirror 308 → huggingface 302 → cdn）；
- M7 慢源自动保留断点切备用源；备用源均不可用时回退至最快可用源完成下载。
"""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from unittest import mock

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from midi_ai.core import model_download as md  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def _make_safetensors(n_bytes: int) -> bytes:
    header = json.dumps({
        "w": {"dtype": "U8", "shape": [n_bytes], "data_offsets": [0, n_bytes]},
    }).encode("utf-8")
    header += b" " * (-len(header) % 8)
    body = bytes(((i * 131 + 17) & 0xFF) for i in range(n_bytes))
    return struct.pack("<Q", len(header)) + header + body


def _parse_range_header(rng: str | None, total: int) -> tuple[int, int] | None:
    if not rng or not rng.startswith("bytes="):
        return None
    span = rng[6:].split(",", 1)[0].strip()
    start_s, end_s = span.split("-", 1)
    start = int(start_s) if start_s else 0
    end = int(end_s) if end_s else (total - 1)
    end = min(end, total - 1)
    return start, end


def _test_parallel_core(tmp: pathlib.Path) -> None:
    payload = _make_safetensors(768 * 1024)
    total = len(payload)
    digest = hashlib.sha256(payload).hexdigest()

    state = {
        "mode": "normal",  # normal | drop_once | ignore_range | slow_cancel
        "active": 0,
        "max_active": 0,
        "dropped": False,
        "requests": [],
        "lock": threading.Lock(),
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802
            rng = self.headers.get("Range")
            with state["lock"]:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
                state["requests"].append(rng or "")
                mode = state["mode"]
            try:
                if mode == "ignore_range" or not rng:
                    self.send_response(200)
                    self.send_header("Content-Length", str(total))
                    self.end_headers()
                    self.wfile.write(payload)
                    self.wfile.flush()
                    return

                parsed = _parse_range_header(rng, total)
                assert parsed is not None
                start, end = parsed
                chunk = payload[start : end + 1]

                # 故意延迟靠前分片，制造乱序到达，验证滑动窗口仍按序写盘
                if mode == "normal" and start == 65536:
                    time.sleep(0.12)
                elif mode == "normal" and start > 0:
                    time.sleep(0.03)

                if mode == "slow_cancel":
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    for off in range(0, len(chunk), 8192):
                        time.sleep(0.08)
                        self.wfile.write(chunk[off : off + 8192])
                        self.wfile.flush()
                    return

                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

                if mode == "drop_once" and start >= 131072:
                    should_drop = False
                    with state["lock"]:
                        if not state["dropped"]:
                            state["dropped"] = True
                            should_drop = True
                    if should_drop:
                        self.wfile.write(chunk[: len(chunk) // 2])
                        self.wfile.flush()
                        self.close_connection = True
                        return

                self.wfile.write(chunk)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                with state["lock"]:
                    state["active"] -= 1

        def log_message(self, *args) -> None:  # noqa: ANN002
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/aria.safetensors"

    orig = (
        md.PARALLEL_MIN_SIZE,
        md.PARALLEL_CHUNK_SIZE,
        md.PARALLEL_WORKERS,
        md.RETRY_BASE_DELAY,
    )
    md.PARALLEL_MIN_SIZE = 128 * 1024
    md.PARALLEL_CHUNK_SIZE = 64 * 1024
    md.PARALLEL_WORKERS = 4
    md.RETRY_BASE_DELAY = 0.01
    try:
        # M1: 乱序并发分片 + 字节与 SHA256 完全一致
        dest1 = tmp / "m1.safetensors"
        seen_progress: list[tuple[float, str]] = []
        out1 = md.download_url(
            url, dest1,
            progress=lambda r, t: seen_progress.append((r, t)),
            expected_size=total,
            expected_sha256=digest,
        )
        check("M1a 乱序并发分片最终字节与 SHA256 严格一致",
              dest1.read_bytes() == payload and out1.sha256 == digest,
              f"size={out1.size}/{total}")
        check("M1b 确实并发了多个分片线程",
              state["max_active"] >= 2, f"max_active={state['max_active']}")
        check("M1c 落盘后无 .part 残留", not md.partial_path(dest1).exists())

        # M2: 单分片中途断流自动重试无损完成
        state["mode"] = "drop_once"
        state["dropped"] = False
        state["requests"].clear()
        dest2 = tmp / "m2.safetensors"
        out2 = md.download_url(
            url, dest2, expected_size=total, expected_sha256=digest,
        )
        check("M2 单分片中途断流自动重试并无损合盘",
              state["dropped"] and dest2.read_bytes() == payload and out2.sha256 == digest,
              f"requests={len(state['requests'])}")

        # M3: 已有 35% 连续前缀 .part → 仅并发补齐剩余 65%
        state["mode"] = "normal"
        state["requests"].clear()
        dest3 = tmp / "m3.safetensors"
        part3 = md.partial_path(dest3)
        prefix_len = total * 35 // 100
        part3.write_bytes(payload[:prefix_len])
        md._write_source(dest3, url)
        out3 = md.download_url(
            url, dest3, expected_size=total, expected_sha256=digest,
        )
        starts = [
            _parse_range_header(r, total)[0]
            for r in state["requests"]
            if r.startswith("bytes=")
        ]
        check("M3a 断点续传并发模式最终字节一致",
              dest3.read_bytes() == payload and out3.size == total,
              f"size={out3.size}")
        check("M3b 断点续传不重下已落盘的前 35%",
              bool(starts) and min(starts) == prefix_len,
              f"min_start={min(starts) if starts else None}, prefix={prefix_len}")

        # M4: 服务器忽略 Range 返回 200 → 无缝单流完成（仅 1 次请求）
        state["mode"] = "ignore_range"
        state["requests"].clear()
        dest4 = tmp / "m4.safetensors"
        out4 = md.download_url(
            url, dest4, expected_size=total, expected_sha256=digest,
        )
        check("M4 远端忽略 Range 返回 200 时同一连接无缝单流完成",
              dest4.read_bytes() == payload and len(state["requests"]) == 1 and out4.size == total,
              f"requests={len(state['requests'])}")

        # M5: 并发下载中途取消迅速退出并清理 .part
        state["mode"] = "slow_cancel"
        dest5 = tmp / "m5.safetensors"
        stop = threading.Event()

        def _trigger_cancel() -> None:
            time.sleep(0.25)
            stop.set()

        threading.Thread(target=_trigger_cancel, daemon=True).start()
        t0 = time.monotonic()
        cancelled = False
        try:
            md.download_url(
                url, dest5, expected_size=total, stop_event=stop,
            )
        except md.ModelDownloadCancelled:
            cancelled = True
        dt = time.monotonic() - t0
        check("M5 并发下载中途取消在 2 秒内响应并清理 .part",
              cancelled and dt < 2.0 and not md.partial_path(dest5).exists(),
              f"cancelled={cancelled} dt={dt:.2f}s")
    finally:
        (
            md.PARALLEL_MIN_SIZE,
            md.PARALLEL_CHUNK_SIZE,
            md.PARALLEL_WORKERS,
            md.RETRY_BASE_DELAY,
        ) = orig
        server.shutdown()
        server.server_close()


def _test_per_hop_redirect() -> None:
    """M6: 逐跳重定向按目标域名独立选择直连/代理，且保留 Range 头。"""
    hops: list[tuple[str, bool, str | None]] = []

    def fake_one_hop(hop_req, url, timeout, stop_event=None):  # noqa: ANN001, ARG001
        hops.append((url, md._is_direct_first(url), hop_req.headers.get("Range")))
        if "hf-mirror.com" in url:
            raise urllib.error.HTTPError(
                url, 308, "Permanent Redirect",
                {"Location": "https://huggingface.co/org/repo/resolve/main/w.bin"},
                io.BytesIO(b""),
            )
        if "huggingface.co" in url:
            raise urllib.error.HTTPError(
                url, 302, "Found",
                {"Location": "https://us.aws.cdn.hf.co/xet/blob"},
                io.BytesIO(b""),
            )
        resp = mock.MagicMock()
        resp.geturl.return_value = url
        resp.status = 206
        return resp

    req = urllib.request.Request(
        "https://hf-mirror.com/org/repo/resolve/main/w.bin",
        headers={"User-Agent": md._USER_AGENT, "Range": "bytes=0-1023"},
    )
    with mock.patch.object(md, "_open_one_hop", side_effect=fake_one_hop):
        resp = md._open_with_fallback(req, req.full_url, timeout=10)

    check("M6a 逐跳跟完 308 → 302 两级重定向到达最终 CDN",
          len(hops) == 3 and resp.geturl() == "https://us.aws.cdn.hf.co/xet/blob",
          str([(u, d) for u, d, _ in hops]))
    check("M6b 国内镜像跳直连优先，跳到海外域名后自动切回代理优先",
          [d for _, d, _ in hops] == [True, False, False],
          str([d for _, d, _ in hops]))
    check("M6c 跨域名重定向完整保留 Range 请求头",
          all(r == "bytes=0-1023" for _, _, r in hops),
          str([r for _, _, r in hops]))
    check("M6d 新増国内镜像域名 hf-cdn.sufy.com / aifasthub.com 识别为直连优先",
          md._is_direct_first("https://hf-cdn.sufy.com/a/b")
          and md._is_direct_first("https://aifasthub.com/a/b"))


def _test_slow_source_fallback(tmp: pathlib.Path) -> None:
    """M7: 慢源自动保留 .part 切备用源；备用源全挂时回退最快可用源。"""
    payload = _make_safetensors(64 * 1024)
    total = len(payload)
    digest = hashlib.sha256(payload).hexdigest()

    hits: dict[str, int] = {"slow": 0, "fast": 0, "dead": 0}
    fast_ranges: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802
            rng = self.headers.get("Range")
            if self.path == "/dead":
                hits["dead"] += 1
                self.send_response(404)
                self.end_headers()
                return
            parsed = _parse_range_header(rng, total)
            start, end = parsed if parsed else (0, total - 1)
            body = payload[start : end + 1]
            if self.path == "/fast":
                hits["fast"] += 1
                fast_ranges.append(rng or "")
                self.send_response(206 if parsed else 200)
                if parsed:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                return
            # /slow：约 20 KB/s 的限速源
            hits["slow"] += 1
            self.send_response(206 if parsed else 200)
            if parsed:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                for off in range(0, len(body), 4096):
                    self.wfile.write(body[off : off + 4096])
                    self.wfile.flush()
                    time.sleep(0.18)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

        def log_message(self, *args) -> None:  # noqa: ANN002
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    orig = (
        md.SLOW_ABORT_BYTES_PER_SEC,
        md.SLOW_GRACE_SECONDS,
        md.SLOW_WINDOW_SECONDS,
        md.PARALLEL_MIN_SIZE,
    )
    md.SLOW_ABORT_BYTES_PER_SEC = 100 * 1024  # 100 KB/s
    md.SLOW_GRACE_SECONDS = 0.45
    md.SLOW_WINDOW_SECONDS = 1.0
    md.PARALLEL_MIN_SIZE = 10 << 20  # 本测试测单流慢源切换逻辑
    try:
        slow_url = f"http://127.0.0.1:{port}/slow"
        fast_url = f"http://127.0.0.1:{port}/fast"
        dead_url = f"http://127.0.0.1:{port}/dead"

        # M7a: 慢源 → 保留断点切快源续传完成
        dest_a = tmp / "slow_to_fast.safetensors"
        out_a = md._download_single_target(
            dest_a, [slow_url, fast_url],
            expected_sha256=digest, package=None,
            progress=None, timeout=15, stop_event=None,
            expected_size=total,
        )
        check("M7a 慢源触发自动切换并由快源续传完成",
              dest_a.read_bytes() == payload
              and out_a.source == f"url:{fast_url}"
              and hits["slow"] == 1 and hits["fast"] == 1,
              f"hits={hits} fast_ranges={fast_ranges}")
        check("M7b 切源后直接从慢源已落盘字节 Range 续传（不归零）",
              bool(fast_ranges) and fast_ranges[0].startswith("bytes=") and fast_ranges[0] != "bytes=0-",
              str(fast_ranges))

        # M7c: 慢源之后全挂（404）→ 回退至刚才可用但偏慢的源并关闭限速中断完成下载
        hits["slow"] = 0
        hits["dead"] = 0
        dest_b = tmp / "slow_fallback.safetensors"
        out_b = md._download_single_target(
            dest_b, [slow_url, dead_url],
            expected_sha256=digest, package=None,
            progress=None, timeout=15, stop_event=None,
            expected_size=total,
        )
        check("M7c 备用源全挂时自动回退至可用慢源并完成校验",
              dest_b.read_bytes() == payload
              and out_b.source == f"url:{slow_url}"
              and hits["dead"] == 1 and hits["slow"] == 2,
              f"hits={hits}")
    finally:
        (
            md.SLOW_ABORT_BYTES_PER_SEC,
            md.SLOW_GRACE_SECONDS,
            md.SLOW_WINDOW_SECONDS,
            md.PARALLEL_MIN_SIZE,
        ) = orig
        server.shutdown()
        server.server_close()


def _test_tail_chunk_hang_no_restart(tmp: pathlib.Path) -> None:
    """M8: 高速源末尾单分片卡死超时 → 仅重试该分片，不误判慢源切源、不从 0 重下。"""
    payload = _make_safetensors(512 * 1024)
    total = len(payload)
    digest = hashlib.sha256(payload).hexdigest()

    st = {"tail_hung": False, "backup_hits": 0, "lock": threading.Lock()}
    tail_start = total - (total % (64 * 1024) or 64 * 1024)

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802
            if self.path == "/backup":
                with st["lock"]:
                    st["backup_hits"] += 1
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
                return

            rng = self.headers.get("Range")
            parsed = _parse_range_header(rng, total)
            start, end = parsed if parsed else (0, total - 1)
            chunk = payload[start : end + 1]

            # 尾分片首次请求静默卡住超过 PARALLEL_CHUNK_TIMEOUT，第二次正常秒回
            should_hang = False
            if start >= tail_start:
                with st["lock"]:
                    if not st["tail_hung"]:
                        st["tail_hung"] = True
                        should_hang = True
            if should_hang:
                try:
                    time.sleep(1.5)
                except Exception:  # noqa: BLE001
                    pass
                return

            self.send_response(206 if parsed else 200)
            if parsed:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
            except OSError:
                pass

        def log_message(self, *args) -> None:  # noqa: ANN002
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    orig = (
        md.PARALLEL_MIN_SIZE,
        md.PARALLEL_CHUNK_SIZE,
        md.PARALLEL_WORKERS,
        md.PARALLEL_CHUNK_TIMEOUT,
        md.SLOW_ABORT_BYTES_PER_SEC,
        md.SLOW_GRACE_SECONDS,
        md.SLOW_WINDOW_SECONDS,
    )
    md.PARALLEL_MIN_SIZE = 128 * 1024
    md.PARALLEL_CHUNK_SIZE = 64 * 1024
    md.PARALLEL_WORKERS = 4
    md.PARALLEL_CHUNK_TIMEOUT = 0.4
    md.SLOW_ABORT_BYTES_PER_SEC = 150 * 1024
    md.SLOW_GRACE_SECONDS = 0.3
    md.SLOW_WINDOW_SECONDS = 0.3
    try:
        fast_url = f"http://127.0.0.1:{port}/fast"
        backup_url = f"http://127.0.0.1:{port}/backup"
        dest = tmp / "tail_hang.safetensors"
        ratios: list[float] = []
        # 故意不传 sha256（模拟 demucs_ft）：一旦误切备用源就会被从 0 重下
        out = md._download_single_target(
            dest, [fast_url, backup_url],
            expected_sha256=None, package=None,
            progress=lambda r, _t: ratios.append(r),
            timeout=10, stop_event=None, expected_size=total,
        )
        check("M8a 尾分片卡死超时后仅重试该分片，不误判慢源切备用源",
              st["tail_hung"]
              and st["backup_hits"] == 0
              and out.source == f"url:{fast_url}"
              and hashlib.sha256(dest.read_bytes()).hexdigest() == digest,
              f"tail_hung={st['tail_hung']} backup_hits={st['backup_hits']} source={out.source}")
        check("M8b 进度在尾分片完成前不提前虚报 100%",
              all(r <= 0.99 for r in ratios[:-2]),
              f"tail_ratios={[round(r, 3) for r in ratios[-4:]]}")
    finally:
        (
            md.PARALLEL_MIN_SIZE,
            md.PARALLEL_CHUNK_SIZE,
            md.PARALLEL_WORKERS,
            md.PARALLEL_CHUNK_TIMEOUT,
            md.SLOW_ABORT_BYTES_PER_SEC,
            md.SLOW_GRACE_SECONDS,
            md.SLOW_WINDOW_SECONDS,
        ) = orig
        server.shutdown()
        server.server_close()


def main() -> int:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p13_par_"))
    try:
        _test_parallel_core(tmp)
        _test_per_hop_redirect()
        _test_slow_source_fallback(tmp)
        _test_tail_chunk_hang_no_restart(tmp)
        failed = [n for n, ok, _ in RESULTS if not ok]
        print(f"\nP13 多线程分片与智能切源：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
        return 1 if failed else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
