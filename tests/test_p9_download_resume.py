# -*- coding: utf-8 -*-
"""P9 模型下载稳定性：分段重试 + .part 断点续传 + 超时放宽。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p9_download_resume.py

真机反馈的第 1 项（MR-MT3 175 MB 下载超时）回归：

- 单次分块读取超时后**不删** .part，按指数退避重试；
- 重试请求带 ``Range: bytes=<offset>-``，从断点续传（206 追加）；
- 换下载源 / SHA256 校验失败才丢弃残片；
- 超时阈值 >= 60s（默认 120s）。
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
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


class _FakeResponse:
    """最小 urlopen 响应替身。"""

    def __init__(self, status: int, headers: dict, chunks: list[bytes]) -> None:
        self.status = status
        self.headers = headers
        self._chunks = list(chunks)

    def read(self, n: int = -1) -> bytes:  # noqa: ARG002
        return self._chunks.pop(0) if self._chunks else b""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _make_safetensors(n_bytes: int) -> bytes:
    """构造一个结构合法、数据区为 ``n_bytes`` 的 safetensors 文件。"""
    import json
    import struct

    header = json.dumps({
        "a": {"dtype": "U8", "shape": [n_bytes // 2], "data_offsets": [0, n_bytes // 2]},
        "b": {"dtype": "U8", "shape": [n_bytes - n_bytes // 2],
              "data_offsets": [n_bytes // 2, n_bytes]},
    }).encode("utf-8")
    header += b" " * (-len(header) % 8)
    body = bytes((i * 7) & 0xFF for i in range(n_bytes))
    return struct.pack("<Q", len(header)) + header + body


def _test_silent_truncation(tmp: pathlib.Path) -> None:
    """D8~D12：复现真机 bug —— CDN 在中途「干净地」关闭连接（read 返回 b""，不抛异常）。"""
    import hashlib
    import http.server
    import threading

    from midi_ai import config

    payload = _make_safetensors(300_000)
    total = len(payload)
    cut_points = [total * 40 // 100, total * 75 // 100]  # 前两次请求各自中途断开
    requests_log: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802
            rng = self.headers.get("Range")
            requests_log.append(rng or "")
            start = 0
            if rng:
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{total - 1}/{total}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(total - start))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            idx = len(requests_log) - 1
            stop = cut_points[idx] if idx < len(cut_points) else total
            self.wfile.write(payload[start:max(start, stop)])
            self.wfile.flush()
            self.close_connection = True  # 声明的长度没发完就关连接

        def log_message(self, *args) -> None:  # noqa: ANN002
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    orig_delay = md.RETRY_BASE_DELAY
    md.RETRY_BASE_DELAY = 0.01
    try:
        url = f"http://127.0.0.1:{port}/w.safetensors"
        dest = tmp / "trunc" / "w.safetensors"
        outcome = md.download_url(
            url, dest, attempts=2, expected_size=total,
            expected_sha256=hashlib.sha256(payload).hexdigest())
        check("D8a 中途静默断流不会把半截文件改名为正式权重（最终字节完全一致）",
              dest.read_bytes() == payload, f"{dest.stat().st_size}/{total}")
        check("D8b 断流后自动按 Range 从断点续传（3 段请求）",
              requests_log == ["", f"bytes={cut_points[0]}-", f"bytes={cut_points[1]}-"],
              str(requests_log))
        check("D8c 有进展的续传不消耗失败次数（attempts=2 仍能 3 段完成）",
              outcome.size == total, str(outcome.size))
        check("D8d 落盘后无 .part 残留", not md.partial_path(dest).exists())

        # D9：服务器永远只给 40%，且没有 expected_size —— 仍靠 Content-Length 拦截
        requests_log.clear()
        cut_points[:] = [total * 40 // 100] * 40
        dest2 = tmp / "trunc2" / "w.safetensors"
        raised = None
        try:
            md.download_url(url, dest2, attempts=2)
        except md.ModelDownloadError as exc:
            raised = exc
        check("D9a 始终收不全时报错而不是假装成功",
              raised is not None and not dest2.exists(), str(raised))
        check("D9b 收不全时 .part 保留供下次续传",
              md.partial_path(dest2).is_file()
              and md.partial_path(dest2).stat().st_size == total * 40 // 100,
              str(md.partial_path(dest2).stat().st_size
                  if md.partial_path(dest2).exists() else None))

        # D10：完整性校验工具
        good = tmp / "good.safetensors"
        good.write_bytes(payload)
        bad = tmp / "bad.safetensors"
        bad.write_bytes(payload[: total * 68 // 100])
        check("D10a 完整 safetensors 通过结构校验",
              config.safetensors_integrity(good)[0])
        ok_bad, why_bad = config.safetensors_integrity(bad)
        check("D10b 截断到 68% 的 safetensors 被识别为不完整",
              not ok_bad and "不完整" in why_bad, why_bad)
        check("D10c 文件头声明长度计算正确",
              config.safetensors_required_size(bad) == total,
              str(config.safetensors_required_size(bad)))

        # D11：旧版本留下的半截正式文件 → 模型页显示未下载 + 回收为 .part 续传补齐
        backup = config.SETTINGS_PATH
        config.SETTINGS_PATH = tmp / "settings.json"
        models = tmp / "models_dir"
        models.mkdir()
        config.set_model_root_dir(str(models))
        spec_backup = dict(config.MODEL_DOWNLOAD_SOURCES["aria_amt"])
        try:
            weight = models / config.MODEL_WEIGHT_RELATIVE["aria_amt"]
            weight.parent.mkdir(parents=True, exist_ok=True)
            weight.write_bytes(payload[: total * 68 // 100])
            check("D11a 半截 safetensors：model_total_size 判定为未下载",
                  config.model_total_size("aria_amt") == (False, 0),
                  str(config.model_total_size("aria_amt")))
            check("D11b 半截 safetensors：find_model_weight 返回 None",
                  config.find_model_weight("aria_amt") is None)
            check("D11c 半截文件计入「已下载部分」供界面提示继续下载",
                  config.model_partial_bytes("aria_amt") == total * 68 // 100,
                  str(config.model_partial_bytes("aria_amt")))

            requests_log.clear()
            cut_points[:] = []
            config.MODEL_DOWNLOAD_SOURCES["aria_amt"] = {
                "urls": [url], "package": None,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "expected_size": total,
            }
            out = md.download_model("aria_amt")
            check("D11d 半截正式文件被回收为 .part 并从断点补齐",
                  weight.read_bytes() == payload
                  and requests_log == [f"bytes={total * 68 // 100}-"],
                  str(requests_log))
            check("D11e 补齐后 model_total_size 判定为已下载",
                  config.model_total_size("aria_amt") == (True, total)
                  and out.size == total,
                  str(config.model_total_size("aria_amt")))
            again = md.download_model("aria_amt")
            check("D11f 完整文件二次调用命中缓存", again.source == "cached", again.source)
        finally:
            config.MODEL_DOWNLOAD_SOURCES["aria_amt"] = spec_backup
            config.SETTINGS_PATH = backup

        # D12：内容超长（与 expected_size 不符）→ 丢弃残片并报错，不落盘
        requests_log.clear()
        cut_points[:] = []
        dest3 = tmp / "trunc3" / "w.safetensors"
        raised = None
        try:
            md.download_url(url, dest3, attempts=3, expected_size=total - 10)
        except md.ModelDownloadError as exc:
            raised = exc
        check("D12 大小超出预期时丢弃残片、不落盘、且不重复下载",
              raised is not None and not dest3.exists()
              and not md.partial_path(dest3).exists() and len(requests_log) == 1,
              f"{raised} / requests={len(requests_log)}")

        # D13：切换备用源但新源连接失败（如断网/代理断开）→ 绝不删除旧源的 .part 残片
        dest4 = tmp / "keep_part" / "w.safetensors"
        dest4.parent.mkdir(parents=True, exist_ok=True)
        part4 = md.partial_path(dest4)
        saved_prefix = payload[: total * 80 // 100]
        part4.write_bytes(saved_prefix)
        md._write_source(dest4, "https://mirror1.invalid/w.safetensors")

        def fake_net_down(request, timeout=None):  # noqa: ANN001, ARG001
            raise ConnectionRefusedError("network down")

        raised = None
        with mock.patch.object(urllib.request, "urlopen", fake_net_down):
            try:
                md.download_url("https://mirror2.invalid/w.safetensors", dest4, attempts=1)
            except md.ModelDownloadError as exc:
                raised = exc
        check("D13a 备用源连不上时保留原 .part 残片不被清空",
              raised is not None and part4.is_file() and part4.read_bytes() == saved_prefix,
              f"size={part4.stat().st_size if part4.exists() else 0}")
        check("D13b 备用源连不上时保留原 .part.url 来源标记",
              md.read_source(dest4) == "https://mirror1.invalid/w.safetensors",
              md.read_source(dest4))

        # D14：配有 expected_sha256 时跨镜像直接按 Range 续传，省去重下
        requests_log.clear()
        cut_points[:] = []
        out_cross = md.download_url(
            url, dest4, attempts=1, expected_size=total,
            expected_sha256=hashlib.sha256(payload).hexdigest())
        check("D14a 有 SHA256 时切换镜像直接从断点续传并完成校验",
              dest4.read_bytes() == payload and out_cross.size == total,
              str(out_cross.size))
        check("D14b 跨镜像续传发送了正确的 Range 头",
              requests_log == [f"bytes={len(saved_prefix)}-"], str(requests_log))

        # D15：截断的 PyTorch ZIP 权重（.th / .pt）能被结构校验识别
        import zipfile

        good_zip = tmp / "good.th"
        with zipfile.ZipFile(good_zip, "w") as zf:
            zf.writestr("data.pkl", b"hello-torch-weight" * 100)
        bad_zip = tmp / "bad.th"
        raw_zip = good_zip.read_bytes()
        bad_zip.write_bytes(raw_zip[: len(raw_zip) // 2])
        check("D15a 完整 PyTorch ZIP 权重通过校验",
              config.weight_file_complete(good_zip)[0])
        ok_bz, why_bz = config.weight_file_complete(bad_zip)
        check("D15b 截断的 PyTorch ZIP 权重被识别为不完整",
              not ok_bz and "不完整" in why_bz, why_bz)
    finally:
        md.RETRY_BASE_DELAY = orig_delay
        server.shutdown()
        server.server_close()


def main() -> int:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p9_dl_"))
    try:
        # ---------------------------------------------------------- D0 超时阈值
        check("D0 默认读取超时 >= 60s", md.DEFAULT_TIMEOUT >= 60,
              f"DEFAULT_TIMEOUT={md.DEFAULT_TIMEOUT}")
        check("D0b 默认重试次数 >= 3", md.MAX_ATTEMPTS >= 3,
              f"MAX_ATTEMPTS={md.MAX_ATTEMPTS}")

        # ---------------------------------------------------- D1 断点续传（Range）
        dest = tmp / "mt3.pth"
        part = md.partial_path(dest)
        part.write_bytes(b"abc")
        md._write_source(dest, "https://example.invalid/a")
        record: list = []

        def fake_range(request, timeout=None):  # noqa: ANN001, ARG001
            record.append(request)
            return _FakeResponse(206, {"Content-Length": "3"}, [b"def"])

        with mock.patch.object(urllib.request, "urlopen", fake_range):
            outcome = md.download_url(
                "https://example.invalid/a", dest, attempts=1)
        check("D1a 206 断点续传拼接出完整文件",
              dest.read_bytes() == b"abcdef", dest.read_bytes().decode())
        check("D1b 续传请求带 Range 头",
              record and record[0].headers.get("Range") == "bytes=3-",
              str(getattr(record[0], "headers", {})))
        check("D1c 落盘后来源标记被清除",
              not md.source_path(dest).exists())
        check("D1d outcome.size 正确", outcome.size == 6, str(outcome.size))

        # ---------------------------------------------------- D2 超时后重试成功
        dest2 = tmp / "b.pth"
        calls: list = []

        def fake_retry(request, timeout=None):  # noqa: ANN001, ARG001
            calls.append(request)
            if len(calls) == 1:
                raise TimeoutError("The read operation timed out")
            return _FakeResponse(200, {"Content-Length": "3"}, [b"xyz"])

        with mock.patch.object(urllib.request, "urlopen", fake_retry):
            md.download_url("https://example.invalid/b", dest2, attempts=3)
        check("D2a 首次超时后重试成功", dest2.read_bytes() == b"xyz",
              dest2.read_bytes().decode())
        check("D2b 共发起 2 次请求", len(calls) == 2, str(len(calls)))

        # ---------------------------------------------------- D3 失败保留 .part
        dest3 = tmp / "c.pth"
        part3 = md.partial_path(dest3)
        part3.write_bytes(b"partial")
        md._write_source(dest3, "https://example.invalid/c")
        attempts: list = []

        def fake_always_fail(request, timeout=None):  # noqa: ANN001, ARG001
            attempts.append(request)
            raise TimeoutError("The read operation timed out")

        raised = None
        with mock.patch.object(urllib.request, "urlopen", fake_always_fail):
            try:
                md.download_url("https://example.invalid/c", dest3, attempts=2)
            except Exception as exc:  # noqa: BLE001
                raised = exc
        check("D3a 重试耗尽后抛错", raised is not None, type(raised).__name__)
        check("D3b 失败后 .part 保留供下次续传",
              part3.read_bytes() == b"partial", part3.read_bytes().decode())
        check("D3c 失败后来源标记保留",
              md.read_source(dest3) == "https://example.invalid/c",
              md.read_source(dest3))
        check("D3d 未产出半成品目标文件", not dest3.exists())

        # ---------------------------------------------------- D4 换源丢弃旧残片
        dest4 = tmp / "d.pth"
        part4 = md.partial_path(dest4)
        part4.write_bytes(b"old")
        md._write_source(dest4, "https://example.invalid/old")

        def fake_new(request, timeout=None):  # noqa: ANN001, ARG001
            return _FakeResponse(200, {"Content-Length": "3"}, [b"new"])

        with mock.patch.object(urllib.request, "urlopen", fake_new):
            md.download_url("https://example.invalid/new", dest4, attempts=1)
        check("D4 换源后从头写，不拼接旧残片",
              dest4.read_bytes() == b"new", dest4.read_bytes().decode())

        # ---------------------------------------------------- D5 SHA256 失败清理
        dest5 = tmp / "e.pth"

        def fake_bad(request, timeout=None):  # noqa: ANN001, ARG001
            return _FakeResponse(200, {"Content-Length": "3"}, [b"bad"])

        raised = None
        with mock.patch.object(urllib.request, "urlopen", fake_bad):
            try:
                md.download_url("https://example.invalid/e", dest5,
                                expected_sha256="0" * 64, attempts=1)
            except md.ModelDownloadError as exc:
                raised = exc
        check("D5a SHA256 不匹配抛 ModelDownloadError",
              raised is not None, type(raised).__name__)
        check("D5b 校验失败删除目标与残片",
              not dest5.exists() and not md.partial_path(dest5).exists())

        # ---------------------------------------------------- D6 取消清理残片
        dest6 = tmp / "f.pth"
        part6 = md.partial_path(dest6)
        part6.write_bytes(b"half")
        import threading

        stop = threading.Event()
        stop.set()
        raised = None
        try:
            md.download_url("https://example.invalid/f", dest6,
                            stop_event=stop, attempts=2)
        except md.ModelDownloadCancelled as exc:
            raised = exc
        check("D6 取消抛 ModelDownloadCancelled 并清理残片",
              raised is not None and not part6.exists(),
              type(raised).__name__ if raised else "")

        # ---------------------------------------------------- D7 stale 清理
        root = tmp / "stale"
        root.mkdir()
        (root / "x.part").write_bytes(b"1")
        (root / "x.part.url").write_text("u", encoding="utf-8")
        (root / "y.th").write_bytes(b"2")
        removed = md.cleanup_stale_parts(root)
        check("D7 cleanup_stale_parts 同时清理 .part 与 .part.url",
              removed == 2 and (root / "y.th").exists(), f"removed={removed}")

        _test_silent_truncation(tmp)

        failed = [n for n, ok, _ in RESULTS if not ok]
        print(f"\nP9 下载重试 / 断点续传：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
        return 1 if failed else 0
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
