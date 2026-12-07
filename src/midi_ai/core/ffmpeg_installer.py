"""软件内 LGPL FFmpeg 零配置下载与隔离安装器。

说明：
- 安装包出于体积与 GPL/LGPL 合规考虑，不强绑定随包分发 ffmpeg；
- 本模块在用户需要音视频导出/复杂音频解码时，自动从合法 LGPL Windows
  构建源拉取压缩包并校验解压 ``ffmpeg.exe`` / ``ffprobe.exe`` 及 LGPL DLL 至
  ``user_ffmpeg_dir()``，写回进程 PATH 后免重启立即生效。
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
import urllib.request
import zipfile
from typing import Any, Callable

from ..config import mask_secret, patch_runtime_env, user_ffmpeg_dir
from ..exceptions import TaskCancelled
from ..logging_setup import get_logger
from .audio import _resolve_ffmpeg, _resolve_ffprobe

log = get_logger("ffmpeg_installer")

ProgressCb = Callable[[float, str], None]

FFMPEG_LGPL_URLS: tuple[str, ...] = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-lgpl-shared.zip",
    "https://ghfast.top/https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-lgpl-shared.zip",
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-lgpl.zip",
)

FFMPEG_CHECKSUMS_URLS: tuple[str, ...] = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/checksums.sha256",
    "https://ghfast.top/https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/checksums.sha256",
)

_STATUS_LOCK = threading.Lock()
_CACHED_VERSION: tuple[str, str] | None = None


def invalidate_ffmpeg_status_cache() -> None:
    global _CACHED_VERSION
    with _STATUS_LOCK:
        _CACHED_VERSION = None


def _probe_ffmpeg_version(ffmpeg_bin: str) -> str:
    global _CACHED_VERSION
    with _STATUS_LOCK:
        if _CACHED_VERSION is not None and _CACHED_VERSION[0] == ffmpeg_bin:
            return _CACHED_VERSION[1]
    ver = ""
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "timeout": 5.0,
            "check": False,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        res = subprocess.run([ffmpeg_bin, "-version"], **kwargs)
        txt = (res.stdout or b"").decode("utf-8", "replace").strip()
        if txt:
            ver = txt.splitlines()[0].strip()
    except Exception:
        ver = ""
    with _STATUS_LOCK:
        _CACHED_VERSION = (ffmpeg_bin, ver)
    return ver


def ffmpeg_status() -> dict[str, Any]:
    """返回当前 FFmpeg / FFprobe 的解析路径、来源及版本信息。"""
    ff = _resolve_ffmpeg()
    fp = _resolve_ffprobe()
    source = "missing"
    if ff:
        try:
            ff_path = pathlib.Path(ff).resolve()
            uff = user_ffmpeg_dir().resolve()
            if uff in ff_path.parents or ff_path.parent == uff:
                source = "user"
            elif "tools" in ff_path.parts:
                source = "bundled"
            else:
                source = "system"
        except OSError:
            source = "system"
    version = _probe_ffmpeg_version(ff) if ff else ""
    return {
        "available": bool(ff and fp),
        "ffmpeg_path": ff or "",
        "ffprobe_path": fp or "",
        "source": source,
        "version": version,
        "install_dir": str(user_ffmpeg_dir()),
        "license": "LGPL-2.1+",
    }


def _check_stop(stop_event: threading.Event | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise TaskCancelled("FFmpeg 安装已取消")


def _safe_extract_ffmpeg_zip(
    zip_path: pathlib.Path,
    staging_dir: pathlib.Path,
    progress_cb: ProgressCb | None = None,
    stop_event: threading.Event | None = None,
) -> list[pathlib.Path]:
    """防 Zip Slip 解压提取 ffmpeg/ffprobe 与必要的 LGPL 动态库/许可证。"""
    extracted: list[pathlib.Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if not infos:
            raise RuntimeError("FFmpeg 压缩包为空")
        total = max(1, len(infos))
        staging_resolved = staging_dir.resolve()
        for idx, info in enumerate(infos):
            _check_stop(stop_event)
            # 防止路径穿越
            parts = pathlib.PurePosixPath(info.filename.replace("\\", "/")).parts
            if not parts or any(p in ("", "..") for p in parts) or parts[0].endswith(":"):
                continue
            fname = parts[-1]
            lower = fname.lower()
            keep = (
                lower in ("ffmpeg.exe", "ffprobe.exe", "ffmpeg", "ffprobe")
                or lower.endswith(".dll")
                or lower.startswith("license")
                or lower == "copying.lgplv2.1"
            )
            if not keep:
                continue
            dest = (staging_resolved / fname).resolve()
            if dest.parent != staging_resolved:
                continue
            with zf.open(info, "r") as src_f, dest.open("wb") as out_f:
                shutil.copyfileobj(src_f, out_f, length=256 * 1024)
            extracted.append(dest)
            if progress_cb:
                progress_cb(0.75 + 0.18 * ((idx + 1) / total), f"解压组件：{fname}")
    return extracted


def _fetch_archive(
    url_or_path: str,
    dest_zip: pathlib.Path,
    progress_cb: ProgressCb | None,
    stop_event: threading.Event | None,
    timeout: int = 45,
) -> None:
    _check_stop(stop_event)
    parsed = urllib.parse.urlparse(url_or_path)
    if not parsed.scheme or len(parsed.scheme) == 1:
        local_src = pathlib.Path(url_or_path)
        shutil.copyfile(local_src, dest_zip)
        if progress_cb:
            progress_cb(0.74, f"已读取本地包 ({local_src.name})")
        return

    if parsed.scheme == "file":
        local_src = pathlib.Path(urllib.request.url2pathname(parsed.path))
        shutil.copyfile(local_src, dest_zip)
        if progress_cb:
            progress_cb(0.74, f"已读取本地包 ({local_src.name})")
        return

    req = urllib.request.Request(
        url_or_path,
        headers={"User-Agent": "omip/1.0 FFmpeg-Installer"},
    )
    host = parsed.netloc or "镜像源"
    if progress_cb:
        progress_cb(0.02, f"连接 {host} 下载 FFmpeg (LGPL)…")

    part_path = dest_zip.with_suffix(".zip.part")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        total_header = resp.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
        downloaded = 0
        with part_path.open("wb") as fh:
            while True:
                _check_stop(stop_event)
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    if total_bytes > 0:
                        frac = min(0.74, 0.02 + 0.72 * (downloaded / total_bytes))
                        mb_done = downloaded / (1024 * 1024)
                        mb_all = total_bytes / (1024 * 1024)
                        progress_cb(frac, f"下载 FFmpeg (LGPL) {mb_done:.1f}/{mb_all:.1f} MB")
                    else:
                        mb_done = downloaded / (1024 * 1024)
                        progress_cb(0.35, f"下载 FFmpeg (LGPL) {mb_done:.1f} MB")
    os.replace(part_path, dest_zip)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(512 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest().lower()


def _fetch_official_checksum(filename: str, timeout: int = 12) -> str | None:
    if not filename:
        return None
    for url in FFMPEG_CHECKSUMS_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "omip/1.1.2 FFmpeg-Installer"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                txt = resp.read(256 * 1024).decode("utf-8", "replace")
            for line in txt.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1].lstrip("*").endswith(filename):
                    digest = parts[0].strip().lower()
                    if len(digest) == 64:
                        return digest
        except Exception:
            continue
    return None


def _verify_archive_sha256(archive_path: pathlib.Path, source_url: str, expected_sha256: str | None) -> None:
    parsed = urllib.parse.urlparse(source_url)
    is_remote = parsed.scheme in ("http", "https")
    target_digest = (expected_sha256 or "").strip().lower()
    if not target_digest and is_remote:
        fname = pathlib.PurePosixPath(parsed.path).name
        target_digest = _fetch_official_checksum(fname) or ""
    if not target_digest:
        return
    actual = _sha256_file(archive_path)
    if actual != target_digest:
        raise RuntimeError(
            f"FFmpeg 压缩包 SHA256 校验失败（预期 {target_digest[:12]}...，实际 {actual[:12]}...），已拒绝安装！"
        )


def install_ffmpeg_lgpl(
    progress_cb: ProgressCb | None = None,
    stop_event: threading.Event | None = None,
    *,
    urls: tuple[str, ...] | list[str] | None = None,
    target_dir: pathlib.Path | None = None,
    verify_binary: bool = True,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """零配置拉取并安装合规 LGPL Windows FFmpeg/FFprobe 至软件工具目录。"""
    dest_dir = pathlib.Path(target_dir) if target_dir is not None else user_ffmpeg_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    candidates = list(urls) if urls else list(FFMPEG_LGPL_URLS)

    with tempfile.TemporaryDirectory(prefix="omip_ffmpeg_dl_") as tmp_root:
        tmp_dir = pathlib.Path(tmp_root)
        archive_path = tmp_dir / "ffmpeg_lgpl.zip"
        staging_dir = tmp_dir / "staging"
        staging_dir.mkdir(parents=True, exist_ok=True)

        errors: list[str] = []
        downloaded = False
        chosen_url = ""
        for idx, url in enumerate(candidates):
            _check_stop(stop_event)
            try:
                _fetch_archive(url, archive_path, progress_cb, stop_event)
                downloaded = True
                chosen_url = url
                break
            except TaskCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                err_txt = mask_secret(f"{url} -> {exc}")
                errors.append(err_txt)
                log.warning("FFmpeg 源 %d/%d 失败：%s", idx + 1, len(candidates), err_txt)
                if progress_cb and idx + 1 < len(candidates):
                    progress_cb(0.02, f"当前源不可用，切换备用源 ({idx + 2}/{len(candidates)})…")

        if not downloaded or not archive_path.is_file():
            raise RuntimeError("FFmpeg 下载失败：" + "；".join(errors))

        _check_stop(stop_event)
        if progress_cb:
            progress_cb(0.74, "校验 FFmpeg 压缩包完整性…")
        _verify_archive_sha256(archive_path, chosen_url, expected_sha256)

        _check_stop(stop_event)
        if progress_cb:
            progress_cb(0.75, "正在校验并解压 FFmpeg (LGPL)…")
        extracted = _safe_extract_ffmpeg_zip(archive_path, staging_dir, progress_cb, stop_event)
        ff_cand = staging_dir / "ffmpeg.exe"
        fp_cand = staging_dir / "ffprobe.exe"
        if not ff_cand.is_file():
            ff_cand = staging_dir / "ffmpeg"
        if not fp_cand.is_file():
            fp_cand = staging_dir / "ffprobe"
        if not ff_cand.is_file() or not fp_cand.is_file():
            raise RuntimeError("解压后的压缩包缺少 ffmpeg.exe 或 ffprobe.exe")

        if verify_binary:
            if progress_cb:
                progress_cb(0.94, "自检 ffmpeg 可执行文件…")
            kwargs: dict[str, Any] = {"capture_output": True, "timeout": 8.0, "check": False}
            if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            res = subprocess.run([str(ff_cand), "-version"], **kwargs)
            if res.returncode != 0:
                err_msg = (res.stderr or b"").decode("utf-8", "replace").strip()
                raise RuntimeError(f"FFmpeg 二进制自检失败（rc={res.returncode}）：{err_msg[:200]}")

        _check_stop(stop_event)
        backup_dir = dest_dir / f".backup_{os.getpid()}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backed_up: list[tuple[pathlib.Path, pathlib.Path]] = []
        created_new: list[pathlib.Path] = []
        try:
            for src_file in extracted:
                target_file = dest_dir / src_file.name
                if target_file.exists():
                    bak = backup_dir / src_file.name
                    shutil.copy2(target_file, bak)
                    backed_up.append((bak, target_file))
                else:
                    created_new.append(target_file)
                tmp_target = dest_dir / f".{src_file.name}.{os.getpid()}.tmp"
                shutil.copy2(src_file, tmp_target)
                os.replace(tmp_target, target_file)
        except PermissionError as exc:
            for new_f in created_new:
                new_f.unlink(missing_ok=True)
            for bak_f, orig_f in backed_up:
                try:
                    shutil.copy2(bak_f, orig_f)
                except OSError:
                    pass
            raise RuntimeError("FFmpeg 文件正在被其他导出或转码任务占用，请停止相关任务后重试。") from exc
        except Exception:
            for new_f in created_new:
                new_f.unlink(missing_ok=True)
            for bak_f, orig_f in backed_up:
                try:
                    shutil.copy2(bak_f, orig_f)
                except OSError:
                    pass
            raise
        finally:
            shutil.rmtree(backup_dir, ignore_errors=True)
            for p in dest_dir.glob(f".*.{os.getpid()}.tmp"):
                p.unlink(missing_ok=True)

    patch_runtime_env()
    invalidate_ffmpeg_status_cache()
    if progress_cb:
        progress_cb(1.0, "FFmpeg (LGPL) 安装完成，可立即使用")
    status = ffmpeg_status()
    log.info("FFmpeg LGPL 安装成功：%s", status.get("ffmpeg_path"))
    return status
