"""软件内一键更新器：多源检查 + Ed25519 数字验签 + SHA256/PE 校验 + 无竞态静默更新准备。

安全信任根设计：
- ``latest.json`` 必须携带由官方私钥签发的 **Ed25519** 签名（客户端内置公钥验签），
  防止国内加速代理或中间节点同时篡改安装包 URL 与 ``sha256`` 字段；
- 下载 ``omip_Setup.exe`` 后依次校验 **SHA256 哈希** 与 **Windows PE 可执行文件头（MZ + PE\\0\\0）**；
- 检测到 ``.git`` 开发仓库时阻止原地静默覆盖，提示使用 ``git pull``。
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import re
import struct
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ..config import APP_VERSION, CACHE_DIR, PROJECT_ROOT, update_source_url
from ..logging_setup import get_logger
from .model_download import download_url

log = get_logger("updater")

# 官方发布 Ed25519 公钥（Raw 32-byte Base64，与私钥配对用于校验 latest.json）
RELEASE_ED25519_PUBLIC_KEY_B64 = "frPaG+t53k2H7tNCbeWj9FoAnO+Boz5vmfMxKOiAl4I="

_DEFAULT_GH_PROXY_PREFIXES = (
    "",
    "https://ghfast.top/",
)


class UpdaterError(RuntimeError):
    """更新检查、验签或安装包校验失败。"""


@dataclass(frozen=True)
class UpdateInfo:
    available: bool
    current_version: str
    latest_version: str
    download_url: str
    sha256: str
    notes: str
    signature_valid: bool
    manifest: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "current_version": self.current_version,
            "latest_version": self.latest_version,
            "download_url": self.download_url,
            "sha256": self.sha256,
            "notes": self.notes,
            "signature_valid": self.signature_valid,
        }


def parse_version(version: str) -> tuple[int, ...]:
    cleaned = str(version or "").strip().lstrip("vV")
    nums = [int(x) for x in re.findall(r"\d+", cleaned)[:4]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def is_newer_version(remote: str, current: str = APP_VERSION) -> bool:
    return parse_version(remote) > parse_version(current)


def canonical_manifest_bytes(manifest: dict[str, Any]) -> bytes:
    """生成用于 Ed25519 签名/验签的规范 JSON 字节串（剔除 signature 字段）。"""
    payload = {k: v for k, v in manifest.items() if k != "signature"}
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return text.encode("utf-8")


def sign_manifest(manifest: dict[str, Any], private_key_raw_b64: str) -> dict[str, Any]:
    """使用 32 字节 Ed25519 私钥对 manifest 签发 ``signature`` 字段（发布脚本与测试用）。"""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: PLC0415

    priv_bytes = base64.b64decode(private_key_raw_b64.strip())
    priv = Ed25519PrivateKey.from_private_bytes(priv_bytes)
    sig = priv.sign(canonical_manifest_bytes(manifest))
    out = dict(manifest)
    out["signature"] = base64.b64encode(sig).decode("ascii")
    return out


def verify_manifest_signature(
    manifest: dict[str, Any],
    public_key_b64: str | None = None,
) -> bool:
    """用 Ed25519 公钥验证 ``latest.json`` 的签名是否真实完整。"""
    sig_b64 = str(manifest.get("signature") or "").strip()
    if not sig_b64:
        return False
    pub_b64 = (public_key_b64 or RELEASE_ED25519_PUBLIC_KEY_B64).strip()
    try:
        pub_bytes = base64.b64decode(pub_b64)
        pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
        sig_bytes = base64.b64decode(sig_b64)
        pub.verify(sig_bytes, canonical_manifest_bytes(manifest))
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def sha256_file(path: os.PathLike | str) -> str:
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pe_header(path: os.PathLike | str) -> tuple[bool, str]:
    """校验下载的安装包是否为合法 Windows PE 可执行文件（MZ + PE\\0\\0）。"""
    p = pathlib.Path(path)
    try:
        size = p.stat().st_size
        if size < 128:
            return False, "安装包体积过小，不是有效 PE 文件"
        with p.open("rb") as fh:
            dos = fh.read(64)
            if len(dos) < 64 or dos[:2] != b"MZ":
                return False, "缺少 Windows DOS MZ 文件头"
            pe_offset = struct.unpack_from("<I", dos, 0x3C)[0]
            if pe_offset <= 0 or pe_offset + 4 > size:
                return False, "PE 偏移越界，安装包结构损坏"
            fh.seek(pe_offset)
            sig = fh.read(4)
            if sig != b"PE\x00\x00":
                return False, "缺少有效 PE\\0\\0 签名头"
        return True, ""
    except OSError as exc:
        return False, f"无法读取安装包：{exc}"


def verify_installer_file(path: os.PathLike | str, expected_sha256: str) -> tuple[bool, str]:
    """安装包双重校验：SHA256 哈希一致 + Windows PE 结构头合法。"""
    p = pathlib.Path(path)
    if not p.is_file():
        return False, "安装包文件不存在"
    ok_pe, why_pe = verify_pe_header(p)
    if not ok_pe:
        return False, why_pe
    actual = sha256_file(p).lower()
    want = str(expected_sha256 or "").strip().lower()
    if not want or actual != want:
        return False, f"SHA256 校验失败（期望 {want[:12]}…，实际 {actual[:12]}…）"
    return True, ""


def is_dev_git_checkout(root: os.PathLike | str | None = None) -> bool:
    """检测到 ``.git`` 目录或工作树文件即判定为开发态，禁止静默覆盖安装。"""
    base = pathlib.Path(root) if root is not None else PROJECT_ROOT
    return (base / ".git").exists()


def build_silent_update_args(
    installer_path: os.PathLike | str,
    target_dir: os.PathLike | str,
) -> list[str]:
    """构造 Inno Setup 静默覆盖安装命令参数（正确转义含空格路径）。"""
    _ = pathlib.Path(installer_path)
    dir_str = str(pathlib.Path(target_dir).resolve()).rstrip("\\/")
    return [
        "/VERYSILENT",
        "/CLOSEAPPLICATIONS",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        f'/DIR="{dir_str}"',
        "/UPDATE=1",
    ]


def _fetch_json(url: str, timeout: int = 12) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "omip-updater/1.0.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise UpdaterError("更新清单格式无效（非 JSON 对象）")
    return data


def _extract_manifest_from_release(
    release_obj: dict[str, Any],
    timeout: int = 12,
) -> dict[str, Any]:
    """兼容直接指向 ``latest.json`` 或 GitHub Releases API 响应。"""
    if "version" in release_obj and "sha256" in release_obj:
        return release_obj
    assets = release_obj.get("assets") or []
    for asset in assets:
        if isinstance(asset, dict) and str(asset.get("name", "")).lower() == "latest.json":
            dl_url = str(asset.get("browser_download_url") or "").strip()
            if dl_url:
                candidates = [dl_url]
                if dl_url.startswith("https://github.com/") or dl_url.startswith(
                    "https://objects.githubusercontent.com/"
                ):
                    for prefix in _DEFAULT_GH_PROXY_PREFIXES:
                        if prefix:
                            candidates.append(prefix + dl_url)
                last_exc: Exception | None = None
                for cand in candidates:
                    try:
                        return _fetch_json(cand, timeout=timeout)
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        log.debug("获取 latest.json 资产失败 %s：%s", cand, exc)
                if last_exc is not None:
                    raise last_exc
    raise UpdaterError("发布信息中未找到带签名的 latest.json 清单")


def check_for_updates(
    *,
    current_version: str = APP_VERSION,
    source_url: str | None = None,
    public_key_b64: str | None = None,
    timeout: int = 12,
) -> UpdateInfo:
    """检查远程更新，并强制验证 ``latest.json`` 的 Ed25519 签名。"""
    base_url = (source_url or update_source_url()).strip()
    candidates = [base_url]
    if base_url.startswith("https://api.github.com/") or base_url.startswith("https://github.com/"):
        for prefix in _DEFAULT_GH_PROXY_PREFIXES:
            if prefix:
                candidates.append(prefix + base_url)

    last_err: Exception | None = None
    manifest: dict[str, Any] | None = None
    for url in candidates:
        try:
            raw_obj = _fetch_json(url, timeout=timeout)
            manifest = _extract_manifest_from_release(raw_obj, timeout=timeout)
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            log.debug("更新源查询失败 %s：%s", url, exc)

    if manifest is None:
        raise UpdaterError(f"无法获取更新信息：{last_err}")

    sig_ok = verify_manifest_signature(manifest, public_key_b64=public_key_b64)
    if not sig_ok:
        raise UpdaterError("更新清单 Ed25519 数字签名校验失败，已拦截可能被篡改的更新源")

    latest_ver = str(manifest.get("version") or "").strip()
    dl_url = str(manifest.get("url") or manifest.get("download_url") or "").strip()
    sha = str(manifest.get("sha256") or "").strip().lower()
    notes = str(manifest.get("notes") or "")
    if not latest_ver or not dl_url or not sha:
        raise UpdaterError("更新清单缺少 version / url / sha256 必要字段")

    available = is_newer_version(latest_ver, current_version)
    return UpdateInfo(
        available=available,
        current_version=current_version,
        latest_version=latest_ver,
        download_url=dl_url,
        sha256=sha,
        notes=notes,
        signature_valid=True,
        manifest=manifest,
    )


def download_and_verify_update(
    info: UpdateInfo,
    dest_dir: os.PathLike | str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    stop_event: threading.Event | None = None,
) -> pathlib.Path:
    """下载安装包并执行 SHA256 + PE 结构头双重校验（GitHub 源直连失败时自动回退代理）。"""
    from .model_download import ModelDownloadCancelled  # noqa: PLC0415

    if not info.signature_valid:
        raise UpdaterError("未通过 Ed25519 验签的更新清单禁止下载")
    target_dir = pathlib.Path(dest_dir) if dest_dir is not None else (CACHE_DIR / "updates")
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / f"omip_Setup_{info.latest_version}.exe"

    dl_url = str(info.download_url or "").strip()
    candidates = [dl_url]
    if dl_url.startswith("https://github.com/") or dl_url.startswith(
        "https://objects.githubusercontent.com/"
    ):
        for prefix in _DEFAULT_GH_PROXY_PREFIXES:
            if prefix:
                candidates.append(prefix + dl_url)

    last_exc: Exception | None = None
    downloaded = False
    for cand in candidates:
        if stop_event is not None and stop_event.is_set():
            raise ModelDownloadCancelled("下载已取消")
        try:
            download_url(
                cand,
                dest,
                progress=progress_cb,
                expected_sha256=info.sha256,
                stop_event=stop_event,
            )
            downloaded = True
            break
        except ModelDownloadCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            if stop_event is not None and stop_event.is_set():
                raise ModelDownloadCancelled("下载已取消") from exc
            last_exc = exc
            log.debug("安装包下载失败 %s：%s", cand, exc)

    if not downloaded:
        raise UpdaterError(f"安装包下载失败：{last_exc}") from last_exc

    ok, reason = verify_installer_file(dest, info.sha256)
    if not ok:
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            pass
        raise UpdaterError(f"安装包校验未通过：{reason}")
    return dest
