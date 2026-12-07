"""v1.0.0 测试：更新器 Ed25519 验签拦截篡改、SHA256 + PE 结构校验、.git 保护与静默参数转义。"""

from __future__ import annotations

import base64
import json
import pathlib
import struct
import sys
import tempfile
import time
import urllib.error

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.core.updater import (  # noqa: E402
    RELEASE_ED25519_PUBLIC_KEY_B64,
    UpdateInfo,
    build_silent_update_args,
    download_and_verify_update,
    is_dev_git_checkout,
    is_newer_version,
    sha256_file,
    sign_manifest,
    verify_installer_file,
    verify_manifest_signature,
)


def _make_fake_pe(path: pathlib.Path) -> None:
    buf = bytearray(512)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x80)
    buf[0x80:0x84] = b"PE\x00\x00"
    path.write_bytes(bytes(buf))


def main() -> None:
    # 1. 版本比较
    assert is_newer_version("1.0.1", "1.0.0")
    assert is_newer_version("v1.1.0", "1.0.0")
    assert not is_newer_version("1.0.0", "1.0.0")
    assert not is_newer_version("0.9.9", "1.0.0")

    # 2. 内置公钥格式合法性与 Ed25519 签发防篡改验签
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey  # noqa: PLC0415

    embedded_pub_bytes = base64.b64decode(RELEASE_ED25519_PUBLIC_KEY_B64)
    assert len(embedded_pub_bytes) == 32
    Ed25519PublicKey.from_public_bytes(embedded_pub_bytes)

    priv = Ed25519PrivateKey.generate()
    priv_b64 = base64.b64encode(
        priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    ).decode("ascii")
    pub_b64 = base64.b64encode(
        priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    ).decode("ascii")

    manifest = sign_manifest(
        {
            "version": "1.0.1",
            "url": "https://example.com/omip_Setup.exe",
            "sha256": "a" * 64,
            "notes": "修复若干问题",
        },
        priv_b64,
    )
    assert verify_manifest_signature(manifest, public_key_b64=pub_b64)

    tampered = dict(manifest)
    tampered["url"] = "https://evil.example/trojan.exe"
    assert not verify_manifest_signature(tampered, public_key_b64=pub_b64)

    tampered_sha = dict(manifest)
    tampered_sha["sha256"] = "b" * 64
    assert not verify_manifest_signature(tampered_sha, public_key_b64=pub_b64)

    # 3. SHA256 + PE 头校验
    with tempfile.TemporaryDirectory(prefix="omip_upd_") as td:
        td_p = pathlib.Path(td)
        exe = td_p / "omip_Setup.exe"
        _make_fake_pe(exe)
        good_sha = sha256_file(exe)
        ok, why = verify_installer_file(exe, good_sha)
        assert ok, why

        ok_bad_sha, _ = verify_installer_file(exe, "0" * 64)
        assert not ok_bad_sha

        html_fake = td_p / "bad.exe"
        html_fake.write_bytes(b"<!DOCTYPE html><html>404</html>" * 10)
        ok_bad_pe, _ = verify_installer_file(html_fake, sha256_file(html_fake))
        assert not ok_bad_pe

        # 含空格路径参数构造
        spaced_dir = td_p / "Program Files" / "omip App"
        args = build_silent_update_args(exe, spaced_dir)
        assert "/VERYSILENT" in args and "/UPDATE=1" in args
        assert any(a.startswith('/DIR="') and str(spaced_dir.resolve()) in a for a in args), args

    # 4. .git 开发态检测
    assert is_dev_git_checkout(ROOT) is True

    # 5. _extract_manifest_from_release 资产下载代理前缀回退验证
    import unittest.mock as mock  # noqa: PLC0415
    import midi_ai.core.updater as upd_mod  # noqa: PLC0415

    raw_asset_url = "https://github.com/licawaca/omip/releases/download/v1.0.1/latest.json"
    release_payload = {
        "assets": [{"name": "latest.json", "browser_download_url": raw_asset_url}]
    }
    seen_urls: list[str] = []

    def _fake_fetch(url: str, timeout: int = 12) -> dict:
        seen_urls.append(url)
        if url == raw_asset_url:
            raise upd_mod.UpdaterError("direct github timeout")
        return manifest

    with mock.patch.object(upd_mod, "_fetch_json", side_effect=_fake_fetch):
        extracted = upd_mod._extract_manifest_from_release(release_payload, timeout=5)
        assert extracted["version"] == "1.0.1"
        assert len(seen_urls) >= 2 and seen_urls[1].endswith(raw_asset_url)

    # 6. download_and_verify_update 安装包下载代理前缀回退与完整性校验
    with tempfile.TemporaryDirectory(prefix="omip_dl_fb_") as td2:
        td2_p = pathlib.Path(td2)
        src_exe = td2_p / "source_setup.exe"
        _make_fake_pe(src_exe)
        src_sha = sha256_file(src_exe)
        raw_dl_url = "https://github.com/licawaca/omip/releases/download/v1.0.1/omip_Setup.exe"
        info_dl = UpdateInfo(
            available=True,
            current_version="1.0.0",
            latest_version="1.0.1",
            download_url=raw_dl_url,
            sha256=src_sha,
            notes="proxy fallback test",
            signature_valid=True,
            manifest={},
        )
        dl_seen: list[str] = []

        def _fake_download_url(url: str, dest, **kwargs):
            dl_seen.append(url)
            if url == raw_dl_url:
                raise upd_mod.UpdaterError("direct github download timeout")
            pathlib.Path(dest).write_bytes(src_exe.read_bytes())

        with mock.patch.object(upd_mod, "download_url", side_effect=_fake_download_url):
            out_path = download_and_verify_update(info_dl, dest_dir=td2_p / "out")
            assert out_path.is_file() and sha256_file(out_path) == src_sha
            assert len(dl_seen) >= 2 and dl_seen[1].endswith(raw_dl_url)

    # 7. check_for_updates：GitHub API 403（匿名配额用尽）时回退到 releases/latest 标签直取清单
    api_url = "https://api.github.com/repos/licawaca/omip/releases/latest"
    asset_url = "https://github.com/licawaca/omip/releases/download/v1.0.1/latest.json"
    probe: list[str] = []

    def _fake_fetch_403(url: str, timeout: int = 12) -> dict:
        probe.append(url)
        if url == api_url:
            raise urllib.error.HTTPError(url, 403, "rate limit exceeded", None, None)
        if url.endswith("/latest.json"):
            return manifest
        raise AssertionError(f"未预期的源：{url}")

    with tempfile.TemporaryDirectory(prefix="omip_upd_cache_") as cache_td:
        with (
            mock.patch.object(upd_mod, "CACHE_DIR", pathlib.Path(cache_td)),
            mock.patch.object(upd_mod, "_fetch_json", side_effect=_fake_fetch_403),
            mock.patch.object(upd_mod, "_resolve_latest_tag", return_value="v1.0.1"),
        ):
            info_403 = upd_mod.check_for_updates(
                current_version="1.0.0", source_url=api_url, public_key_b64=pub_b64, timeout=3
            )
            assert info_403.latest_version == "1.0.1"
            assert info_403.from_cache is False
            assert info_403.source.startswith("release-asset"), info_403.source
            assert asset_url in probe
            assert upd_mod._manifest_cache_file().is_file()

            # 8. 全源不可用时回退最近一次验签通过的本地清单
            def _fake_fetch_down(url: str, timeout: int = 12) -> dict:
                raise urllib.error.URLError("temporary failure in name resolution")

            with mock.patch.object(upd_mod, "_fetch_json", side_effect=_fake_fetch_down):
                info_cache = upd_mod.check_for_updates(
                    current_version="1.0.0", source_url=api_url, public_key_b64=pub_b64, timeout=3
                )
            assert info_cache.from_cache is True
            assert info_cache.source == "cache"
            assert info_cache.latest_version == "1.0.1"
            assert info_cache.signature_valid is True
            assert upd_mod.verify_manifest_signature(info_cache.manifest, public_key_b64=pub_b64)

            # 9. 缓存过期（>7 天）后不再回退，改为给出可读的多源诊断
            cache_file = upd_mod._manifest_cache_file()
            stale = json.loads(cache_file.read_text(encoding="utf-8"))
            stale["cached_at"] = time.time() - upd_mod._MANIFEST_CACHE_MAX_AGE - 3600
            cache_file.write_text(json.dumps(stale, ensure_ascii=False), encoding="utf-8")
            with mock.patch.object(upd_mod, "_fetch_json", side_effect=_fake_fetch_down):
                try:
                    upd_mod.check_for_updates(
                        current_version="1.0.0", source_url=api_url, public_key_b64=pub_b64, timeout=3
                    )
                except upd_mod.UpdaterError as exc:
                    assert "无法获取更新信息" in str(exc), exc
                    assert "网络不可达" in str(exc), exc
                else:
                    raise AssertionError("过期缓存不应被用于更新检查")

            # 10. 限流与断网的诊断文案
            assert "配额" in upd_mod._describe_fetch_error(
                urllib.error.HTTPError(api_url, 403, "forbidden", None, None)
            )
            assert "网络不可达" in upd_mod._describe_fetch_error(urllib.error.URLError("timed out"))
            assert upd_mod._github_slug(api_url) == "licawaca/omip"
            assert upd_mod._github_slug("https://example.com/latest.json") is None

    print("PASS test_v1_updater")


if __name__ == "__main__":
    main()
