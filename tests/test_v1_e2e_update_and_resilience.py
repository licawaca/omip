"""阶段二端到端验收测试：
1. Inno Setup 安装包 /SILENT /UPDATE=1 沙盒无损覆盖安装（保留 .venv / .cache/models / .user_data / output，排除旧 gui）
2. 本地模拟 v1.0.1 静态服务器 Ed25519 验签下载与 1 字节篡改拦截
3. 独立 Python AI 后端拉起、鉴权、强杀释放与新端口/Token 自愈重连
"""
from __future__ import annotations

import asyncio
import base64
import functools
import hashlib
import http.server
import json
import os
import pathlib
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import uuid

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption

from midi_ai.config import APP_VERSION
from midi_ai.core.model_download import ModelDownloadError
from midi_ai.core.updater import (
    UpdaterError,
    check_for_updates,
    download_and_verify_update,
    sha256_file,
    sign_manifest,
)

UNINSTALL_REG_SUBKEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F6C4B2E-1F2A-4C3D-9E8B-7A5D3C2B1A09}}_is1"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_lossless_upgrade_install_sandbox() -> None:
    setup_exe = ROOT / "dist_installer" / "omip_Setup.exe"
    if not setup_exe.is_file():
        print(f"[SKIP] 未找到打包产物，跳过沙盒覆盖安装测试: {setup_exe}")
        return

    import winreg  # noqa: PLC0415

    # 记录测试前用户卸载注册表项全部键值（如有），防止测试后留下沙盒脏项
    prev_reg_values: list[tuple[str, object, int]] = []
    had_reg_before = False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_SUBKEY, 0, winreg.KEY_READ) as k:
            had_reg_before = True
            idx = 0
            while True:
                try:
                    prev_reg_values.append(winreg.EnumValue(k, idx))
                    idx += 1
                except OSError:
                    break
    except OSError:
        pass

    sandbox = ROOT / f"_tmp_e2e_upgrade_sandbox_{uuid.uuid4().hex[:8]}"
    try:
        # 构造模拟 v0.1.0 安装现场
        venv_py = sandbox / ".venv" / "Scripts" / "python.exe"
        venv_py.parent.mkdir(parents=True, exist_ok=True)
        # 使用系统自带 whoami.exe 作为退出码恒为 0 的轻量占位程序：
        # 既验证 IsUpgradeInstall 为 True，又验证 .venv\Scripts\python.exe 在覆盖前后哈希完全一致
        whoami = pathlib.Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "whoami.exe"
        shutil.copy2(whoami, venv_py)

        sentinel_model = sandbox / ".cache" / "models" / "bs_roformer_6s" / "sentinel.ckpt"
        sentinel_model.parent.mkdir(parents=True, exist_ok=True)
        sentinel_model.write_bytes(b"OMIP_MODEL_SENTINEL_" * 64)

        user_settings = sandbox / ".user_data" / "settings.json"
        user_settings.parent.mkdir(parents=True, exist_ok=True)
        user_settings.write_text('{"theme": "light", "custom_tag": "preserve_v1"}', encoding="utf-8")

        user_out = sandbox / "output" / "user_work.mid"
        user_out.parent.mkdir(parents=True, exist_ok=True)
        user_out.write_bytes(b"MThd_USER_WORK_SENTINEL")

        user_task = sandbox / "tasks" / "history.json"
        user_task.parent.mkdir(parents=True, exist_ok=True)
        user_task.write_text('{"tasks": [{"id": "demo-1", "status": "done"}]}', encoding="utf-8")

        old_exe = sandbox / "omip.exe"
        old_exe.write_bytes(b"OLD_V010_LAUNCHER")

        before_hashes = {
            "venv_py": _sha256(venv_py),
            "model": _sha256(sentinel_model),
            "settings": _sha256(user_settings),
            "output": _sha256(user_out),
            "tasks": _sha256(user_task),
        }

        cmd = [
            str(setup_exe),
            "/VERYSILENT",
            "/CLOSEAPPLICATIONS",
            "/SUPPRESSMSGBOXES",
            "/NORESTART",
            "/NOICONS",
            f"/DIR={sandbox}",
            "/UPDATE=1",
            "/SKIPRELAUNCH=1",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, f"静默覆盖安装失败 rc={proc.returncode}: {proc.stdout}\n{proc.stderr}"

        # 断言新版文件落盘且旧 GUI 已彻底排除
        assert (sandbox / "omip.exe").is_file()
        assert (sandbox / "omip.exe").stat().st_size > 1024 * 1024, "应覆盖为新版 Tauri 2 omip.exe"
        assert (sandbox / "src" / "midi_ai" / "server" / "app.py").is_file()
        assert (sandbox / "src" / "midi_ai" / "core" / "updater.py").is_file()
        assert not (sandbox / "src" / "midi_ai" / "gui").exists(), "旧 PySide6 gui 目录不应打入安装包"

        # 断言原有资产 100% 原样保留
        assert _sha256(venv_py) == before_hashes["venv_py"], ".venv 被意外改动！"
        assert _sha256(sentinel_model) == before_hashes["model"], "已下载模型被破坏！"
        assert _sha256(user_settings) == before_hashes["settings"], "用户设置被覆盖！"
        assert _sha256(user_out) == before_hashes["output"], "用户导出作品被误删！"
        assert _sha256(user_task) == before_hashes["tasks"], "任务历史被误删！"

        # 2) 验证同版本重复静默重装（不传 /UPDATE=1，不应弹窗阻塞且不删任何用户数据/环境）
        cmd_reinstall = [
            str(setup_exe),
            "/VERYSILENT",
            "/CLOSEAPPLICATIONS",
            "/SUPPRESSMSGBOXES",
            "/NORESTART",
            "/NOICONS",
            f"/DIR={sandbox}",
        ]
        proc_reinstall = subprocess.run(cmd_reinstall, capture_output=True, text=True, timeout=180)
        assert proc_reinstall.returncode == 0, (
            f"同版本静默重装失败 rc={proc_reinstall.returncode}: {proc_reinstall.stdout}\n{proc_reinstall.stderr}"
        )
        assert _sha256(venv_py) == before_hashes["venv_py"], "同版本重装后 .venv 被意外改动！"
        assert _sha256(sentinel_model) == before_hashes["model"], "同版本重装后已下载模型被破坏！"
        assert _sha256(user_settings) == before_hashes["settings"], "同版本重装后用户设置被覆盖！"
        assert _sha256(user_out) == before_hashes["output"], "同版本重装后用户导出作品被误删！"
        assert _sha256(user_task) == before_hashes["tasks"], "同版本重装后任务历史被误删！"

        # 3) 验证不传 /DIR= 时自动读取卸载注册表定位到已有安装目录并升级
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_SUBKEY, 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, "DisplayVersion", 0, winreg.REG_SZ, "0.1.0")
        cmd_auto_dir = [
            str(setup_exe),
            "/VERYSILENT",
            "/CLOSEAPPLICATIONS",
            "/SUPPRESSMSGBOXES",
            "/NORESTART",
            "/NOICONS",
            "/UPDATE=1",
            "/SKIPRELAUNCH=1",
        ]
        proc_auto = subprocess.run(cmd_auto_dir, capture_output=True, text=True, timeout=180)
        assert proc_auto.returncode == 0, (
            f"自动检测注册表路径覆盖安装失败 rc={proc_auto.returncode}: {proc_auto.stdout}\n{proc_auto.stderr}"
        )
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_SUBKEY, 0, winreg.KEY_READ) as k:
            reg_ver, _ = winreg.QueryValueEx(k, "DisplayVersion")
            reg_loc, _ = winreg.QueryValueEx(k, "InstallLocation")
        assert str(reg_ver) == APP_VERSION, f"覆盖安装后注册表 DisplayVersion 异常: {reg_ver}"
        assert pathlib.Path(str(reg_loc)).resolve() == sandbox.resolve(), (
            f"未自动沿用注册表路径: {reg_loc} vs {sandbox}"
        )
        assert _sha256(venv_py) == before_hashes["venv_py"], "自动定位覆盖后 .venv 被意外改动！"
        assert _sha256(sentinel_model) == before_hashes["model"], "自动定位覆盖后已下载模型被破坏！"
        assert _sha256(user_settings) == before_hashes["settings"], "自动定位覆盖后用户设置被覆盖！"
        assert _sha256(user_out) == before_hashes["output"], "自动定位覆盖后用户导出作品被误删！"
        assert _sha256(user_task) == before_hashes["tasks"], "自动定位覆盖后任务历史被误删！"
        print("[PASS] 沙盒覆盖升级 / 同版本重装 / 自动路径检测（全用户数据保留）验证通过")
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)
        # 若测试前本机无该卸载注册表项且测试写入了沙盒路径，清理干净；否则完整还原原有键值
        if not had_reg_before:
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_SUBKEY)
            except OSError:
                pass
        elif prev_reg_values:
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_SUBKEY, 0, winreg.KEY_SET_VALUE) as k:
                    for name, val, vtype in prev_reg_values:
                        winreg.SetValueEx(k, name, 0, vtype, val)
            except OSError:
                pass


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


def test_mock_v101_ed25519_update_and_tamper_guard() -> None:
    priv = Ed25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    priv_raw = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    pub_b64 = base64.b64encode(pub_raw).decode("ascii")
    priv_b64 = base64.b64encode(priv_raw).decode("ascii")

    pe_source = ROOT / "src-tauri" / "target" / "release" / "omip.exe"
    assert pe_source.is_file(), f"缺少用于构造 mock PE 安装包的二进制: {pe_source}"
    pe_bytes = pe_source.read_bytes()

    with tempfile.TemporaryDirectory(prefix="omip_mock_upd_") as td:
        srv_dir = pathlib.Path(td) / "www"
        dl_dir = pathlib.Path(td) / "dl"
        srv_dir.mkdir(parents=True, exist_ok=True)
        dl_dir.mkdir(parents=True, exist_ok=True)

        good_exe = srv_dir / "omip_Setup_1.0.1.exe"
        good_exe.write_bytes(pe_bytes)
        good_sha = sha256_file(good_exe)

        tampered_exe = srv_dir / "omip_Setup_tampered.exe"
        tampered_bytes = bytearray(pe_bytes)
        tampered_bytes[-1] ^= 0xFF
        tampered_exe.write_bytes(bytes(tampered_bytes))

        handler = functools.partial(_QuietHandler, directory=str(srv_dir))
        with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                manifest_good = sign_manifest(
                    {
                        "version": "1.0.1",
                        "download_url": f"http://127.0.0.1:{port}/omip_Setup_1.0.1.exe",
                        "sha256": good_sha,
                        "notes": "Mock release v1.0.1",
                    },
                    priv_b64,
                )
                (srv_dir / "latest.json").write_text(json.dumps(manifest_good), encoding="utf-8")

                # 1. 正常检查与下载验签
                info = check_for_updates(
                    current_version="1.0.0",
                    source_url=f"http://127.0.0.1:{port}/latest.json",
                    public_key_b64=pub_b64,
                )
                assert info.available and info.latest_version == "1.0.1" and info.signature_valid
                downloaded = download_and_verify_update(info, dest_dir=dl_dir)
                assert downloaded.is_file() and sha256_file(downloaded) == good_sha

                # 2. 篡改 latest.json 未重新签名 -> 必须拦截
                manifest_bad = dict(manifest_good)
                manifest_bad["notes"] = "Tampered notes"
                (srv_dir / "latest_bad.json").write_text(json.dumps(manifest_bad), encoding="utf-8")
                try:
                    check_for_updates(
                        current_version="1.0.0",
                        source_url=f"http://127.0.0.1:{port}/latest_bad.json",
                        public_key_b64=pub_b64,
                    )
                    raise AssertionError("未拦截签名不匹配的更新清单")
                except UpdaterError:
                    pass

                # 3. 合法签名但下载安装包体被篡改 1 字节 -> 必须拦截并删除脏包
                manifest_tamper_bin = sign_manifest(
                    {
                        "version": "1.0.1",
                        "download_url": f"http://127.0.0.1:{port}/omip_Setup_tampered.exe",
                        "sha256": good_sha,
                        "notes": "Tampered payload",
                    },
                    priv_b64,
                )
                (srv_dir / "latest_tampered_bin.json").write_text(
                    json.dumps(manifest_tamper_bin), encoding="utf-8"
                )
                info2 = check_for_updates(
                    current_version="1.0.0",
                    source_url=f"http://127.0.0.1:{port}/latest_tampered_bin.json",
                    public_key_b64=pub_b64,
                )
                try:
                    download_and_verify_update(info2, dest_dir=dl_dir / "t2")
                    raise AssertionError("未拦截被篡改 1 字节的更新包")
                except (UpdaterError, ModelDownloadError) as exc:
                    assert "SHA256" in str(exc) or "校验" in str(exc)
            finally:
                httpd.shutdown()
    print("[PASS] 模拟 v1.0.1 Ed25519 验签更新与 1 字节篡改拦截验证通过")


def _spawn_server(token: str) -> tuple[subprocess.Popen[str], int]:
    env = os.environ.copy()
    env["OMIP_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONUNBUFFERED"] = "1"
    env["OMIP_NO_PREWARM"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "midi_ai.server",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--token",
            token,
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    port = None
    for _ in range(120):
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is None:
                proc.wait(timeout=5)
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"后端过早退出 rc={proc.returncode}: {err}")
        if line.startswith("OMIP_SERVER_READY "):
            payload = json.loads(line.split(" ", 1)[1])
            port = int(payload["port"])
            break
    if port is None:
        proc.kill()
        raise RuntimeError("未读取到 OMIP_SERVER_READY 就绪行")
    return proc, port


async def _ws_auth_check(port: int, token: str) -> None:
    import websockets  # noqa: PLC0415

    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", open_timeout=5) as ws:
        await ws.send(json.dumps({"type": "auth", "token": token}))
        raw = await asyncio.wait_for(ws.recv(), timeout=5)
        msg = json.loads(raw)
        assert msg.get("type") == "auth_ok", f"WS 鉴权返回异常: {msg}"


def test_backend_kill_and_restart_resilience() -> None:
    tok1 = f"tok1_{uuid.uuid4().hex}"
    tok2 = f"tok2_{uuid.uuid4().hex}"
    proc1, port1 = _spawn_server(tok1)
    proc2: subprocess.Popen[str] | None = None
    try:
        # 1. 验证首次后端健康与鉴权
        with urllib.request.urlopen(f"http://127.0.0.1:{port1}/api/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health.get("ok") is True and health.get("version") == APP_VERSION

        req_unauth = urllib.request.Request(f"http://127.0.0.1:{port1}/api/system/info")
        try:
            urllib.request.urlopen(req_unauth, timeout=5)
            raise AssertionError("未携带 Token 应返回 401")
        except urllib.error.HTTPError as e:
            assert e.code == 401

        req_auth = urllib.request.Request(
            f"http://127.0.0.1:{port1}/api/system/info",
            headers={"Authorization": f"Bearer {tok1}"},
        )
        with urllib.request.urlopen(req_auth, timeout=5) as r:
            info = json.loads(r.read().decode("utf-8"))
            assert info.get("version") == APP_VERSION

        asyncio.run(_ws_auth_check(port1, tok1))

        # 2. 强杀进程释放端口与显存，再以新端口 + 新 Token 重拉
        proc1.kill()
        proc1.wait(timeout=10)

        proc2, port2 = _spawn_server(tok2)
        with urllib.request.urlopen(f"http://127.0.0.1:{port2}/api/health", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8")).get("ok") is True

        # 旧 tok1 应被新实例拒绝
        req_old_tok = urllib.request.Request(
            f"http://127.0.0.1:{port2}/api/system/info",
            headers={"Authorization": f"Bearer {tok1}"},
        )
        try:
            urllib.request.urlopen(req_old_tok, timeout=5)
            raise AssertionError("旧 Token 应被新后端实例拒绝")
        except urllib.error.HTTPError as e:
            assert e.code == 401

        asyncio.run(_ws_auth_check(port2, tok2))
        print(f"[PASS] 后端强杀与端口/Token 轮换恢复通过 (port {port1} -> {port2})")
    finally:
        for p in (proc1, proc2):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=10)


if __name__ == "__main__":
    test_lossless_upgrade_install_sandbox()
    test_mock_v101_ed25519_update_and_tamper_guard()
    test_backend_kill_and_restart_resilience()
    print("ALL V1 E2E CHECKS PASSED")
