"""MuScriptor Medium（Kyutai & Mirelo）多乐器条件转写适配（CC BY-NC 4.0）。

工程契约：
- 仅限非商用（CC BY-NC 4.0，HF 受限仓库 ``MuScriptor/muscriptor-medium``）；
- 单乐器钢琴抗干扰转写固定传递 ``instruments=["acoustic_piano"]``（多乐器可扩展）；
- 所有下载缓存统一定向到 ``model_root_dir() / "muscriptor"``，不向系统用户目录散落 1.2GB 孤儿文件；
- HF Token 通过 Windows DPAPI 加密读写，前后端日志经 ``mask_secret()`` 自动脱敏；
- 国内镜像若对带 Token 的受限仓库返回 401/403，自动回落官方 ``huggingface.co``。
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import warnings
from typing import Any, Callable

from ...config import (
    PROJECT_ROOT,
    find_model_weight,
    has_hf_token,
    load_hf_token,
    mask_secret,
    muscriptor_large_model_dir,
    muscriptor_model_dir,
    weight_file_complete,
)
from ...exceptions import ModelLoadError, TaskCancelled, TranscriptionError
from ...logging_setup import get_logger
from ..audio import decode_float
from ..gpu import empty_cache, is_gpu_device, is_oom_error, resolve_device
from ..midi_project import MidiNote, MidiProject, MidiTrack

log = get_logger("muscriptor")


class _SafeLogStream(io.TextIOBase):
    """捕获上游库的 stdout/stderr 输出并安全落盘，吞掉无效管道下的 OSError(22)。"""

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            s = str(s)
        try:
            text = s.strip()
            if text:
                log.debug("%s", mask_secret(text))
        except Exception:  # noqa: BLE001
            pass
        return len(s)

    def flush(self) -> None:
        return None


ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]

MUSCRIPTOR_REPO_ID = "MuScriptor/muscriptor-medium"
MUSCRIPTOR_LARGE_REPO_ID = "MuScriptor/muscriptor-large"
MUSCRIPTOR_LICENSE = "CC BY-NC 4.0"
DEFAULT_INSTRUMENTS = ("acoustic_piano",)


def _probe_endpoints_for_repo(repo_id: str) -> tuple[str, ...]:
    return (
        f"https://hf-mirror.com/{repo_id}/resolve/main/config.json",
        f"https://huggingface.co/{repo_id}/resolve/main/config.json",
    )


_PROBE_ENDPOINTS = _probe_endpoints_for_repo(MUSCRIPTOR_REPO_ID)


_PYPI_MIRROR_URLS: tuple[str, ...] = (
    "https://mirrors.aliyun.com/pypi/simple/",
    "https://pypi.tuna.tsinghua.edu.cn/simple/",
    "https://pypi.mirrors.ustc.edu.cn/simple/",
    "https://pypi.org/simple/",
)


def _is_muscriptor_package_installed() -> bool:
    try:
        from muscriptor import TranscriptionModel  # noqa: F401, PLC0415
        return True
    except Exception:
        return False


def install_muscriptor_runtime(progress_cb: ProgressCb | None = None) -> dict[str, Any]:
    """在当前虚拟环境中隔离补装 ``muscriptor`` 运行包（严禁触碰 ``torch`` / ``numpy``）。"""
    if _is_muscriptor_package_installed():
        return {"ok": True, "already_installed": True, "message": "muscriptor 运行包已就绪。"}

    if progress_cb:
        progress_cb(0.1, "定位隔离安装工具...")

    uv_candidates = [
        pathlib.Path(PROJECT_ROOT) / "bin" / "uv.exe",
        pathlib.Path(sys.executable).resolve().parent.parent.parent / "bin" / "uv.exe",
        pathlib.Path.home() / ".local" / "bin" / "uv.exe",
    ]
    uv_bin = next((str(p) for p in uv_candidates if p.is_file()), None) or shutil.which("uv")

    def _build_pip_cmd(index_url: str, pkgs: list[str], *, no_deps: bool) -> list[str]:
        if uv_bin:
            base = [uv_bin, "pip", "install", "--python", sys.executable, "--index-url", index_url]
        else:
            base = [sys.executable, "-m", "pip", "install", "-i", index_url]
        if no_deps:
            base.append("--no-deps")
        return [*base, *pkgs]

    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 240,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    last_err = ""
    installed_ok = False
    total_mirrors = len(_PYPI_MIRROR_URLS)
    for idx, index_url in enumerate(_PYPI_MIRROR_URLS, start=1):
        if progress_cb:
            progress_cb(
                0.2 + 0.65 * ((idx - 1) / max(1, total_mirrors)),
                f"从镜像源 ({idx}/{total_mirrors}) 补装 muscriptor 运行组件（不修改 PyTorch CUDA）...",
            )
        # 先 --no-deps 锁定不触碰 torch / numpy 的主推理包，再安装 typer 纯 Python CLI 子依赖（如 shellingham / rich）
        cmd_core = _build_pip_cmd(index_url, ["muscriptor", "beat-this"], no_deps=True)
        proc_core = subprocess.run(cmd_core, **kwargs)
        if proc_core.returncode != 0:
            last_err = mask_secret((proc_core.stderr or proc_core.stdout or "").strip())
            log.warning("muscriptor 核心运行包镜像 %s 安装失败：%s", index_url, last_err[:240])
            continue

        cmd_cli = _build_pip_cmd(index_url, ["typer", "python-multipart"], no_deps=False)
        proc_cli = subprocess.run(cmd_cli, **kwargs)
        if proc_cli.returncode != 0:
            last_err = mask_secret((proc_cli.stderr or proc_cli.stdout or "").strip())
            log.warning("muscriptor 辅助组件镜像 %s 安装失败：%s", index_url, last_err[:240])
            continue

        installed_ok = True
        break

    if not installed_ok:
        raise ModelLoadError(f"安装 muscriptor 运行包失败（已尝试 {total_mirrors} 个镜像源）：{last_err[:400]}")

    importlib.invalidate_caches()
    if not _is_muscriptor_package_installed():
        raise ModelLoadError("安装命令执行完毕，但仍无法导入 muscriptor 包，请重启应用后重试。")

    if progress_cb:
        progress_cb(1.0, "muscriptor 运行包已安装就绪")
    return {"ok": True, "already_installed": False, "message": "muscriptor 运行包安装成功。"}


def get_muscriptor_status() -> dict[str, Any]:
    cache_dir = muscriptor_model_dir()
    model_file = cache_dir / "model.safetensors"
    ok_file, reason = weight_file_complete(model_file)
    large_dir = muscriptor_large_model_dir()
    ok_large, reason_large = weight_file_complete(large_dir / "model.safetensors")
    return {
        "repo_id": MUSCRIPTOR_REPO_ID,
        "large_repo_id": "MuScriptor/muscriptor-large",
        "license": MUSCRIPTOR_LICENSE,
        "non_commercial_only": True,
        "has_token": has_hf_token(),
        "package_installed": _is_muscriptor_package_installed(),
        "weights_ready": ok_file,
        "weights_reason": reason if not ok_file else "",
        "cache_dir": str(cache_dir),
        "large_weights_ready": ok_large,
        "large_weights_reason": reason_large if not ok_large else "",
        "large_cache_dir": str(large_dir),
    }


def test_muscriptor_connectivity(
    token: str | None = None,
    *,
    repo_id: str | None = None,
    timeout: int = 12,
    endpoints: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """检测 HF Token 对 ``MuScriptor`` 受限仓库真实权重文件的连通性与协议权限。

    若国内镜像带 Token 出现 401/403 鉴权透传异常，自动跳过镜像回落官方 ``huggingface.co``。
    """
    eff_repo = (repo_id or MUSCRIPTOR_REPO_ID).strip() or MUSCRIPTOR_REPO_ID
    probe_urls = endpoints if endpoints is not None else _probe_endpoints_for_repo(eff_repo)
    eff_token = (token or load_hf_token() or "").strip()
    if not eff_token:
        return {
            "ok": False,
            "code": "missing_token",
            "message": "尚未配置 Hugging Face Read Token。",
            "endpoint": "",
            "repo_id": eff_repo,
        }

    last_err = ""
    for idx, url in enumerate(probe_urls):
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {eff_repo and eff_token}",
                "User-Agent": "omip/1.1.1",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw) if raw.strip().startswith("{") else {}
                gated = data.get("gated")
                return {
                    "ok": True,
                    "code": "ok",
                    "message": f"Hugging Face Token 验证通过，可访问 {eff_repo}。",
                    "endpoint": url,
                    "repo_id": eff_repo,
                    "gated": gated,
                }
        except urllib.error.HTTPError as exc:
            code = int(getattr(exc, "code", 0))
            is_mirror = "huggingface.co" not in url
            if code in (401, 403) and is_mirror and idx + 1 < len(probe_urls):
                log.info("HF 镜像返回 %d，自动回落官方源校验 Token（%s）", code, eff_repo)
                last_err = f"镜像返回 HTTP {code}"
                continue
            if code == 401:
                return {
                    "ok": False,
                    "code": "invalid_token",
                    "message": "Token 无效或已过期（HTTP 401），请检查并重新生成 Read Token。",
                    "endpoint": url,
                    "repo_id": eff_repo,
                }
            if code == 403:
                return {
                    "ok": False,
                    "code": "license_not_accepted",
                    "message": (
                        f"HTTP 403：您的 Hugging Face 账号尚未同意 {eff_repo} 的协议，"
                        f"请打开 https://huggingface.co/{eff_repo} 点击「Agree and access repository」后再试。"
                    ),
                    "endpoint": url,
                    "repo_id": eff_repo,
                }
            last_err = mask_secret(f"HTTP {code}: {exc}")
        except Exception as exc:  # noqa: BLE001
            last_err = mask_secret(f"{type(exc).__name__}: {exc}")

    return {
        "ok": False,
        "code": "network_error",
        "message": f"无法连接 Hugging Face（{last_err or '网络超时'}）。",
        "endpoint": probe_urls[-1] if probe_urls else "",
        "repo_id": eff_repo,
    }


def _configure_hf_cache_env(target_dir: pathlib.Path, token: str | None) -> dict[str, str | None]:
    target_dir.mkdir(parents=True, exist_ok=True)
    keys = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_TOKEN")
    prev = {k: os.environ.get(k) for k in keys}
    os.environ["HF_HOME"] = str(target_dir)
    os.environ["HF_HUB_CACHE"] = str(target_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(target_dir)
    if token:
        os.environ["HF_TOKEN"] = token
    return prev


def _restore_env(prev: dict[str, str | None]) -> None:
    for k, v in prev.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


class MuScriptorTranscriber:
    """MuScriptor Medium 条件多乐器转写器（默认 ``instruments=["acoustic_piano"]``）。"""

    name = "MuScriptor Medium"
    key = "muscriptor_medium"
    _variant = "medium"

    def __init__(self, model_manager: Any = None) -> None:
        from ..model_manager import default_model_manager  # noqa: PLC0415

        self._mm = model_manager or default_model_manager()

    def transcribe(
        self,
        audio_path: str | pathlib.Path,
        out_path: str | pathlib.Path,
        params: Any,
        progress_cb: ProgressCb | None = None,
        cancel_cb: CancelCb | None = None,
    ) -> MidiProject:
        src = pathlib.Path(audio_path)
        if not src.exists():
            raise TranscriptionError(f"音频不存在：{src}")
        out = pathlib.Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消转写")

        raw_inst = getattr(params, "muscriptor_instruments", DEFAULT_INSTRUMENTS)
        if raw_inst is None:
            instruments = list(DEFAULT_INSTRUMENTS)
        else:
            instruments = [str(x).strip() for x in raw_inst if str(x).strip()]
        device, _note = resolve_device(getattr(params, "device", "auto"))
        engine_key = self.key
        variant = self._variant

        def _frame_fallback(
            windows: list[tuple[float, float]],
            audio_src: pathlib.Path,
            run_device: str,
        ) -> list[MidiNote]:
            if not windows:
                return []
            import numpy as np  # noqa: PLC0415
            import soundfile as sf  # noqa: PLC0415
            from ..transcription import TranscribeParams, TranskunTranscriber  # noqa: PLC0415
            from .bytedance_hr import ByteDanceHrTranscriber  # noqa: PLC0415

            # 严格 8GB 显存守门：加载帧级模型前先彻底释放 MuScriptor
            self._mm.unload(engine_key)
            empty_cache()

            if find_model_weight("bytedance_hr") is not None:
                fb_key = "bytedance_hr"
                fb_engine: Any = ByteDanceHrTranscriber(model_manager=self._mm)
            else:
                fb_key = "transkun"
                fb_engine = TranskunTranscriber(model_manager=self._mm)

            try:
                try:
                    audio_arr, audio_sr = decode_float(audio_src, sample_rate=44100, channels=2)
                except Exception:  # noqa: BLE001
                    audio_arr, audio_sr = decode_float(audio_src, sample_rate=16000, channels=1)
                if audio_arr.ndim == 1:
                    audio_arr = audio_arr[None, :]
                total_samples = int(audio_arr.shape[1])
                audio_dur = total_samples / float(audio_sr)

                # 合并间隔 <= 0.5s 的相邻空洞区间，保留原始 windows 用于精确裁切
                raw_spans = sorted((max(0.0, float(a)), min(audio_dur, float(b))) for a, b in windows if b > a)
                if not raw_spans:
                    return []
                merged_spans: list[list[float]] = []
                for a, b in raw_spans:
                    if merged_spans and a - merged_spans[-1][1] <= 0.5:
                        merged_spans[-1][1] = max(merged_spans[-1][1], b)
                    else:
                        merged_spans.append([a, b])

                fb_params = TranscribeParams(
                    device=run_device,
                    segment_size=float(getattr(params, "segment_size", 16.0)),
                    segment_hop=max(float(getattr(params, "segment_hop", 8.0)), 8.0),
                )
                recovered_notes: list[MidiNote] = []

                with tempfile.TemporaryDirectory(prefix="ms_fb_") as td:
                    td_path = pathlib.Path(td)
                    for idx, (sp_start, sp_end) in enumerate(merged_spans):
                        if cancel_cb is not None and cancel_cb():
                            raise TaskCancelled("用户取消转写")
                        if progress_cb:
                            progress_cb(
                                0.96 + 0.03 * (idx / max(1, len(merged_spans))),
                                f"高密段落帧级补洞 ({idx + 1}/{len(merged_spans)}: {sp_start:.0f}-{sp_end:.0f}s)...",
                            )
                        pad_start = max(0.0, sp_start - 0.5)
                        pad_end = min(audio_dur, sp_end + 0.5)
                        s_i = max(0, int(round(pad_start * audio_sr)))
                        e_i = min(total_samples, int(round(pad_end * audio_sr)))
                        if e_i <= s_i:
                            continue
                        seg_wav = td_path / f"seg_{idx}.wav"
                        seg_mid = td_path / f"seg_{idx}.mid"
                        # (channels, samples) -> (samples, channels)
                        sf.write(str(seg_wav), np.asarray(audio_arr[:, s_i:e_i].T, dtype=np.float32), audio_sr, subtype="FLOAT")
                        seg_proj = fb_engine.transcribe(seg_wav, seg_mid, fb_params, progress_cb=None, cancel_cb=cancel_cb)
                        for tr in seg_proj.tracks:
                            for n in tr.notes:
                                g_start = float(n.start) + pad_start
                                g_end = float(n.end) + pad_start
                                # 仅保留起音落在本帧级补洞目标窗口内的音符
                                owner_end = None
                                for w0, w1 in raw_spans:
                                    if w0 - 0.005 <= g_start < w1:
                                        owner_end = w1
                                        break
                                if owner_end is None:
                                    continue
                                g_end = max(g_start + 0.012, min(owner_end + 0.30, g_end))
                                vel = max(1, min(127, int(n.velocity)))
                                recovered_notes.append(
                                    MidiNote(
                                        start=g_start,
                                        end=g_end,
                                        pitch=int(n.pitch),
                                        velocity=vel,
                                    )
                                )
                log.info(
                    "MuScriptor 二级帧级补洞完成（引擎=%s）：覆盖 %d 段高密空白/卡死窗，补入 %d 个音符",
                    fb_key,
                    len(merged_spans),
                    len(recovered_notes),
                )
                return recovered_notes
            finally:
                self._mm.unload(fb_key)
                empty_cache()

        def _verify_reference(
            audio_src: pathlib.Path,
            run_device: str,
        ) -> list[MidiNote]:
            from ..transcription import TranscribeParams, TranskunTranscriber  # noqa: PLC0415

            # 严格 8GB 显存守门：加载声学双校参考模型前先彻底释放 MuScriptor
            self._mm.unload(engine_key)
            empty_cache()

            ref_engine = TranskunTranscriber(model_manager=self._mm)
            try:
                ref_params = TranscribeParams(
                    device=run_device,
                    segment_size=float(getattr(params, "segment_size", 16.0)),
                    segment_hop=max(float(getattr(params, "segment_hop", 8.0)), 8.0),
                )
                with tempfile.TemporaryDirectory(prefix="ms_ref_") as td:
                    ref_mid = pathlib.Path(td) / "ref.mid"
                    if progress_cb:
                        progress_cb(0.93, "执行声学防漏防错双校...")
                    ref_proj = ref_engine.transcribe(
                        audio_src, ref_mid, ref_params, progress_cb=None, cancel_cb=cancel_cb
                    )
                ref_notes: list[MidiNote] = []
                for tr in ref_proj.tracks:
                    if getattr(tr, "is_drum", False):
                        continue
                    for n in tr.notes:
                        ref_notes.append(
                            MidiNote(
                                start=float(n.start),
                                end=float(n.end),
                                pitch=int(n.pitch),
                                velocity=max(1, min(127, int(n.velocity))),
                            )
                        )
                return ref_notes
            finally:
                self._mm.unload("transkun")
                empty_cache()

        token = load_hf_token()
        cache_dir = muscriptor_large_model_dir() if variant == "large" else muscriptor_model_dir()
        prev_env = _configure_hf_cache_env(cache_dir, token)
        try:
            try:
                model = self._mm.load_muscriptor(device=device, progress=progress_cb, variant=variant)
            except ModelLoadError as exc:
                if is_gpu_device(device) and is_oom_error(exc):
                    log.warning("MuScriptor 加载显存不足，回退 CPU：%s", mask_secret(str(exc)))
                    self._mm.unload(engine_key)
                    empty_cache()
                    device = "cpu"
                    model = self._mm.load_muscriptor(device="cpu", progress=progress_cb, variant=variant)
                else:
                    raise

            if progress_cb:
                inst_label = ", ".join(instruments) if instruments else "自动识别全乐器"
                progress_cb(0.25, f"{self.name} 转写中（条件乐器：{inst_label}）")

            try:
                midi_bytes = self._invoke_model(
                    model,
                    src,
                    instruments=instruments,
                    progress_cb=progress_cb,
                    cancel_cb=cancel_cb,
                    frame_fallback_cb=lambda wins, s: _frame_fallback(wins, s, device),
                    verify_reference_cb=lambda s: _verify_reference(s, device),
                )
            except TaskCancelled:
                raise
            except Exception as exc:
                if is_gpu_device(device) and is_oom_error(exc):
                    log.warning("MuScriptor CUDA OOM，自动回退 CPU：%s", mask_secret(str(exc)))
                    model = None
                    self._mm.unload(engine_key)
                    empty_cache()
                    cpu_model = self._mm.load_muscriptor(device="cpu", progress=None, variant=variant)
                    midi_bytes = self._invoke_model(
                        cpu_model,
                        src,
                        instruments=instruments,
                        progress_cb=progress_cb,
                        cancel_cb=cancel_cb,
                        frame_fallback_cb=lambda wins, s: _frame_fallback(wins, s, "cpu"),
                        verify_reference_cb=lambda s: _verify_reference(s, "cpu"),
                    )
                else:
                    log.exception("MuScriptor 推理失败")
                    raise TranscriptionError(f"MuScriptor 推理失败：{mask_secret(str(exc))}") from exc
        finally:
            _restore_env(prev_env)

        tmp_mid = out.with_name(f".{out.name}.{os.getpid()}.tmp.mid")
        try:
            if isinstance(midi_bytes, (bytes, bytearray)):
                tmp_mid.write_bytes(bytes(midi_bytes))
                os.replace(tmp_mid, out)
                project = MidiProject.load(out)
                project.name = out.stem
            elif isinstance(midi_bytes, MidiProject):
                midi_bytes.save(out)
                project = midi_bytes
            else:
                raise TranscriptionError("MuScriptor 返回了未知类型的 MIDI 输出")
            for tr in project.tracks:
                if not tr.source:
                    tr.source = self.key
        finally:
            tmp_mid.unlink(missing_ok=True)

        if progress_cb:
            progress_cb(1.0, "转写完成")
        return project

    @staticmethod
    def _parse_truncated_seeks(caught: list[warnings.WarningMessage]) -> list[float]:
        seeks: list[float] = []
        seen: set[float] = set()
        pat = re.compile(r"seek=([0-9]+(?:\.[0-9]+)?)s\)\s+did not emit EOS within\s+\d+\s+tokens")
        for w in caught:
            m = pat.search(str(w.message))
            if not m:
                continue
            val = round(float(m.group(1)), 3)
            if val not in seen:
                seen.add(val)
                seeks.append(val)
        return sorted(seeks)

    @staticmethod
    def _midi_bytes_to_project(
        midi_bytes: bytes,
        name: str = "muscriptor",
        source: str = "muscriptor_medium",
    ) -> MidiProject:
        with tempfile.TemporaryDirectory(prefix="ms_parse_") as td:
            p = pathlib.Path(td) / "chunk.mid"
            p.write_bytes(bytes(midi_bytes))
            proj = MidiProject.load(p)
            proj.name = name
            for tr in proj.tracks:
                if not tr.source:
                    tr.source = source
            return proj

    @staticmethod
    def _load_mono_16k(model: Any, src: pathlib.Path):
        import torch  # noqa: PLC0415

        def _normalize_2d(tensor_like: Any) -> Any:
            t = torch.as_tensor(tensor_like, dtype=torch.float32)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            elif t.ndim > 2:
                t = t.reshape(-1, t.shape[-1])
            if t.shape[0] > 1:
                t = t.mean(dim=0, keepdim=True)
            return t

        if src.is_file():
            try:
                data, _sr = decode_float(src, sample_rate=16000, channels=1)
                return _normalize_2d(data)
            except Exception:  # noqa: BLE001
                pass
        if hasattr(model, "_load_wav"):
            return _normalize_2d(model._load_wav(str(src), None))
        raise TranscriptionError(f"无法读取音频用于高密分段补全：{src}")

    @staticmethod
    def _compute_energy_thresholds(wav_1d: Any, sr: int = 16000) -> tuple[float, float]:
        import numpy as np  # noqa: PLC0415

        arr = np.asarray(wav_1d, dtype=np.float32).reshape(-1)
        chunk_samples = max(1, int(round(5.0 * sr)))
        rms_list: list[float] = []
        for pos in range(0, arr.size, chunk_samples):
            seg = arr[pos : pos + chunk_samples]
            if seg.size >= sr:
                rms_list.append(float(np.sqrt(np.mean(np.square(seg, dtype=np.float32)))))
        song_rms = float(np.percentile(rms_list, 75)) if rms_list else 0.0
        active_rms = max(0.012, song_rms * 0.12)
        loud_rms = max(0.025, song_rms * 0.25)
        return active_rms, loud_rms

    @staticmethod
    def _compute_song_rms(wav_1d: Any, sr: int = 16000) -> float:
        import numpy as np  # noqa: PLC0415

        arr = np.asarray(wav_1d, dtype=np.float32).reshape(-1)
        chunk_samples = max(1, int(round(5.0 * sr)))
        rms_list: list[float] = []
        for pos in range(0, arr.size, chunk_samples):
            seg = arr[pos : pos + chunk_samples]
            if seg.size >= sr:
                rms_list.append(float(np.sqrt(np.mean(np.square(seg, dtype=np.float32)))))
        return float(np.percentile(rms_list, 75)) if rms_list else 0.0

    @staticmethod
    def _detect_acoustic_onsets(wav_1d: Any, sr: int = 16000):
        import numpy as np  # noqa: PLC0415

        arr = np.asarray(wav_1d, dtype=np.float32).reshape(-1)
        n_fft = 512
        hop = 160
        if arr.size < n_fft:
            return np.array([], dtype=np.float64)

        win = np.hanning(n_fft).astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(arr, n_fft)[::hop]
        if frames.shape[0] < 3:
            return np.array([], dtype=np.float64)

        mag = np.abs(np.fft.rfft(frames * win, axis=1))
        log_mag = np.log1p(10.0 * mag)
        flux = np.maximum(0.0, np.diff(log_mag, axis=0, prepend=log_mag[:1])).mean(axis=1)

        pad = 15
        fp = np.pad(flux, pad, mode="edge")
        med = np.median(np.lib.stride_tricks.sliding_window_view(fp, 2 * pad + 1), axis=1)
        thr = med + max(0.08, float(np.percentile(flux, 75)) * 0.65)

        peaks: list[float] = []
        last = -10
        for i in range(1, flux.size - 1):
            if flux[i] > thr[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
                if i - last >= 4:
                    peaks.append(i * hop / float(sr))
                    last = i
        return np.array(peaks, dtype=np.float64)

    @staticmethod
    def _truncate_cross_boundary_tails(notes_list: list[MidiNote], w0: float) -> None:
        for n in notes_list:
            if n.start < w0 - 0.005 and n.end > w0 + 1.2 and (n.end - n.start) >= 2.5:
                n.end = min(n.end, w0 + 0.25)

    @staticmethod
    def _extract_pitch_energy_from_spec(spec: Any, freqs: Any, sr: int) -> Any:
        import numpy as np  # noqa: PLC0415

        df = float(freqs[1] - freqs[0]) if freqs.size > 1 else float(sr) / 4096.0
        max_bin = spec.shape[1] - 1
        e_f0 = np.zeros((88, spec.shape[0]), dtype=np.float32)
        e_h2 = np.zeros((88, spec.shape[0]), dtype=np.float32)
        for idx in range(88):
            midi_p = 21 + idx
            f0 = 440.0 * (2.0 ** ((midi_p - 69) / 12.0))
            lo = max(1, int(math.floor(f0 * 0.978 / df)))
            hi = min(max_bin, int(math.ceil(f0 * 1.022 / df)))
            if hi < lo:
                b = max(1, min(max_bin, int(round(f0 / df))))
                lo = b
                hi = b
            e_f0[idx] = np.max(spec[:, lo : hi + 1], axis=1)

            f2 = f0 * 2.0
            if f2 < sr * 0.48:
                lo2 = max(1, int(math.floor(f2 * 0.978 / df)))
                hi2 = min(max_bin, int(math.ceil(f2 * 1.022 / df)))
                if hi2 < lo2:
                    b2 = max(1, min(max_bin, int(round(f2 / df))))
                    lo2 = b2
                    hi2 = b2
                e_h2[idx] = np.max(spec[:, lo2 : hi2 + 1], axis=1)

        e_mat = np.zeros_like(e_f0)
        for idx in range(88):
            p = 21 + idx
            if p < 40:
                e_mat[idx] = 0.55 * e_f0[idx] + 0.45 * np.minimum(e_h2[idx], e_f0[idx] * 3.0 + 0.15 * e_h2[idx])
            elif p < 52:
                e_mat[idx] = 0.75 * e_f0[idx] + 0.25 * e_h2[idx]
            else:
                e_mat[idx] = e_f0[idx]
        return e_mat

    @classmethod
    def _compute_acoustic_features(cls, wav_1d: Any, sr: int = 16000, hop: int = 160) -> dict[str, Any]:
        """一次计算窄带能量、分三频带归一化能量、长/短窗起音跃升与 4096-FFT 幅值谱。"""
        import numpy as np  # noqa: PLC0415

        arr = np.asarray(wav_1d, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            z = np.zeros((88, 1), dtype=np.float32)
            return {
                "e_rel": z,
                "e_band_rel": z,
                "e_jump": z,
                "e_jump_short": z,
                "spec": np.zeros((1, 2049), dtype=np.float32),
                "freqs": np.fft.rfftfreq(4096, d=1.0 / float(sr)),
            }

        def _stft_mag(n_fft: int):
            n_frames = max(1, (arr.size - 1) // hop + 1)
            padded = np.pad(arr, (n_fft // 2, n_fft // 2), mode="constant")
            if padded.size < n_fft:
                padded = np.pad(padded, (0, n_fft - padded.size), mode="constant")
            win = np.hanning(n_fft).astype(np.float32)
            frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:n_frames]
            if frames.shape[0] == 0:
                return np.zeros((1, n_fft // 2 + 1), dtype=np.float32), np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
            spec_m = np.abs(np.fft.rfft(frames * win[None, :], axis=1)).astype(np.float32)
            freqs_m = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
            return spec_m, freqs_m

        spec_4096, freqs_4096 = _stft_mag(4096)
        e_mat = cls._extract_pitch_energy_from_spec(spec_4096, freqs_4096, sr)
        frame_max = np.max(e_mat, axis=0) + 1e-9
        e_rel = e_mat / frame_max[None, :]

        # 分低/中/高三频带归一化（高频采用更高底噪地板，避免把混音/气音微弱能量放大成高频幻觉）
        e_band_rel = e_rel.copy()
        for lo_idx, hi_idx, floor_ratio in ((0, 27, 0.12), (27, 55, 0.12), (55, 88, 0.28)):
            band_max = np.max(e_mat[lo_idx:hi_idx], axis=0, keepdims=True)
            band_denom = np.maximum(band_max, floor_ratio * frame_max[None, :]) + 1e-9
            e_band_rel[lo_idx:hi_idx] = np.maximum(
                e_rel[lo_idx:hi_idx],
                e_mat[lo_idx:hi_idx] / band_denom,
            )

        if e_mat.shape[1] > 3:
            e_prev = np.pad(e_mat[:, :-3], ((0, 0), (3, 0)), mode="edge")
        else:
            e_prev = e_mat
        e_jump = np.maximum(0.0, e_mat - e_prev) / frame_max[None, :]

        # 短窗 1024（64ms）用于捕捉延音踏板下的瞬时击键跃升，避免 256ms 宽窗将 jump 抹成 0
        spec_1024, freqs_1024 = _stft_mag(1024)
        e_short = cls._extract_pitch_energy_from_spec(spec_1024, freqs_1024, sr)
        short_max = np.max(e_short, axis=0) + 1e-9
        if e_short.shape[1] > 3:
            e_short_prev = np.pad(e_short[:, :-3], ((0, 0), (3, 0)), mode="edge")
        else:
            e_short_prev = e_short
        e_jump_short = np.maximum(0.0, e_short - e_short_prev) / short_max[None, :]

        return {
            "e_rel": e_rel,
            "e_band_rel": e_band_rel,
            "e_jump": e_jump,
            "e_jump_short": e_jump_short,
            "spec": spec_4096,
            "freqs": freqs_4096,
        }

    @classmethod
    def _compute_pitch_energy_matrix(cls, wav_1d: Any, sr: int = 16000, hop: int = 160):
        feats = cls._compute_acoustic_features(wav_1d, sr=sr, hop=hop)
        return feats["e_rel"], feats["e_jump"]

    @staticmethod
    def _local_harmonic_snr_db(
        spec: Any,
        freqs: Any,
        pitch: int,
        start: float,
        end: float,
        *,
        sr: int = 16000,
        hop: int = 160,
    ) -> float:
        import numpy as np  # noqa: PLC0415

        if spec.shape[0] == 0 or freqs.size == 0:
            return 0.0
        n_t = spec.shape[0]
        t0 = max(0, min(n_t - 1, int(math.floor((start - 0.01) * sr / hop))))
        t1 = max(t0 + 1, min(n_t, int(math.ceil(min(end, start + 0.15) * sr / hop))))
        win_spec = np.max(spec[t0:t1], axis=0)
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))

        sig_vals: list[float] = []
        f0_val = 0.0
        nyq = float(freqs[-1])
        tol_lo, tol_hi = (0.97, 1.03) if pitch < 48 else (0.975, 1.025)
        for mult in (1.0, 2.0, 3.0):
            target_f = f0 * mult
            if target_f >= nyq * 0.95:
                continue
            band_mask = (freqs >= target_f * tol_lo) & (freqs <= target_f * tol_hi)
            if bool(band_mask.any()):
                val = float(np.max(win_spec[band_mask]))
                sig_vals.append(val)
                if mult == 1.0:
                    f0_val = val

        if not sig_vals:
            return -20.0
        sig_power = float(np.mean(np.square(sig_vals)))

        bg_mask = ((freqs >= max(30.0, f0 * 0.65)) & (freqs <= f0 * 0.88)) | (
            (freqs >= f0 * 1.12) & (freqs <= min(nyq, f0 * 1.45))
        )
        if bool(bg_mask.any()):
            noise_floor = float(np.median(win_spec[bg_mask]) ** 2)
        else:
            noise_floor = float(np.median(win_spec) ** 2)
        noise_floor = max(noise_floor, 1e-12)
        snr_harm_db = 10.0 * math.log10(max(sig_power, 1e-12) / noise_floor)
        snr_f0_db = 10.0 * math.log10(max(f0_val * f0_val, 1e-12) / noise_floor)
        if pitch >= 45 or snr_f0_db < -3.0:
            return min(snr_harm_db, snr_f0_db + 3.0)
        return snr_harm_db

    @staticmethod
    def _note_acoustic_score(
        e_rel: Any,
        e_jump: Any,
        pitch: int,
        start: float,
        end: float,
        *,
        sr: int = 16000,
        hop: int = 160,
    ) -> tuple[float, float]:
        import numpy as np  # noqa: PLC0415

        if pitch < 21 or pitch > 108 or e_rel.shape[1] == 0:
            return 0.0, 0.0
        n_t = e_rel.shape[1]
        p_idx = pitch - 21
        f0 = max(0, min(n_t - 1, int(round((start - 0.02) * sr / hop))))
        f1 = max(f0 + 1, min(n_t, int(round((min(end, start + 0.14) + 0.02) * sr / hop))))
        rel = float(np.max(e_rel[p_idx, f0:f1]))

        j0 = max(0, min(n_t - 1, int(round((start - 0.02) * sr / hop))))
        j1 = max(j0 + 1, min(n_t, int(round((start + 0.06) * sr / hop))))
        jump = float(np.max(e_jump[p_idx, j0:j1]))
        return rel, jump

    @staticmethod
    def _align_chunk_timing(
        notes: list[MidiNote],
        wav_1d: Any,
        *,
        sr: int = 16000,
        chunk_len: float = 5.0,
        ref_notes: list[MidiNote] | None = None,
    ) -> tuple[list[MidiNote], list[tuple[float, int]]]:
        import numpy as np  # noqa: PLC0415

        arr = np.asarray(wav_1d, dtype=np.float32).reshape(-1)
        if arr.size < 512 or not notes:
            return [MidiNote(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity) for n in notes], []

        hop = 160
        n_fft = 512
        win = np.hanning(n_fft).astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(arr, n_fft)[::hop]
        if frames.shape[0] < 3:
            return [MidiNote(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity) for n in notes], []

        mag = np.abs(np.fft.rfft(frames * win, axis=1))
        log_mag = np.log1p(10.0 * mag)
        flux = np.maximum(0.0, np.diff(log_mag, axis=0, prepend=log_mag[:1])).mean(axis=1)
        flux = np.maximum(0.0, flux - np.median(flux))

        dur = arr.size / float(sr)
        num_chunks = max(1, int(math.ceil(dur / chunk_len)))
        chunk_notes: list[list[MidiNote]] = [[] for _ in range(num_chunks)]
        for n in notes:
            c_idx = max(0, min(num_chunks - 1, int(max(0.0, n.start) // chunk_len)))
            chunk_notes[c_idx].append(n)

        ref_chunks: list[list[MidiNote]] = [[] for _ in range(num_chunks)]
        if ref_notes:
            for rn in ref_notes:
                c_idx = max(0, min(num_chunks - 1, int(max(0.0, rn.start) // chunk_len)))
                ref_chunks[c_idx].append(rn)

        aligned: list[MidiNote] = []
        shifts: list[tuple[float, int]] = []
        k_midi = np.array([0.2, 0.6, 1.0, 0.6, 0.2], dtype=np.float32)
        k_ref = np.array([0.25, 0.5, 0.25], dtype=np.float32)

        for c_idx in range(num_chunks):
            t0 = c_idx * chunk_len
            t1 = min(dur, t0 + chunk_len)
            wn = chunk_notes[c_idx]
            if len(wn) < 6:
                aligned.extend(MidiNote(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity) for n in wn)
                continue

            f_start = max(0, int(round(t0 * sr / hop)))
            f_end = min(flux.size, int(round(t1 * sr / hop)))
            n_bins = int(round((t1 - t0) * sr / hop))
            if n_bins < 80:
                aligned.extend(MidiNote(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity) for n in wn)
                continue

            rc = ref_chunks[c_idx]
            if len(rc) >= 4:
                target_env = np.zeros(n_bins, dtype=np.float32)
                for rn in rc:
                    b = int(round((rn.start - t0) * sr / hop))
                    if 0 <= b < n_bins:
                        target_env[b] += 1.0
                target_s = np.convolve(target_env, k_midi, mode="same")
            elif f_end > f_start:
                seg_flux = flux[f_start:f_end]
                if seg_flux.size < n_bins:
                    seg_flux = np.pad(seg_flux, (0, n_bins - seg_flux.size))
                else:
                    seg_flux = seg_flux[:n_bins]
                target_s = np.convolve(seg_flux, k_ref, mode="same")
            else:
                aligned.extend(MidiNote(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity) for n in wn)
                continue

            midi_env = np.zeros(n_bins, dtype=np.float32)
            for n in wn:
                b = int(round((n.start - t0) * sr / hop))
                if 0 <= b < n_bins:
                    midi_env[b] += 1.0
            midi_s = np.convolve(midi_env, k_midi, mode="same")

            zero_score = float(np.dot(target_s, midi_s))
            best_lag = 0
            best_score = zero_score
            for lag in range(-12, 13):
                if lag == 0:
                    continue
                if lag > 0:
                    sc = float(np.dot(target_s[:-lag], midi_s[lag:]))
                else:
                    sc = float(np.dot(target_s[-lag:], midi_s[:lag]))
                if sc > best_score:
                    best_score = sc
                    best_lag = lag

            if abs(best_lag) >= 3 and best_score >= max(1e-6, zero_score * 1.18):
                shift = -best_lag * 0.01
                shifts.append((t0, int(round(shift * 1000))))
                for n in wn:
                    ns = max(0.0, n.start + shift)
                    ne = max(ns + 0.015, n.end + shift)
                    aligned.append(MidiNote(start=ns, end=ne, pitch=n.pitch, velocity=n.velocity))
            else:
                aligned.extend(MidiNote(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity) for n in wn)

        return aligned, shifts

    @classmethod
    def _cross_verify_with_reference(
        cls,
        mus_notes: list[MidiNote],
        ref_notes: list[MidiNote],
        wav_np: Any,
        *,
        sr: int = 16000,
        skip_windows: list[tuple[float, float]] | None = None,
    ) -> tuple[list[MidiNote], dict[str, int]]:
        import numpy as np  # noqa: PLC0415

        if not ref_notes:
            return mus_notes, {"aligned_windows": 0, "matched": 0, "kept_mus": len(mus_notes), "pruned": 0, "rescued": 0}

        arr = np.asarray(wav_np, dtype=np.float32).reshape(-1)
        dur = arr.size / float(sr) if arr.size else max((n.end for n in mus_notes + ref_notes), default=5.0)
        feats = cls._compute_acoustic_features(arr, sr=sr, hop=160)
        e_rel = feats["e_rel"]
        e_band_rel = feats["e_band_rel"]
        e_jump = feats["e_jump"]
        e_jump_short = feats["e_jump_short"]
        spec = feats["spec"]
        freqs = feats["freqs"]

        aligned, shifts = cls._align_chunk_timing(mus_notes, arr, sr=sr, chunk_len=5.0, ref_notes=ref_notes)
        chunk_len = 5.0
        num_chunks = max(1, int(math.ceil(dur / chunk_len)))
        skips = list(skip_windows or [])

        def _in_skip(t_val: float) -> bool:
            return any(s0 - 0.005 <= t_val < s1 for s0, s1 in skips)

        final: list[MidiNote] = []
        matched_cnt = 0
        kept_mus_only = 0
        pruned_cnt = 0
        rescued_cnt = 0

        mus_active: list[MidiNote] = []
        for mn in aligned:
            if _in_skip(mn.start):
                final.append(mn)
                kept_mus_only += 1
            else:
                mus_active.append(mn)
        ref_active = [rn for rn in ref_notes if not _in_skip(rn.start)]

        # 1) 全曲按同音高 ±65ms 全局最近一对一匹配（彻底消除 5.0s 硬切窗边界失配）
        mus_by_pitch: dict[int, list[int]] = {}
        ref_by_pitch: dict[int, list[int]] = {}
        for i, mn in enumerate(mus_active):
            mus_by_pitch.setdefault(mn.pitch, []).append(i)
        for j, rn in enumerate(ref_active):
            ref_by_pitch.setdefault(rn.pitch, []).append(j)

        cand_pairs: list[tuple[float, int, int]] = []
        for p, m_idxs in mus_by_pitch.items():
            r_idxs = ref_by_pitch.get(p)
            if not r_idxs:
                continue
            for mi in m_idxs:
                ms = mus_active[mi].start
                for ri in r_idxs:
                    d = abs(ms - ref_active[ri].start)
                    if d < 0.066:
                        cand_pairs.append((d, mi, ri))
        cand_pairs.sort(key=lambda x: x[0])

        used_m = [False] * len(mus_active)
        used_r = [False] * len(ref_active)
        m_matched: list[MidiNote] = []
        win_mus_cnt = [0] * num_chunks
        win_ref_cnt = [0] * num_chunks
        win_match_cnt = [0] * num_chunks
        for mn in mus_active:
            c_idx = max(0, min(num_chunks - 1, int(max(0.0, mn.start) // chunk_len)))
            win_mus_cnt[c_idx] += 1
        for rn in ref_active:
            c_idx = max(0, min(num_chunks - 1, int(max(0.0, rn.start) // chunk_len)))
            win_ref_cnt[c_idx] += 1

        for _d, mi, ri in cand_pairs:
            if used_m[mi] or used_r[ri]:
                continue
            used_m[mi] = True
            used_r[ri] = True
            mn = mus_active[mi]
            tn = ref_active[ri]
            st = tn.start if abs(mn.start - tn.start) > 0.018 else 0.5 * (mn.start + tn.start)
            en = max(st + 0.015, mn.end + (st - mn.start))
            matched_n = MidiNote(start=st, end=en, pitch=mn.pitch, velocity=mn.velocity)
            m_matched.append(matched_n)
            c_idx = max(0, min(num_chunks - 1, int(max(0.0, st) // chunk_len)))
            win_match_cnt[c_idx] += 1
            matched_cnt += 1

        final.extend(m_matched)

        # 按 5s 窗判定是否存在严重多乐器/非钢琴强错音冲突（low_agree）
        win_low_agree = []
        for c_idx in range(num_chunks):
            wf1 = (2.0 * win_match_cnt[c_idx]) / float(max(1, win_mus_cnt[c_idx] + win_ref_cnt[c_idx]))
            win_low_agree.append(win_ref_cnt[c_idx] >= 10 and wf1 < 0.45)

        kept_by_pitch: dict[int, list[MidiNote]] = {}
        for kn in final:
            kept_by_pitch.setdefault(kn.pitch, []).append(kn)

        # 2) m_only（MuScriptor 独有音符）：基于局域谐波 SNR + 分频带能量保留真实钢琴声部，仅删真幻觉
        m_only = [mus_active[i] for i in range(len(mus_active)) if not used_m[i]]
        for mn in m_only:
            c_idx = max(0, min(num_chunks - 1, int(max(0.0, mn.start) // chunk_len)))
            low_agree = win_low_agree[c_idx]
            rel, jump_long = cls._note_acoustic_score(e_rel, e_jump, mn.pitch, mn.start, mn.end, sr=sr, hop=160)
            band_rel, jump_short = cls._note_acoustic_score(e_band_rel, e_jump_short, mn.pitch, mn.start, mn.end, sr=sr, hop=160)
            jump_s = max(jump_long, jump_short)
            snr_db = cls._local_harmonic_snr_db(spec, freqs, mn.pitch, mn.start, mn.end, sr=sr, hop=160)

            has_sub_harmonic = any(
                any(abs(ex.start - mn.start) <= 0.030 for ex in kept_by_pitch.get(mn.pitch - delta, []))
                for delta in (12, 19, 24)
            )
            if low_agree:
                if mn.pitch >= 84 and (rel < 0.22 or snr_db < 12.0 or has_sub_harmonic):
                    pruned_cnt += 1
                    continue
                keep = (
                    (snr_db >= 12.0 and band_rel >= 0.16 and rel >= 0.12)
                    or (rel >= 0.30 and jump_s >= 0.06 and snr_db >= 8.0)
                )
            else:
                if mn.velocity < 16:
                    pruned_cnt += 1
                    continue
                if mn.pitch >= 84 and rel < 0.14:
                    pruned_cnt += 1
                    continue
                if mn.pitch >= 84 and has_sub_harmonic and snr_db < 10.5 and band_rel < 0.25:
                    pruned_cnt += 1
                    continue
                near_same = any(
                    0.0 < mn.start - ex.start <= 0.14
                    for ex in kept_by_pitch.get(mn.pitch, [])
                )
                if near_same and jump_s < 0.04:
                    keep = rel >= 0.40 and snr_db >= 14.0 and mn.velocity >= 42
                else:
                    keep = (
                        (snr_db >= 11.0 and band_rel >= 0.10)
                        or (band_rel >= 0.18 and snr_db >= 9.0)
                        or (rel >= 0.25 and snr_db >= 7.0)
                    )

            if keep:
                final.append(mn)
                kept_by_pitch.setdefault(mn.pitch, []).append(mn)
                kept_mus_only += 1
            else:
                pruned_cnt += 1

        # 3) t_only（参考模型检出但 MuScriptor 漏掉的音符）：打通弱音、高音与踏板重击无 jump 救援通道
        t_only = [ref_active[i] for i in range(len(ref_active)) if not used_r[i]]
        for tn in t_only:
            if tn.velocity < 22 or (tn.end - tn.start) < 0.022:
                continue
            c_idx = max(0, min(num_chunks - 1, int(max(0.0, tn.start) // chunk_len)))
            low_agree = win_low_agree[c_idx]
            rel, jump_long = cls._note_acoustic_score(e_rel, e_jump, tn.pitch, tn.start, tn.end, sr=sr, hop=160)
            band_rel, jump_short = cls._note_acoustic_score(e_band_rel, e_jump_short, tn.pitch, tn.start, tn.end, sr=sr, hop=160)
            jump_s = max(jump_long, jump_short)
            snr_db = cls._local_harmonic_snr_db(spec, freqs, tn.pitch, tn.start, tn.end, sr=sr, hop=160)

            if tn.pitch < 48:
                ok = (snr_db >= 7.5 and (band_rel >= 0.16 or rel >= 0.10)) or (rel >= 0.22 and snr_db >= 4.5)
                if tn.velocity < 36:
                    ok = ok and snr_db >= 9.5
            elif tn.pitch >= 84:
                if low_agree:
                    ok = tn.velocity >= 52 and rel >= 0.24 and jump_s >= 0.06 and snr_db >= 11.0
                else:
                    ok = tn.velocity >= 42 and rel >= 0.15 and (
                        (band_rel >= 0.30 and snr_db >= 9.5)
                        or (rel >= 0.20 and jump_s >= 0.045 and snr_db >= 8.0)
                    )
            else:
                if low_agree:
                    ok = rel >= 0.20 and snr_db >= 10.0 and jump_s >= 0.04
                else:
                    path_a = snr_db >= 7.5 and (band_rel >= 0.16 or rel >= 0.14) and jump_s >= 0.025
                    path_b = snr_db >= 9.5 and (rel >= 0.28 or band_rel >= 0.28)
                    ok = path_a or path_b
                if tn.velocity < 38:
                    ok = ok and snr_db >= 9.5 and (band_rel >= 0.18 or rel >= 0.16)
            if not ok:
                continue

            if tn.pitch >= 80 and tn.velocity < 62 and band_rel < 0.30:
                has_sub = any(
                    any(abs(ex.start - tn.start) <= 0.030 for ex in kept_by_pitch.get(tn.pitch - delta, []))
                    for delta in (12, 19, 24)
                )
                if has_sub:
                    continue

            oct_below = kept_by_pitch.get(tn.pitch - 12, [])
            if tn.velocity < 64 and rel < 0.30 and any(abs(ex.start - tn.start) <= 0.030 for ex in oct_below):
                continue
            if any(abs(ex.start - tn.start) <= 0.045 for ex in kept_by_pitch.get(tn.pitch, [])):
                continue

            rn = MidiNote(
                start=tn.start,
                end=tn.end,
                pitch=tn.pitch,
                velocity=max(26, min(115, int(tn.velocity))),
            )
            final.append(rn)
            kept_by_pitch.setdefault(rn.pitch, []).append(rn)
            rescued_cnt += 1

        final.sort(key=lambda n: (n.start, n.pitch))
        return final, {
            "aligned_windows": len(shifts),
            "matched": matched_cnt,
            "kept_mus": kept_mus_only,
            "pruned": pruned_cnt,
            "rescued": rescued_cnt,
        }

    @staticmethod
    def _window_issue(
        notes_in_win: list[MidiNote],
        win_wav_1d: Any,
        win_start: float,
        win_end: float,
        active_rms_thresh: float,
        loud_rms_thresh: float,
        *,
        sr: int = 16000,
        is_truncated: bool = False,
        all_notes: list[MidiNote] | None = None,
        acoustic_onsets: Any = None,
    ) -> str | None:
        if is_truncated:
            return "truncated"
        import numpy as np  # noqa: PLC0415

        win_dur = max(0.0, float(win_end) - float(win_start))
        if win_dur < 1.0:
            return None
        arr = np.asarray(win_wav_1d, dtype=np.float32).reshape(-1)
        win_rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float32)))) if arr.size else 0.0

        in_start_notes = sorted(
            (n for n in notes_in_win if win_start - 0.01 <= n.start < win_end),
            key=lambda x: x.start,
        )
        if win_rms >= active_rms_thresh and len(in_start_notes) == 0:
            return "empty"

        ac_arr = (
            np.asarray(acoustic_onsets, dtype=np.float64).reshape(-1)
            if acoustic_onsets is not None
            else np.array([], dtype=np.float64)
        )

        # 盲区 A：贴边卡死长墙 + 窗内提前截断/半段/跨段起音簇卡死检测
        stuck_dur = min(3.0, win_dur * 0.72)
        stuck_cnt = sum(
            1 for n in in_start_notes if (n.end - n.start) >= stuck_dur and n.end >= win_end - 0.15
        )
        distinct_onsets = len({round(n.start, 2) for n in in_start_notes})
        if stuck_cnt >= 12 or (
            stuck_cnt >= 8
            and stuck_cnt / max(1, len(in_start_notes)) >= 0.5
            and distinct_onsets <= 4
        ):
            return "stuck_wall"

        clusters: list[list[MidiNote]] = []
        for n in in_start_notes:
            if not clusters or n.start - clusters[-1][0].start > 0.06:
                clusters.append([n])
            else:
                clusters[-1].append(n)

        frozen_note_ids: set[int] = set()
        for cl in clusters:
            long_11 = [n for n in cl if (n.end - n.start) >= 1.1]
            if len(long_11) >= 8:
                frozen_note_ids.update(id(n) for n in long_11)
            long_25 = [n for n in cl if (n.end - n.start) >= 2.5]
            if len(long_25) >= 12:
                return "stuck_wall"
            long_20 = [n for n in cl if (n.end - n.start) >= 2.0]
            if len(long_11) >= 12 or len(long_20) >= 8:
                cl_start = cl[0].start
                med_end = float(np.median([n.end for n in long_11]))
                span_start = cl_start + 0.12
                span_end = min(float(win_end), med_end) - 0.08
                span = span_end - span_start
                if span >= 1.0:
                    inner_starts = sorted(
                        n.start for n in in_start_notes if span_start < n.start < span_end
                    )
                    pts = [span_start] + inner_starts + [span_end]
                    max_gap_pair = max(
                        ((pts[i], pts[i + 1]) for i in range(len(pts) - 1)),
                        key=lambda p: p[1] - p[0],
                    )
                    if max_gap_pair[1] - max_gap_pair[0] >= 1.0:
                        g0_sub, g1_sub = max_gap_pair
                        ac_in_gap = (
                            int(np.sum((ac_arr >= g0_sub) & (ac_arr < g1_sub)))
                            if ac_arr.size
                            else 0
                        )
                        si0 = max(0, int(round((g0_sub - win_start) * sr)))
                        si1 = min(arr.size, int(round((g1_sub - win_start) * sr)))
                        sub_rms_cl = (
                            float(np.sqrt(np.mean(np.square(arr[si0:si1], dtype=np.float32))))
                            if si1 > si0
                            else 0.0
                        )
                        if ac_in_gap >= 3 or (
                            span >= 1.8 and len(cl) >= 15 and sub_rms_cl >= loud_rms_thresh
                        ):
                            return "stuck_wall"

        # 盲区 C：高能量窗口声学落音数 vs MIDI 起音数骤降（如 110-115s/115-120s）
        if ac_arr.size > 0 and win_dur >= 2.0 and win_rms >= loud_rms_thresh:
            ac_cnt = int(np.sum((ac_arr >= win_start) & (ac_arr < win_end)))
            min_ac = 12 if win_dur >= 4.0 else 6
            midi_onsets = len({round(n.start * 20) for n in in_start_notes})
            if ac_cnt >= min_ac and (midi_onsets / float(ac_cnt)) < 0.60:
                return "onset_dropout"

        # 盲区 B：1.5s 无覆空白断层（排除假长条掩盖）+ 1.0s 高能量声学起音断层
        if win_dur >= 2.0 and arr.size > 0:
            cover_pool = all_notes if all_notes is not None else in_start_notes
            step = 0.5
            gap_len = 1.5
            g0 = float(win_start)
            positions: list[float] = []
            while g0 + gap_len <= float(win_end) + 1e-6:
                positions.append(g0)
                g0 += step
            tail_start = max(float(win_start), float(win_end) - gap_len)
            if not positions or abs(positions[-1] - tail_start) > 0.05:
                positions.append(tail_start)

            for s0 in positions:
                s1 = min(float(win_end), s0 + gap_len)
                if s1 - s0 < 1.45:
                    continue
                i0 = max(0, int(round((s0 - win_start) * sr)))
                i1 = min(arr.size, int(round((s1 - win_start) * sr)))
                if i1 <= i0:
                    continue
                sub = arr[i0:i1]
                sub_rms = float(np.sqrt(np.mean(np.square(sub, dtype=np.float32))))
                onset_cnt = sum(1 for n in in_start_notes if s0 - 1e-4 <= n.start < s1)
                if onset_cnt > 0:
                    continue
                cover_cnt = sum(
                    1
                    for n in cover_pool
                    if n.start < s1
                    and n.end > s0 + 0.25
                    and id(n) not in frozen_note_ids
                    and not ((n.end - n.start) >= stuck_dur and n.end >= win_end - 0.15)
                )
                if sub_rms >= loud_rms_thresh:
                    if cover_cnt <= 2:
                        return "gap_dropout"
                elif cover_cnt == 0 and sub_rms >= max(active_rms_thresh * 1.35, 0.015) and ac_arr.size > 0:
                    ac_weak = int(np.sum((ac_arr >= s0 + 0.05) & (ac_arr < s1 - 0.05)))
                    if ac_weak >= 3:
                        return "gap_dropout"

            if ac_arr.size > 0:
                pos10: list[float] = []
                g10 = float(win_start)
                while g10 + 1.0 <= float(win_end) + 1e-6:
                    pos10.append(g10)
                    g10 += 0.25
                tail10 = max(float(win_start), float(win_end) - 1.0)
                if not pos10 or abs(pos10[-1] - tail10) > 0.05:
                    pos10.append(tail10)
                for s0 in pos10:
                    s1 = min(float(win_end), s0 + 1.0)
                    if s1 - s0 < 0.95:
                        continue
                    i0 = max(0, int(round((s0 - win_start) * sr)))
                    i1 = min(arr.size, int(round((s1 - win_start) * sr)))
                    if i1 <= i0:
                        continue
                    sub_rms10 = float(np.sqrt(np.mean(np.square(arr[i0:i1], dtype=np.float32))))
                    if sub_rms10 < loud_rms_thresh:
                        continue
                    if any(s0 - 1e-4 <= n.start < s1 for n in in_start_notes):
                        continue
                    ac_sub = int(np.sum((ac_arr >= s0 + 0.08) & (ac_arr < s1 - 0.08)))
                    if ac_sub >= 4:
                        return "gap_dropout"

        return None

    @classmethod
    def _detect_unhealthy_chunks(
        cls,
        wav_mono: Any,
        notes: list[MidiNote],
        truncated_seeks: list[float],
        *,
        sr: int = 16000,
        chunk_len: float = 5.0,
        acoustic_onsets: Any = None,
    ) -> list[tuple[float, str]]:
        wav_np = wav_mono.detach().cpu().numpy().reshape(-1)
        total_samples = int(wav_np.size)
        audio_dur = total_samples / float(sr)
        if audio_dur < 1.2:
            return []

        active_rms, loud_rms = cls._compute_energy_thresholds(wav_np, sr=sr)
        if acoustic_onsets is None:
            acoustic_onsets = cls._detect_acoustic_onsets(wav_np, sr=sr)
        trunc_set = {round(float(x), 3) for x in truncated_seeks}

        issues_by_seek: dict[float, str] = {}
        t0 = 0.0
        stuck_seeks: list[float] = []
        all_seeks: list[float] = []
        while t0 < audio_dur - 1e-6:
            t1 = min(audio_dur, t0 + chunk_len)
            seek_key = round(t0, 3)
            win_dur = t1 - t0
            is_trunc = any(abs(seek_key - ts) <= 0.15 for ts in trunc_set)
            if win_dur >= 1.2 or is_trunc:
                all_seeks.append(seek_key)
                s_i = max(0, int(round(t0 * sr)))
                e_i = min(total_samples, int(round(t1 * sr)))
                win_notes = [n for n in notes if t0 - 0.01 <= n.start < t1]
                issue = cls._window_issue(
                    win_notes,
                    wav_np[s_i:e_i],
                    t0,
                    t1,
                    active_rms,
                    loud_rms,
                    sr=sr,
                    is_truncated=is_trunc,
                    all_notes=notes,
                    acoustic_onsets=acoustic_onsets,
                )
                if issue is not None:
                    issues_by_seek[seek_key] = issue
                    if issue == "stuck_wall":
                        stuck_seeks.append(seek_key)
            t0 += chunk_len

        # 邻接毒害传播：主推理开启 prelude_forcing=True 时，stuck_wall 会把未闭合长音灌进下一片
        seek_set = set(all_seeks)
        for sk in stuck_seeks:
            nxt = round(sk + chunk_len, 3)
            if nxt in seek_set and nxt not in issues_by_seek:
                issues_by_seek[nxt] = "prelude_poisoned"

        return sorted(issues_by_seek.items(), key=lambda x: x[0])

    @classmethod
    def _repair_unhealthy_chunks(
        cls,
        model: Any,
        src: pathlib.Path,
        base_bytes: bytes | bytearray | MidiProject,
        truncated_seeks: list[float],
        *,
        instruments: list[str],
        progress_cb: ProgressCb | None = None,
        cancel_cb: CancelCb | None = None,
        frame_fallback_cb: Callable[[list[tuple[float, float]], pathlib.Path], list[MidiNote]] | None = None,
        verify_reference_cb: Callable[[pathlib.Path], list[MidiNote]] | None = None,
    ) -> MidiProject | None:
        if not (hasattr(model, "events_to_midi_bytes") and hasattr(model, "transcribe")):
            return None

        base_proj = (
            base_bytes
            if isinstance(base_bytes, MidiProject)
            else cls._midi_bytes_to_project(bytes(base_bytes), name=src.stem, source=cls.key)
        )
        is_solo_piano = len(instruments) > 0 and set(instruments) == {"acoustic_piano"}
        if (not is_solo_piano) or len(base_proj.tracks) > 1:
            log.info(
                "MuScriptor 非单钢琴轨输出（instruments=%s, tracks=%d），跳过单轨扁平修复以保留多轨/鼓轨结构",
                instruments or ["auto"],
                len(base_proj.tracks),
            )
            return None

        base_notes: list[MidiNote] = []
        for tr in base_proj.tracks:
            base_notes.extend(tr.notes)

        try:
            wav_mono = cls._load_mono_16k(model, src)
        except Exception as exc:  # noqa: BLE001
            log.warning("高密切片健康巡检加载音频失败，保留原始结果：%s", exc)
            return None

        sr = 16000
        total_samples = int(wav_mono.shape[-1])
        audio_dur = total_samples / float(sr)
        chunk_len = 5.0

        wav_np = wav_mono.detach().cpu().numpy().reshape(-1)
        active_rms, loud_rms = cls._compute_energy_thresholds(wav_np, sr=sr)
        song_rms = cls._compute_song_rms(wav_np, sr=sr)
        acoustic_onsets = cls._detect_acoustic_onsets(wav_np, sr=sr)

        unhealthy = cls._detect_unhealthy_chunks(
            wav_mono,
            base_notes,
            truncated_seeks,
            sr=sr,
            chunk_len=chunk_len,
            acoustic_onsets=acoustic_onsets,
        )
        is_solo_piano = set(instruments) == {"acoustic_piano"}
        if not unhealthy and not (is_solo_piano and (frame_fallback_cb is not None or verify_reference_cb is not None)):
            return None

        def _transcribe_sub(start_sec: float, dur_sec: float) -> tuple[list[MidiNote], list[float]]:
            if cancel_cb is not None and cancel_cb():
                raise TaskCancelled("用户取消转写")
            s_idx = max(0, int(round(start_sec * sr)))
            e_idx = min(total_samples, int(round((start_sec + dur_sec) * sr)))
            if e_idx <= s_idx:
                return [], []
            sub_wav = wav_mono[:, s_idx:e_idx]
            with warnings.catch_warnings(record=True) as sub_warns:
                warnings.simplefilter("always", RuntimeWarning)
                try:
                    stream = model.transcribe((sub_wav, sr), instruments=instruments)
                except TypeError:
                    stream = model.transcribe((sub_wav, sr))
                sub_events = list(stream)
                sub_bytes = model.events_to_midi_bytes(iter(sub_events))

            sub_proj = (
                sub_bytes
                if isinstance(sub_bytes, MidiProject)
                else cls._midi_bytes_to_project(bytes(sub_bytes), name="sub", source=cls.key)
            )
            recovered: list[MidiNote] = []
            for tr in sub_proj.tracks:
                for n in tr.notes:
                    if n.start >= dur_sec + 0.02:
                        continue
                    g_start = max(start_sec, start_sec + n.start)
                    g_end = max(g_start + 0.012, min(start_sec + dur_sec + 0.35, start_sec + n.end))
                    recovered.append(
                        MidiNote(
                            start=g_start,
                            end=g_end,
                            pitch=n.pitch,
                            velocity=n.velocity,
                        )
                    )
            return recovered, cls._parse_truncated_seeks(sub_warns)

        def _eval_window(win_notes: list[MidiNote], w0: float, w1: float, *, is_trunc: bool) -> str | None:
            s_i = max(0, int(round(w0 * sr)))
            e_i = min(total_samples, int(round(w1 * sr)))
            return cls._window_issue(
                win_notes,
                wav_np[s_i:e_i],
                w0,
                w1,
                active_rms,
                loud_rms,
                sr=sr,
                is_truncated=is_trunc,
                acoustic_onsets=acoustic_onsets,
            )

        target_track = (
            base_proj.tracks[0]
            if base_proj.tracks
            else MidiTrack(name="acoustic piano", source=cls.key, color="#5b9dff")
        )
        merged_all_notes: list[MidiNote] = [
            MidiNote(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity)
            for n in base_notes
        ]

        level1_fixed_chunks = 0
        level1_added_notes = 0
        failed_windows: list[tuple[float, float]] = []
        total_bad = len(unhealthy)

        for idx, (seek_sec, reason) in enumerate(unhealthy):
            if progress_cb:
                progress_cb(
                    0.92 + 0.04 * (idx / max(1, total_bad)),
                    f"高密异常段独立重跑 ({idx + 1}/{total_bad}: {seek_sec:.0f}s · {reason})...",
                )
            win_end = min(audio_dur, seek_sec + chunk_len)
            win_dur = max(0.0, win_end - seek_sec)
            if win_dur <= 0.05:
                continue

            whole_ok = False
            sub_notes_total: list[MidiNote] = []

            # 非 truncated 异常先以 5.0s 独立切片纯净重跑（天然脱离 prelude_forcing 污染）
            if reason != "truncated":
                cand_notes, cand_trunc = _transcribe_sub(seek_sec, win_dur)
                if _eval_window(cand_notes, seek_sec, win_end, is_trunc=bool(cand_trunc)) is None:
                    sub_notes_total = cand_notes
                    whole_ok = True

            if not whole_ok:
                if win_dur >= 2.0:
                    half = win_dur * 0.5
                    parts = [(seek_sec, seek_sec + half), (seek_sec + half, win_end)]
                else:
                    parts = [(seek_sec, win_end)]

                part_notes_ok: list[MidiNote] = []
                for p0, p1 in parts:
                    p_dur = p1 - p0
                    p_notes, p_trunc = _transcribe_sub(p0, p_dur)
                    p_issue = _eval_window(p_notes, p0, p1, is_trunc=bool(p_trunc))
                    if p_issue is None:
                        part_notes_ok.extend(p_notes)
                    elif p_issue == "truncated" and p_dur >= 2.0 and not is_solo_piano:
                        q_half = p_dur * 0.5
                        q1_notes, _ = _transcribe_sub(p0, q_half)
                        q2_notes, _ = _transcribe_sub(p0 + q_half, p_dur - q_half)
                        part_notes_ok.extend(q1_notes)
                        part_notes_ok.extend(q2_notes)
                    elif frame_fallback_cb is not None and is_solo_piano:
                        failed_windows.append((p0, p1))
                    else:
                        part_notes_ok.extend(p_notes)
                sub_notes_total = part_notes_ok

            if whole_ok:
                merged_all_notes = [
                    n for n in merged_all_notes if not (seek_sec - 0.005 <= n.start < win_end)
                ]
                cls._truncate_cross_boundary_tails(merged_all_notes, seek_sec)
                merged_all_notes.extend(sub_notes_total)
                level1_fixed_chunks += 1
                level1_added_notes += len(sub_notes_total)
            else:
                # 若整段拆成左右子窗：先清理确定重跑成功或待帧级替换的子窗内旧音符
                if sub_notes_total:
                    for p0, p1 in (
                        [(seek_sec, seek_sec + win_dur * 0.5), (seek_sec + win_dur * 0.5, win_end)]
                        if win_dur >= 2.0
                        else [(seek_sec, win_end)]
                    ):
                        if any(abs(p0 - f0) < 1e-3 and abs(p1 - f1) < 1e-3 for f0, f1 in failed_windows):
                            continue
                        merged_all_notes = [n for n in merged_all_notes if not (p0 - 0.005 <= n.start < p1)]
                        cls._truncate_cross_boundary_tails(merged_all_notes, p0)
                    merged_all_notes.extend(sub_notes_total)
                    level1_fixed_chunks += 1
                    level1_added_notes += len(sub_notes_total)

        # 一级之后、二级补漏前：执行声学防漏防错双校（跳过确定崩溃等待二级整换的 failed_windows）
        verify_stats: dict[str, int] = {"aligned_windows": 0, "matched": 0, "kept_mus": 0, "pruned": 0, "rescued": 0}
        verify_changed = False
        if is_solo_piano and verify_reference_cb is not None and audio_dur >= 2.0:
            try:
                ref_notes = verify_reference_cb(src)
                if ref_notes:
                    verified_notes, verify_stats = cls._cross_verify_with_reference(
                        merged_all_notes,
                        ref_notes,
                        wav_np,
                        sr=sr,
                        skip_windows=failed_windows,
                    )
                    merged_all_notes = verified_notes
                    verify_changed = (
                        verify_stats["aligned_windows"] > 0
                        or verify_stats["pruned"] > 0
                        or verify_stats["rescued"] > 0
                    )
            except TaskCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("MuScriptor 声学双校执行失败，保留原修复结果：%s", exc)

        # 扫描高潮高密但未完全崩溃的 5s 窗，做二级差量补漏
        supplement_windows: list[tuple[float, float]] = []
        if is_solo_piano and frame_fallback_cb is not None and audio_dur >= 2.0:
            import numpy as np  # noqa: PLC0415

            climactic_rms_thresh = max(loud_rms * 1.15, song_rms * 1.00, 0.08)
            sorted_failed = sorted((float(a), float(b)) for a, b in failed_windows if b > a)

            def _subtract_failed(s0: float, s1: float) -> list[tuple[float, float]]:
                spans = [(s0, s1)]
                for f0, f1 in sorted_failed:
                    next_spans: list[tuple[float, float]] = []
                    for a, b in spans:
                        if f1 <= a + 1e-3 or f0 >= b - 1e-3:
                            next_spans.append((a, b))
                        else:
                            if a + 0.25 < f0:
                                next_spans.append((a, f0))
                            if f1 < b - 0.25:
                                next_spans.append((f1, b))
                    spans = next_spans
                return [(a, b) for a, b in spans if b - a >= 0.5]

            t0 = 0.0
            while t0 < audio_dur - 1e-6:
                t1 = min(audio_dur, t0 + chunk_len)
                win_dur = t1 - t0
                if win_dur >= 2.0:
                    s_i = max(0, int(round(t0 * sr)))
                    e_i = min(total_samples, int(round(t1 * sr)))
                    if e_i > s_i:
                        w_rms = float(
                            np.sqrt(np.mean(np.square(wav_np[s_i:e_i], dtype=np.float32)))
                        )
                        if w_rms >= climactic_rms_thresh:
                            w_notes = [n for n in merged_all_notes if t0 - 0.01 <= n.start < t1]
                            ac_cnt = (
                                int(np.sum((acoustic_onsets >= t0) & (acoustic_onsets < t1)))
                                if acoustic_onsets.size
                                else 0
                            )
                            scale = win_dur / chunk_len
                            adj_failed = any(
                                abs(f0 - t1) <= 0.1 or abs(f1 - t0) <= 0.1 or (f0 < t1 and f1 > t0)
                                for f0, f1 in sorted_failed
                            )
                            is_dense = (
                                len(w_notes) >= int(round(130 * scale))
                                or (ac_cnt >= int(round(26 * scale)) and len(w_notes) >= int(round(95 * scale)))
                                or (adj_failed and len(w_notes) >= int(round(100 * scale)))
                            )
                            if is_dense:
                                supplement_windows.extend(_subtract_failed(t0, t1))
                t0 += chunk_len

        level2_added_notes = 0
        supplement_added_notes = 0
        all_l2_windows = sorted(failed_windows + supplement_windows)

        if all_l2_windows and is_solo_piano and frame_fallback_cb is not None:
            try:
                fb_notes = frame_fallback_cb(all_l2_windows, src)
                if fb_notes:
                    e_rel_fb, e_jump_fb = cls._compute_pitch_energy_matrix(wav_np, sr=sr, hop=160)
                    # 1) 坏段整换
                    if failed_windows:
                        for f0, f1 in failed_windows:
                            merged_all_notes = [
                                n for n in merged_all_notes if not (f0 - 0.005 <= n.start < f1)
                            ]
                            cls._truncate_cross_boundary_tails(merged_all_notes, f0)
                        for n in fb_notes:
                            if any(f0 - 0.005 <= n.start < f1 for f0, f1 in failed_windows):
                                if int(n.pitch) >= 84:
                                    rel, jump = cls._note_acoustic_score(e_rel_fb, e_jump_fb, n.pitch, n.start, n.end, sr=sr, hop=160)
                                    if rel < 0.24 or jump < 0.06:
                                        continue
                                merged_all_notes.append(
                                    MidiNote(
                                        start=n.start,
                                        end=n.end,
                                        pitch=n.pitch,
                                        velocity=max(48, min(118, int(n.velocity))),
                                    )
                                )
                                level2_added_notes += 1

                    # 2) 高密段差量补漏（仅在 supplement_windows 内、且非坏段重叠）
                    if supplement_windows:
                        by_pitch: dict[int, list[MidiNote]] = {}
                        for ex in merged_all_notes:
                            by_pitch.setdefault(ex.pitch, []).append(ex)

                        new_supp_notes: list[MidiNote] = []
                        for n in fb_notes:
                            in_failed = any(f0 - 0.005 <= n.start < f1 for f0, f1 in failed_windows)
                            if in_failed:
                                continue
                            in_supp = any(s0 - 0.005 <= n.start < s1 for s0, s1 in supplement_windows)
                            if not in_supp:
                                continue
                            dur = float(n.end) - float(n.start)
                            if int(n.velocity) < 58 or not (0.020 <= dur <= 3.0):
                                continue
                            if int(n.pitch) >= 84:
                                rel, jump = cls._note_acoustic_score(e_rel_fb, e_jump_fb, n.pitch, n.start, n.end, sr=sr, hop=160)
                                if rel < 0.24 or jump < 0.06:
                                    continue

                            same_pitch = by_pitch.get(n.pitch, [])
                            if any(abs(ex.start - n.start) <= 0.065 for ex in same_pitch):
                                continue

                            covering_long = [
                                ex
                                for ex in same_pitch
                                if ex.start < n.start - 0.065 and ex.end > n.start + 0.04
                            ]
                            if covering_long:
                                if int(n.velocity) < 72:
                                    continue
                                for ex in covering_long:
                                    ex.end = max(ex.start + 0.015, n.start - 0.008)

                            octave_below = by_pitch.get(n.pitch - 12, [])
                            if int(n.velocity) < 72 and any(
                                abs(ex.start - n.start) <= 0.025 for ex in octave_below
                            ):
                                continue

                            supp_note = MidiNote(
                                start=n.start,
                                end=n.end,
                                pitch=n.pitch,
                                velocity=max(58, min(118, int(n.velocity))),
                            )
                            new_supp_notes.append(supp_note)
                            by_pitch.setdefault(supp_note.pitch, []).append(supp_note)

                        merged_all_notes.extend(new_supp_notes)
                        supplement_added_notes = len(new_supp_notes)
            except TaskCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("二级帧级补洞执行失败，保留一级修复结果：%s", exc)

        if level1_fixed_chunks == 0 and level2_added_notes == 0 and supplement_added_notes == 0 and not verify_changed:
            return None

        merged_all_notes.sort(key=lambda n: (n.start, n.pitch))
        # 去重接缝 12ms 内完全同音高重复起音，并裁断跨重击重叠尾音使内存工程与 MIDI 导出语义一致（防后处理吞并重击音）
        deduped: list[MidiNote] = []
        last_by_pitch: dict[int, MidiNote] = {}
        for n in merged_all_notes:
            prev = last_by_pitch.get(n.pitch)
            if prev is not None and abs(n.start - prev.start) <= 0.012:
                prev.end = max(prev.end, n.end)
                prev.velocity = max(prev.velocity, n.velocity)
                continue
            if prev is not None and prev.end > n.start:
                prev.end = max(prev.start + 0.012, n.start)
            copy_n = MidiNote(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity)
            deduped.append(copy_n)
            last_by_pitch[n.pitch] = copy_n

        log.info(
            "MuScriptor 综合精校完成：发现 %d 个异常切片，一级修复 %d 处(+%d 音)，定时对齐 %d 窗，双校确认 %d 音，保留独有 %d 音，清理错音 %d 音，补回漏音 %d 音，二级整段补洞 %d 窗(+%d 音)，高密差量补漏 %d 窗(+%d 音)，总计 %d 音符",
            total_bad,
            level1_fixed_chunks,
            level1_added_notes,
            verify_stats["aligned_windows"],
            verify_stats["matched"],
            verify_stats["kept_mus"],
            verify_stats["pruned"],
            verify_stats["rescued"],
            len(failed_windows) if level2_added_notes > 0 else 0,
            level2_added_notes,
            len(supplement_windows) if supplement_added_notes > 0 else 0,
            supplement_added_notes,
            len(deduped),
        )
        new_track = MidiTrack(
            name=target_track.name,
            notes=deduped,
            control_changes=list(target_track.control_changes),
            program=target_track.program,
            is_drum=target_track.is_drum,
            source=target_track.source,
            color=target_track.color,
        )
        return MidiProject(
            tracks=[new_track],
            tempo=base_proj.tempo,
            ticks_per_beat=base_proj.ticks_per_beat,
            name=base_proj.name,
        )

    @classmethod
    def _invoke_model(
        cls,
        model: Any,
        src: pathlib.Path,
        *,
        instruments: list[str],
        progress_cb: ProgressCb | None = None,
        cancel_cb: CancelCb | None = None,
        frame_fallback_cb: Callable[[list[tuple[float, float]], pathlib.Path], list[MidiNote]] | None = None,
        verify_reference_cb: Callable[[pathlib.Path], list[MidiNote]] | None = None,
    ) -> bytes | MidiProject:
        safe_out = _SafeLogStream()
        safe_err = _SafeLogStream()
        with (
            contextlib.redirect_stdout(safe_out),
            contextlib.redirect_stderr(safe_err),
            warnings.catch_warnings(record=True) as caught_warns,
        ):
            warnings.simplefilter("always", RuntimeWarning)
            if hasattr(model, "events_to_midi_bytes") and hasattr(model, "transcribe"):
                try:
                    if instruments:
                        stream = model.transcribe(str(src), instruments=instruments)
                    else:
                        stream = model.transcribe(str(src))
                except TypeError:
                    stream = model.transcribe(str(src))
                events = []
                for ev in stream:
                    if cancel_cb is not None and cancel_cb():
                        raise TaskCancelled("用户取消转写")
                    events.append(ev)
                    total = getattr(ev, "total", None)
                    completed = getattr(ev, "completed", None)
                    if progress_cb and isinstance(total, int) and total > 0 and isinstance(completed, int):
                        frac = 0.25 + 0.65 * min(1.0, max(0.0, completed / total))
                        progress_cb(frac, f"MuScriptor 分段识别 {completed}/{total}")
                midi_bytes = model.events_to_midi_bytes(iter(events))
                truncated_seeks = cls._parse_truncated_seeks(caught_warns)
                repaired = cls._repair_unhealthy_chunks(
                    model,
                    src,
                    midi_bytes,
                    truncated_seeks,
                    instruments=instruments,
                    progress_cb=progress_cb,
                    cancel_cb=cancel_cb,
                    frame_fallback_cb=frame_fallback_cb,
                    verify_reference_cb=verify_reference_cb,
                )
                if repaired is not None:
                    return repaired
                return midi_bytes
            if hasattr(model, "transcribe_to_midi"):
                try:
                    if instruments:
                        return model.transcribe_to_midi(str(src), instruments=instruments)
                    return model.transcribe_to_midi(str(src))
                except TypeError:
                    return model.transcribe_to_midi(str(src))
            if hasattr(model, "transcribe"):
                with tempfile.TemporaryDirectory(prefix="muscriptor_out_") as td:
                    tmp_mid = pathlib.Path(td) / "out.mid"
                    try:
                        if instruments:
                            model.transcribe(str(src), output_path=str(tmp_mid), instruments=instruments)
                        else:
                            model.transcribe(str(src), output_path=str(tmp_mid))
                    except TypeError:
                        model.transcribe(str(src), output_path=str(tmp_mid))
                    return tmp_mid.read_bytes()
            raise TranscriptionError("MuScriptor 实例缺少可用转写接口")


class MuScriptorLargeTranscriber(MuScriptorTranscriber):
    """MuScriptor Large (1.4B, 48层) 旗舰条件多乐器转写器（CUDA BF16 <= 3.8GB）。"""

    name = "MuScriptor Large (1.4B · 旗舰多乐器)"
    key = "muscriptor_large"
    _variant = "large"


MUSCRIPTOR_INSTRUMENT_OPTIONS: tuple[dict[str, Any], ...] = (
    {"key": "acoustic_piano", "label": "原声钢琴", "program": 0, "is_drum": False},
    {"key": "electric_piano", "label": "电钢琴", "program": 4, "is_drum": False},
    {"key": "acoustic_guitar", "label": "木吉他", "program": 24, "is_drum": False},
    {"key": "clean_electric_guitar", "label": "清音电吉他", "program": 27, "is_drum": False},
    {"key": "distorted_electric_guitar", "label": "失真电吉他", "program": 30, "is_drum": False},
    {"key": "electric_bass", "label": "电贝斯", "program": 33, "is_drum": False},
    {"key": "acoustic_bass", "label": "原声贝斯", "program": 32, "is_drum": False},
    {"key": "violin", "label": "小提琴", "program": 40, "is_drum": False},
    {"key": "cello", "label": "大提琴", "program": 42, "is_drum": False},
    {"key": "string_ensemble", "label": "弦乐合奏", "program": 48, "is_drum": False},
    {"key": "voice", "label": "人声旋律", "program": 52, "is_drum": False},
    {"key": "flutes", "label": "长笛 / 木管", "program": 73, "is_drum": False},
    {"key": "soprano_and_alto_sax", "label": "萨克斯", "program": 65, "is_drum": False},
    {"key": "trumpet", "label": "小号 / 铜管", "program": 56, "is_drum": False},
    {"key": "synth_lead", "label": "合成主音", "program": 80, "is_drum": False},
    {"key": "drums", "label": "架子鼓 / 打击乐", "program": 0, "is_drum": True},
)

MUSCRIPTOR_VALID_INSTRUMENTS: frozenset[str] = frozenset(
    {
        "acoustic_piano", "electric_piano", "chromatic_percussion", "organ",
        "acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar",
        "acoustic_bass", "electric_bass", "violin", "viola", "cello", "contrabass",
        "orchestral_harp", "timpani", "string_ensemble", "synth_strings", "voice",
        "orchestra_hit", "trumpet", "trombone", "tuba", "french_horn", "brass_section",
        "soprano_and_alto_sax", "tenor_sax", "baritone_sax", "oboe", "english_horn",
        "bassoon", "clarinet", "flutes", "synth_lead", "synth_pad", "drums",
    }
)


def get_muscriptor_instrument_options() -> list[dict[str, Any]]:
    """返回前端展示的 MuScriptor 官方合法乐器选项。"""
    return [dict(item) for item in MUSCRIPTOR_INSTRUMENT_OPTIONS]
