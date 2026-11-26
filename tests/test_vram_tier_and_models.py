"""显存分档、多模型扩展与 OOM 自动兜底回归测试（套餐 B）。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_vram_tier_and_models.py
"""

from __future__ import annotations

import http.server
import os
import pathlib
import shutil
import sys
import tempfile
import threading
import time
import wave
from types import SimpleNamespace

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import mido  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import midi_ai.config as config  # noqa: E402
from midi_ai.core import gpu as gpu_mod  # noqa: E402
from midi_ai.core import separation as sep_mod  # noqa: E402
from midi_ai.core import transcription as trans_mod  # noqa: E402
from midi_ai.core.model_download import download_model  # noqa: E402
from midi_ai.core.model_manager import ModelInfo, ModelManager  # noqa: E402
from midi_ai.core.separation import (  # noqa: E402
    DemucsSeparator,
    PIANO_STEM_NOTE,
    Stem,
    stem_model_note,
)
from midi_ai.core.transcription import (  # noqa: E402
    AriaAmtTranscriber,
    TranscribeParams,
    available_transcribers,
    get_transcriber,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def _write_sine_wav(path: pathlib.Path, seconds: float = 2.0, sr: int = 44100) -> pathlib.Path:
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    left = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    right = 0.35 * np.sin(2 * np.pi * 554.37 * t)
    stereo = np.stack([left, right], axis=1)
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------------------
# 1. 显存分档 & OOM 检测 & 自适应参数
# ---------------------------------------------------------------------------
def test_vram_tiers_and_oom() -> None:
    gib = 1024 ** 3
    check("T01a 无 CUDA → cpu", gpu_mod.vram_tier_for_bytes(8 * gib, cuda_ok=False) == "cpu")
    check("T01b 2 GB → cpu", gpu_mod.vram_tier_for_bytes(2 * gib, cuda_ok=True) == "cpu")
    check("T01c 4 GB → 4g", gpu_mod.vram_tier_for_bytes(4 * gib, cuda_ok=True) == "4g")
    check("T01d 6 GB → 6g", gpu_mod.vram_tier_for_bytes(6 * gib, cuda_ok=True) == "6g")
    check("T01e 8 GB → 8g", gpu_mod.vram_tier_for_bytes(8 * gib, cuda_ok=True) == "8g")
    check("T01f 12 GB → 8g", gpu_mod.vram_tier_for_bytes(12 * gib, cuda_ok=True) == "8g")

    check("T02a 4g 满足 4g/cpu", gpu_mod.model_fits_tier("4g", "4g") and gpu_mod.model_fits_tier("cpu", "4g"))
    check("T02b 4g 不满足 6g/8g", not gpu_mod.model_fits_tier("6g", "4g") and not gpu_mod.model_fits_tier("8g", "4g"))
    check("T02c 8g 满足全部档位", all(gpu_mod.model_fits_tier(t, "8g") for t in ("cpu", "4g", "6g", "8g")))

    # OOM 识别（PyTorch / cuBLAS / ONNX BFCArena / 异常链）
    check("T03a 识别 CUDA out of memory", gpu_mod.is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")))
    check("T03b 识别 ONNX BFCArena OOM", gpu_mod.is_oom_error(RuntimeError("BFCArena: Failed to allocate memory")))
    chained = RuntimeError("wrapper")
    chained.__cause__ = RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")
    check("T03c 识别异常链中的 OOM", gpu_mod.is_oom_error(chained))
    check("T03d 普通 ValueError 不误判为 OOM", not gpu_mod.is_oom_error(ValueError("bad shape")))

    # 自适应切片
    check("T04a 空闲显存 <3G 时 Demucs 缩片到 4.5s", gpu_mod.recommended_demucs_segment("cuda", int(2.2 * gib)) == 4.5)
    check("T04b 空闲显存 >=3G 时 Demucs 保持默认", gpu_mod.recommended_demucs_segment("cuda", int(4.5 * gib)) is None)
    check("T04c CPU 时 Demucs 不缩片", gpu_mod.recommended_demucs_segment("cpu", int(1.0 * gib)) is None)


# ---------------------------------------------------------------------------
# 2. 多文件配置检查、快速 404 故障转移与多文件下载
# ---------------------------------------------------------------------------
def test_multifile_download_and_fast_failover(tmp: pathlib.Path) -> None:
    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = tmp / "settings.json"
    root = tmp / "models"
    root.mkdir(parents=True)
    config.set_model_root_dir(str(root))

    # 分离模型持久化（默认 demucs_6s，含已移除旧键 mel_band_roformer 兼容回退）
    check("T05a 默认分离模型为 demucs_6s", config.default_separation_model() == "demucs_6s")
    config.set_default_separation_model("demucs")
    check("T05b 持久化分离模型 demucs", config.default_separation_model() == "demucs")
    config.set_default_separation_model("invalid_model_name")
    check("T05c 非法分离模型自动回退 demucs_6s", config.default_separation_model() == "demucs_6s")
    config.save_app_settings({**config.load_app_settings(), "separation_model": "mel_band_roformer"})
    check("T05d 旧配置 mel_band_roformer 自动回退 demucs_6s", config.default_separation_model() == "demucs_6s")
    check("T05e 8G 推荐包含钢琴双旗舰与 6 轨/高质 4 轨",
          gpu_mod.recommended_bundle("8g")["models"] == ("transkun", "aria_amt", "demucs_6s", "demucs_ft")
          and gpu_mod.recommended_bundle("8g")["separation_model"] == "demucs_6s")

    # 多文件完整性检测（demucs_ft 需要 4 个 .th）
    ft_dir = root / "demucs_ft"
    ft_dir.mkdir(parents=True, exist_ok=True)
    req_files = config.model_required_files("demucs_ft")
    check("T06a demucs_ft 声明 4 个必需权重", len(req_files) == 4, str(len(req_files)))
    req_files[0].write_bytes(b"12345")
    ok_partial, size_partial = config.model_total_size("demucs_ft")
    check("T06b 仅有 1/4 文件时判定未就绪", not ok_partial and size_partial == 0)
    check("T06c 仅有 1/4 文件时 find_model_weight 返回 None", config.find_model_weight("demucs_ft") is None)
    req_files[0].unlink()

    # 本地 HTTP 服务器：第一个路径 404（验证不等待退避），第二个路径 200
    payloads = {
        f"/ok/{p.name}": (f"payload-{i}" * 2048).encode("utf-8")
        for i, p in enumerate(req_files)
    }
    hits: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            hits.append(self.path)
            if self.path.startswith("/missing/"):
                self.send_response(404)
                self.end_headers()
                return
            data = payloads.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    orig_spec = config.MODEL_DOWNLOAD_SOURCES["demucs_ft"]
    try:
        config.MODEL_DOWNLOAD_SOURCES["demucs_ft"] = {
            "files": [
                {
                    "rel": pathlib.Path("demucs_ft") / p.name,
                    "urls": [
                        f"http://127.0.0.1:{port}/missing/{p.name}",
                        f"http://127.0.0.1:{port}/ok/{p.name}",
                    ],
                    "sha256": None,
                }
                for p in req_files
            ],
            "urls": [],
            "package": None,
            "extra": [("demucs", "remote/htdemucs_ft.yaml")],
            "sha256": None,
        }
        messages: list[str] = []
        t0 = time.monotonic()
        outcome = download_model("demucs_ft", progress=lambda _r, msg: messages.append(msg))
        elapsed = time.monotonic() - t0
        ok_all, total_sz = config.model_total_size("demucs_ft")
        expected_sz = sum(len(v) for v in payloads.values())
        check("T07a HTTP 404 快速切镜像（<3s 完成 4 文件）", elapsed < 3.0, f"{elapsed:.2f}s")
        check("T07b 404 URL 仅请求 1 次（未做 5 次退避重试）",
              hits.count(f"/missing/{req_files[0].name}") == 1, str(hits[:4]))
        check("T07c 多文件下载完整且总字节一致", ok_all and total_sz == expected_sz, f"{total_sz}/{expected_sz}")
        check("T07d 随包复制了 htdemucs_ft.yaml", (ft_dir / "htdemucs_ft.yaml").is_file())
        check("T07e 无残留 .part 文件", not list(ft_dir.glob("*.part")))
        check("T07f 进度消息包含多文件计数 [1/4]..[4/4]",
              any("[1/4]" in m for m in messages) and any("[4/4]" in m for m in messages))
        again = download_model("demucs_ft")
        check("T07g 二次调用命中缓存", again.source == "cached" and again.size == expected_sz, again.source)
    finally:
        config.MODEL_DOWNLOAD_SOURCES["demucs_ft"] = orig_spec
        server.shutdown()
        server.server_close()
        config.SETTINGS_PATH = backup


# ---------------------------------------------------------------------------
# 3. 单模型 GPU 驻留
# ---------------------------------------------------------------------------
def test_single_gpu_residency() -> None:
    mm = ModelManager()
    mm._models["demucs"] = object()
    mm._info["demucs"] = ModelInfo("demucs", "Demucs", "separation", "cuda", True)
    mm._models["transkun"] = object()
    mm._info["transkun"] = ModelInfo("transkun", "Transkun 2.0", "transcription", "cpu", True)

    mm._evict_gpu_models("aria_amt")
    check("T08a 加载新 GPU 模型前自动驱逐旧 GPU 模型", not mm.is_loaded("demucs"))
    check("T08b CPU 模型不受 GPU 驱逐影响", mm.is_loaded("transkun"))


# ---------------------------------------------------------------------------
# 4. Demucs 6轨 + 三级 OOM 兜底 + 国内直连识别
# ---------------------------------------------------------------------------
def test_separation_oom_and_mirrors(tmp: pathlib.Path) -> None:
    # 动态说明（自然大白话，无「能量」黑话）
    check("T09a 4 轨提示保持 PIANO_STEM_NOTE", stem_model_note("demucs") == PIANO_STEM_NOTE)
    check("T09b 6 轨提示引导先分离提取钢琴声部",
          "钢琴" in stem_model_note("demucs_6s") and "分离音轨" in stem_model_note("demucs_6s"))
    check("T09c 高质 4 轨提示说明钢琴在「其他」轨里", "高质 4 轨" in stem_model_note("demucs_ft"))

    wav = _write_sine_wav(tmp / "input.wav", seconds=1.5, sr=44100)

    # 4a) Demucs 三级 OOM 兜底：CUDA 默认 → CUDA 3.5s 缩片 → CPU 回退
    class _FakeDemucsModel:
        samplerate = 44100
        sources = ["drums", "bass", "other", "vocals", "guitar", "piano"]
        segment = 8.0

    class _FakeMM:
        def __init__(self):
            self.loaded_devices: list[str] = []
            self.unloaded: list[str] = []

        def load_demucs(self, device=None, progress=None, model_key="demucs"):
            self.loaded_devices.append(f"{model_key}:{device}")
            return _FakeDemucsModel()

        def unload(self, key: str):
            self.unloaded.append(key)

    attempts: list[tuple[str, object]] = []

    def _fake_apply_model(model, mix, **kwargs):
        dev = kwargs.get("device")
        seg = kwargs.get("segment")
        attempts.append((str(dev), seg))
        if dev == "cuda":
            raise RuntimeError("CUDA out of memory")
        n_src = len(model.sources)
        return torch.zeros((1, n_src, 2, mix.shape[-1]), dtype=torch.float32)

    orig_resolve = sep_mod.resolve_device
    orig_rec_seg = sep_mod.recommended_demucs_segment
    import demucs.apply as demucs_apply  # noqa: PLC0415

    orig_apply = demucs_apply.apply_model
    stages: list[str] = []
    try:
        sep_mod.resolve_device = lambda _req="auto": ("cuda", "")
        sep_mod.recommended_demucs_segment = lambda _dev, _free=None: None
        demucs_apply.apply_model = _fake_apply_model
        # Mock tensor.to("cuda") to stay on CPU when running without allocating GPU memory
        fake_mm = _FakeMM()
        orig_to = torch.Tensor.to

        def _safe_to(self, *args, **kwargs):
            if args and args[0] == "cuda":
                return self
            return orig_to(self, *args, **kwargs)

        torch.Tensor.to = _safe_to  # type: ignore[method-assign]
        try:
            stems = DemucsSeparator(fake_mm).separate(
                wav,
                tmp / "stems_6s",
                device="cuda",
                progress_cb=lambda _f, s: stages.append(s),
                model_key="demucs_6s",
            )
        finally:
            torch.Tensor.to = orig_to  # type: ignore[method-assign]
    finally:
        sep_mod.resolve_device = orig_resolve
        sep_mod.recommended_demucs_segment = orig_rec_seg
        demucs_apply.apply_model = orig_apply

    check("T10a Demucs 经历三级兜底（cuda→cuda 3.5s→cpu）",
          attempts == [("cuda", None), ("cuda", 3.5), ("cpu", None)], str(attempts))
    check("T10b 发出 CPU 自动切换进度提示",
          any("自动切换 CPU" in s for s in stages), str(stages))
    check("T10c 6 轨分离写出 6 个音轨且含 piano/guitar",
          [s.key for s in stems] == ["drums", "bass", "other", "vocals", "guitar", "piano"],
          str([s.key for s in stems]))
    check("T10d piano.is_piano_candidate 为 True",
          next(s for s in stems if s.key == "piano").is_piano_candidate)

    # 4b) 魔搭与 hf-mirror 直连优先识别
    from midi_ai.core import model_download as md_mod  # noqa: PLC0415

    check("T12f 魔搭与 hf-mirror 走国内直连优先，海外官方源走系统代理",
          md_mod._is_direct_first("https://www.modelscope.cn/models/x")
          and md_mod._is_direct_first("https://hf-mirror.com/datasets/loubb/aria-midi/resolve/main/x")
          and not md_mod._is_direct_first("https://huggingface.co/x"))


# ---------------------------------------------------------------------------
# 5. Aria-AMT 钢琴旗舰转写器注册、OOM 自动切 CPU 兜底与 MIDI 输出
# ---------------------------------------------------------------------------
def test_aria_amt_transcriber_and_oom(tmp: pathlib.Path) -> None:
    engines = dict(available_transcribers())
    check("T13a 转写引擎表仅保留 Transkun 2.0 + Aria-AMT 双钢琴旗舰",
          list(engines.keys()) == ["transkun", "aria_amt"], str(engines))
    check("T13b get_transcriber('aria_amt') 返回 AriaAmtTranscriber",
          isinstance(get_transcriber("aria_amt"), AriaAmtTranscriber))

    wav = _write_sine_wav(tmp / "aria_in.wav", seconds=2.0, sr=16000)
    calls: list[str] = []

    class _FakeAriaModel:
        def __init__(self, device: str):
            self.device = torch.device(device)

    class _FakeAriaMM:
        def __init__(self):
            self.devices: list[str] = []

        def load_aria_amt(self, device=None, progress=None):
            self.devices.append(str(device))
            return _FakeAriaModel(str(device))

        def unload(self, _key: str):
            pass

    def _fake_transcribe_waveform(audio_16k, model, progress_cb=None, cancel_cb=None):
        dev = model.device.type
        calls.append(dev)
        if dev == "cuda":
            raise RuntimeError("CUDA out of memory")
        mf = mido.MidiFile(type=0, ticks_per_beat=500)
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        tr.append(mido.Message("program_change", program=0, channel=0, time=0))
        tr.append(mido.Message("note_on", note=60, velocity=80, channel=0, time=0))
        tr.append(mido.Message("note_on", note=60, velocity=0, channel=0, time=400))
        tr.append(mido.Message("note_on", note=64, velocity=75, channel=0, time=100))
        tr.append(mido.Message("note_on", note=64, velocity=0, channel=0, time=400))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mf.tracks.append(tr)
        return mf

    orig_resolve = trans_mod.resolve_device
    orig_wf = trans_mod.transcribe_waveform
    stages: list[str] = []
    try:
        trans_mod.resolve_device = lambda _req="auto": ("cuda", "")
        trans_mod.transcribe_waveform = _fake_transcribe_waveform
        mm = _FakeAriaMM()
        out_mid = tmp / "aria_out.mid"
        proj = AriaAmtTranscriber(mm).transcribe(
            wav,
            out_mid,
            TranscribeParams(device="cuda"),
            progress_cb=lambda _f, s: stages.append(s),
        )
    finally:
        trans_mod.resolve_device = orig_resolve
        trans_mod.transcribe_waveform = orig_wf

    check("T14a Aria-AMT CUDA OOM 自动切 CPU 完成转写",
          calls == ["cuda", "cpu"] and any("自动切换 CPU" in s for s in stages),
          f"calls={calls}, stages={stages}")
    check("T14b Aria-AMT 写出有效钢琴 MIDI",
          out_mid.is_file() and proj.note_count == 2 and proj.tracks[0].program == 0,
          f"notes={proj.note_count}")


# ---------------------------------------------------------------------------
# 6. GUI 联动：8 卡片滚动 + 最小尺寸约束 + 设置页持久化 + 6 轨自动选钢琴
# ---------------------------------------------------------------------------
def test_gui_integration(tmp: pathlib.Path) -> None:
    from PySide6.QtWidgets import QApplication, QScrollArea  # noqa: PLC0415

    import _models_fixture  # noqa: PLC0415
    from midi_ai.core.audio import probe_audio  # noqa: PLC0415
    from midi_ai.core.tasks import TaskManager  # noqa: PLC0415
    from midi_ai.gui.main_window import MainWindow  # noqa: PLC0415
    from midi_ai.gui.pages import models_page as mp_mod  # noqa: PLC0415
    from midi_ai.gui.state import AppState  # noqa: PLC0415

    app = QApplication.instance() or QApplication([])
    backup = _models_fixture.install(tmp)
    mm = ModelManager()
    tm = TaskManager(model_manager=mm)
    state = AppState()
    win = MainWindow(state, tm, mm)
    try:
        win.show()
        app.processEvents()

        # 6a) ModelsPage 5 卡片（2 钢琴 + 3 分离）+ 两大分类 + 配置推荐一键下载 + 最小窗口不超 1024x768
        mp = win._models_page
        check("T15a 模型页展示全部 5 张模型卡片（双钢琴旗舰 + 3 分离，无多乐器模型）",
              list(mp._rows.keys()) == ["transkun", "aria_amt", "demucs_6s", "demucs", "demucs_ft"],
              str(list(mp._rows)))
        check("T15b 模型页使用 QScrollArea 包裹卡片列表", isinstance(mp._scroll, QScrollArea))
        check("T15e 模型页包含「转写」与「分离」两大分类标题",
              set(mp._section_headers.keys()) == {"transcription", "separation"},
              str(list(mp._section_headers.keys())))
        check("T15f 设置页不再重复放分离模型下拉框", not hasattr(win._settings_page, "_sep_model"))

        win._switch(2)  # 模型页
        app.processEvents()
        hint = win.minimumSizeHint()
        check("T15c 模型页 5 卡片+推荐套装+分离栏下整窗最小宽度 <= 1024", hint.width() <= 1024, f"min_w={hint.width()}")
        check("T15d 模型页 5 卡片+推荐套装+分离栏下整窗最小高度 <= 768", hint.height() <= 768, f"min_h={hint.height()}")

        # 模拟 4G 显存推荐档位：4G 推荐 demucs_6s/transkun，6G 模型 demucs_ft 标「显存偏紧」，aria_amt 标「可选」
        orig_rec = mp_mod.recommend_vram_tier
        orig_sum = mp_mod.hardware_tier_summary
        try:
            mp_mod.recommend_vram_tier = lambda _req="auto": {
                "tier": "4g", "tier_label": "4G 轻量档", "device": "cuda",
                "gpu_name": "RTX 3050", "total_gib": 4.0, "free_gib": 3.2, "note": "",
            }
            mp_mod.hardware_tier_summary = lambda _req="auto": "当前显卡：RTX 3050 · 4.0 GB 显存（可用 3.2 GB）"
            mp._refresh_device_hint()
            check("T16a 配置推荐卡片标题简洁直接（含「配置推荐」）",
                  mp._bundle_title.text().startswith("配置推荐"),
                  mp._bundle_title.text())
            check("T16b 4G 档下 demucs_6s 徽章含「推荐」",
                  "推荐" in mp._rows["demucs_6s"]._tier_badge.text(),
                  mp._rows["demucs_6s"]._tier_badge.text())
            check("T16c 4G 档下高质 4 轨（demucs_ft）徽章标「显存偏紧」",
                  "显存偏紧" in mp._rows["demucs_ft"]._tier_badge.text(),
                  mp._rows["demucs_ft"]._tier_badge.text())
            check("T16d 4G 档下 Aria-AMT 徽章标「可选」",
                  "可选" in mp._rows["aria_amt"]._tier_badge.text(),
                  mp._rows["aria_amt"]._tier_badge.text())
            check("T16e 全部占位权重存在时一键按钮为「已全部下载」",
                  mp._bundle_btn.text() == "已全部下载" and not mp._bundle_btn.isEnabled(),
                  mp._bundle_btn.text())
        finally:
            mp_mod.recommend_vram_tier = orig_rec
            mp_mod.hardware_tier_summary = orig_sum

        # 6b) 模型页与工作台分离模型双向联动 + 工作台红框布局校验（分离 → 下拉 → 导出 MIDI）
        idx_6s = mp._sep_model.findData("demucs_6s")
        check("T17a 模型页分离模型下拉含 3 个场景档位", mp._sep_model.count() == 3 and idx_6s >= 0)
        mp._sep_model.setCurrentIndex(idx_6s)
        app.processEvents()
        check("T17b 切换分离模型同步到 state、settings.json 与工作台下拉框",
              state.settings.separation_model == "demucs_6s"
              and config.default_separation_model() == "demucs_6s"
              and win._workspace._panel._sep_model_box.currentData() == "demucs_6s")
        check("T17c 当前选中的分离卡片点亮「当前使用」徽章",
              not mp._rows["demucs_6s"]._active_badge.isHidden()
              and mp._rows["demucs"]._active_badge.isHidden())
        check("T17d 左侧面板音轨说明动态切为 6 轨先分轨提示",
              "钢琴" in win._workspace._panel._stem_note.text()
              and "分离音轨" in win._workspace._panel._stem_note.text(),
              win._workspace._panel._stem_note.text())

        # 在工作台直接切换分离模型下拉框 → 同步回写 settings.json 与模型页，且按钮位置为 [分离][模型下拉][导出 MIDI]
        win._switch(0)
        app.processEvents()
        panel = win._workspace._panel
        sep_x = panel._btn_separate.geometry().x()
        box_x = panel._sep_model_box.geometry().x()
        exp_x = panel._btn_export.geometry().x()
        check("T17k 工作台第二行排布为「分离音轨 → 分离模型下拉 → 导出 MIDI」",
              sep_x < box_x < exp_x and panel._sep_model_box.count() == 3,
              f"x=({sep_x}, {box_x}, {exp_x}), count={panel._sep_model_box.count()}")
        check("T17l 导出 MIDI 与上方开始转写右缘对齐",
              abs(panel._btn_export.geometry().right() - panel._btn_transcribe.geometry().right()) <= 2,
              f"export_r={panel._btn_export.geometry().right()}, transcribe_r={panel._btn_transcribe.geometry().right()}")
        idx_ft = panel._sep_model_box.findData("demucs_ft")
        panel._sep_model_box.setCurrentIndex(idx_ft)
        app.processEvents()
        check("T17m 工作台切换分离模型双向同步到模型页与持久化配置",
              state.settings.separation_model == "demucs_ft"
              and config.default_separation_model() == "demucs_ft"
              and mp._sep_model.currentData() == "demucs_ft")
        # 切回 demucs_6s 做重启恢复验证
        panel._sep_model_box.setCurrentIndex(panel._sep_model_box.findData("demucs_6s"))
        app.processEvents()

        # 模拟重启应用：新 AppState + 新 ModelsPage 应直接恢复 demucs_6s
        restarted_state = AppState()
        restarted_mp = mp_mod.ModelsPage(ModelManager(), tm, state=restarted_state)
        try:
            check("T17e 重启后默认分离模型仍保持 demucs_6s",
                  restarted_state.settings.separation_model == "demucs_6s"
                  and restarted_mp._sep_model.currentData() == "demucs_6s",
                  f"state={restarted_state.settings.separation_model}, combo={restarted_mp._sep_model.currentData()}")
        finally:
            restarted_mp.close()

        # 6b2) 一键下载推荐套装（删掉 6G 套装中 aria_amt 与 demucs_6s，点击一键下载）
        aria_p = config.model_root_dir() / config.MODEL_WEIGHT_RELATIVE["aria_amt"]
        d6s_p = config.model_root_dir() / config.MODEL_WEIGHT_RELATIVE["demucs_6s"]
        d4s_p = config.model_root_dir() / config.MODEL_WEIGHT_RELATIVE["demucs"]
        aria_p.unlink(missing_ok=True)
        d6s_p.unlink(missing_ok=True)
        d4s_p.unlink(missing_ok=True)
        mp._sep_model.setCurrentIndex(mp._sep_model.findData("demucs"))
        app.processEvents()

        started_keys: list[str] = []
        orig_start_dl = mp._start_download
        orig_rec2 = mp_mod.recommend_vram_tier
        try:
            mp_mod.recommend_vram_tier = lambda _req="auto": {
                "tier": "6g", "tier_label": "6G 均衡档", "device": "cuda",
                "gpu_name": "RTX 4060", "total_gib": 6.0, "free_gib": 5.0, "note": "",
            }
            mp._refresh_device_hint()
            mp.refresh()
            check("T17f 缺失推荐模型时一键下载按钮可用",
                  mp._bundle_btn.text() == "一键下载" and mp._bundle_btn.isEnabled(),
                  mp._bundle_btn.text())
            mp._start_download = lambda k: started_keys.append(k)  # type: ignore[method-assign]
            mp._bundle_btn.click()
            app.processEvents()
        finally:
            mp._start_download = orig_start_dl  # type: ignore[method-assign]
            mp_mod.recommend_vram_tier = orig_rec2

        check("T17g 一键下载自动跳过已下载的 transkun，只下缺失的 aria_amt/demucs_6s",
              started_keys == ["aria_amt", "demucs_6s"], str(started_keys))
        check("T17h 一键下载同步将未下载的默认分离模型切为推荐的 demucs_6s",
              state.settings.separation_model == "demucs_6s"
              and mp._sep_model.currentData() == "demucs_6s",
              state.settings.separation_model)

        # 6b3) 工作台选「标准 4 轨」且未下载 → 点分离弹出确认框：取消不下载，确定立即开始下载
        mp._sep_model.setCurrentIndex(mp._sep_model.findData("demucs"))
        win._switch(0)  # 回到工作台
        app.processEvents()

        ws = win._workspace
        wav = _write_sine_wav(tmp / "song6s.wav", seconds=1.0)
        item = state.add_file(probe_audio(wav))
        app.processEvents()

        prompted_dl: list[str] = []
        orig_focus_dl = mp.start_download_and_focus
        mp.start_download_and_focus = lambda k: prompted_dl.append(k)  # type: ignore[method-assign]
        try:
            # 点取消 → 不下载、不切页
            ws.set_confirm_hook(lambda _t, _msg, _ok: False)
            ws._start_separate(0)
            app.processEvents()
            check("T17i 缺失分离模型弹窗点「取消」不启动下载",
                  prompted_dl == [] and win._stack.currentIndex() == 0,
                  f"dl={prompted_dl}, tab={win._stack.currentIndex()}")

            # 点确定 → 切到模型页并立即开始下载 demucs
            ws.set_confirm_hook(lambda _t, _msg, _ok: True)
            ws._start_separate(0)
            app.processEvents()
            check("T17j 缺失分离模型弹窗点「确定」自动切模型页并开始下载",
                  prompted_dl == ["demucs"] and win._stack.currentIndex() == 2,
                  f"dl={prompted_dl}, tab={win._stack.currentIndex()}")
        finally:
            ws.set_confirm_hook(None)
            mp.start_download_and_focus = orig_focus_dl  # type: ignore[method-assign]
            # 补回占位权重供后续用例使用
            d4s_p.write_bytes(b"\0" * 64)
            d6s_p.write_bytes(b"\0" * 64)
            aria_p.write_bytes(_models_fixture.placeholder_bytes(aria_p.name))

        # 6c) 顶部栏转写引擎下拉仅保留 Transkun 2.0 + Aria-AMT
        tb = win._workspace._transport
        engine_keys = [tb._engine_box.itemData(i) for i in range(tb._engine_box.count())]
        check("T18 顶部栏转写引擎仅保留 transkun 与 aria_amt",
              engine_keys == ["transkun", "aria_amt"], str(engine_keys))

        # 6d) 6 轨分离完成后，Transkun 自动优先切换转写源到「钢琴」
        stem_dir = ws._stem_dir(item)
        fake_stems = []
        for key in ("drums", "bass", "other", "vocals", "guitar", "piano"):
            p = stem_dir / f"{key}.wav"
            shutil.copy2(wav, p)
            fake_stems.append(Stem(key=key, name=key, path=p, duration=1.0, sample_rate=44100, channels=2))
        item.stems = fake_stems
        item.selected_engine = "transkun"
        item.selected_source = "original"

        # 构造一个模拟完成的分离任务触发 _on_task_finished
        fake_task = SimpleNamespace(
            id="t_sep_6s",
            kind="separate",
            state=__import__("midi_ai.core.tasks", fromlist=["TaskState"]).TaskState.DONE,
            progress=1.0,
            stage="分离完成",
            meta={"song_id": item.song_id, "sep_model": "demucs_6s"},
            result={"stems": fake_stems, "sep_model": "demucs_6s"},
            error="",
        )
        ws._task_index[fake_task.id] = 0
        ws._task_items[fake_task.id] = item
        orig_get = tm.get
        tm.get = lambda tid: fake_task if tid == fake_task.id else orig_get(tid)  # type: ignore[method-assign]
        try:
            ws._on_task_finished(fake_task.id)
            app.processEvents()
        finally:
            tm.get = orig_get  # type: ignore[method-assign]

        check("T19a 6 轨分离完成且引擎为 Transkun 时自动切转写源为 piano",
              item.selected_source == "piano", item.selected_source)
        check("T19b 左侧来源下拉框同步显示「分离：钢琴」",
              ws._panel._source_box.currentData() == "piano",
              str(ws._panel._source_box.currentData()))
    finally:
        win.close()
        tm.shutdown()
        _models_fixture.restore(backup)


def main() -> int:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_vram_tier_"))
    try:
        test_vram_tiers_and_oom()
        test_multifile_download_and_fast_failover(tmp)
        test_single_gpu_residency()
        test_separation_oom_and_mirrors(tmp)
        test_aria_amt_transcriber_and_oom(tmp)
        test_gui_integration(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n显存分档与多模型扩展回归：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    if failed:
        print("失败项：" + "；".join(failed))
        return 1
    print("VRAM 分档与多模型扩展回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
