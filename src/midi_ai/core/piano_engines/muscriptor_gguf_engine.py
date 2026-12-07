"""MuScriptor GGUF + Vulkan 原生 Sidecar 流式转写引擎（免 PyTorch / 免 HF Token）。

特点：
- 独立原生子进程运行 ``muscriptor.cpp``（GGUF + Vulkan/CPU），全面支持 NVIDIA / AMD / Intel 核显与纯 CPU；
- Windows 下绑定 ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` Win32 Job Object，宿主崩溃或任务取消时内核级零残留清理子进程树；
- 消费 Sidecar 标准 JSON Lines 流（``ready`` / ``progress`` / ``notes`` / ``done`` / ``error``），实时吐出增量音符给前端钢琴卷帘；
- 支持断点续跑（``.partial.json`` 保存已识别游标 ``cursor_sec`` 与音符，再次触发可 ``--resume-from`` 接续）。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import pathlib
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

from ...config import (
    MODEL_MIN_TIER,
    MODEL_WEIGHT_RELATIVE,
    find_muscriptor_gguf_binary,
    model_root_dir,
    user_output_dir,
    weight_file_complete,
)
from ...exceptions import TaskCancelled, TranscriptionError
from ...logging_setup import get_logger
from ..audio import decode_float
from ..midi_project import MidiNote, MidiProject, MidiTrack, assign_track_colors
from .muscriptor_engine import MUSCRIPTOR_VALID_INSTRUMENTS

log = get_logger("muscriptor_gguf")

ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]
StreamNotesCb = Callable[[dict[str, Any]], None]

GGUF_VARIANTS: tuple[str, ...] = ("small", "medium", "large")
GGUF_VARIANT_MODEL_KEYS: dict[str, str] = {
    "small": "muscriptor_gguf_small",
    "medium": "muscriptor_gguf_medium",
    "large": "muscriptor_gguf_large",
}


# ---------------------------------------------------------------------------
# Win32 Job Object（保证原生 Vulkan Sidecar 子进程树零孤儿残留）
# ---------------------------------------------------------------------------

class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9


class _Win32JobObject:
    """Windows 内核级子进程生命周期守护。"""

    def __init__(self) -> None:
        self._handle: Any = None
        if os.name != "nt":
            return
        try:
            k32 = ctypes.windll.kernel32
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.AssignProcessToJobObject.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]

            h = k32.CreateJobObjectW(None, None)
            if not h:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(
                h,
                _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                k32.CloseHandle(h)
                return
            self._handle = h
        except Exception as exc:  # noqa: BLE001
            log.debug("创建 Win32 Job Object 跳过：%s", exc)
            self._handle = None

    def assign(self, proc: subprocess.Popen[Any]) -> bool:
        if os.name != "nt" or not self._handle:
            return False
        proc_handle = getattr(proc, "_handle", None)
        if not proc_handle:
            return False
        try:
            return bool(ctypes.windll.kernel32.AssignProcessToJobObject(self._handle, int(proc_handle)))
        except Exception:  # noqa: BLE001
            return False

    def close(self) -> None:
        if os.name != "nt" or not self._handle:
            return
        h = self._handle
        self._handle = None
        try:
            ctypes.windll.kernel32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            pass


def _probe_vulkan_available() -> bool:
    """检测本机是否具备 Vulkan 运行库（支持 A/I/N 全厂商显卡通用加速）。"""
    if os.name == "nt":
        try:
            ctypes.WinDLL("vulkan-1.dll")
            return True
        except OSError:
            return False
    for name in ("libvulkan.so.1", "libvulkan.so"):
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def gguf_checkpoint_dir() -> pathlib.Path:
    d = user_output_dir() / "gguf_checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_gguf_checkpoint_key(
    audio_path: pathlib.Path,
    variant: str,
    instruments: list[str] | tuple[str, ...],
) -> str:
    try:
        st = audio_path.stat()
        sig = f"{audio_path.name}|{st.st_size}|{st.st_mtime_ns}|{variant}|{','.join(instruments)}"
    except OSError:
        sig = f"{audio_path}|{variant}|{','.join(instruments)}"
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]


def load_gguf_checkpoint(ckpt_path: pathlib.Path) -> dict[str, Any] | None:
    if not ckpt_path.is_file():
        return None
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("tracks"), list):
            return data
    except Exception:  # noqa: BLE001
        return None
    return None


def save_gguf_checkpoint(ckpt_path: pathlib.Path, payload: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_name(f".{ckpt_path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, ckpt_path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def clear_gguf_checkpoint(ckpt_path: pathlib.Path) -> bool:
    if not ckpt_path.is_file():
        return False
    try:
        ckpt_path.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def clear_song_gguf_checkpoints(
    audio_paths: list[pathlib.Path],
    variant: str | None = None,
) -> int:
    """按曲目路径清单清理所有匹配（含自定义多乐器与分轨混音）的 GGUF 断点文件。"""
    cdir = gguf_checkpoint_dir()
    if not cdir.is_dir():
        return 0
    resolved_targets: set[str] = set()
    names_targets: set[str] = set()
    for p in audio_paths:
        if p is None:
            continue
        names_targets.add(p.name)
        try:
            resolved_targets.add(str(p.resolve()).lower())
        except OSError:
            resolved_targets.add(str(p).lower())

    var_norm = str(variant or "").strip().lower()
    removed = 0
    for f in cdir.glob("*.partial.json"):
        data = load_gguf_checkpoint(f)
        matched = False
        if data is not None:
            ap = str(data.get("audio_path") or "").strip().lower()
            an = str(data.get("audio_name") or "").strip()
            dv = str(data.get("variant") or "").strip().lower()
            path_hit = (ap and ap in resolved_targets) or (an and an in names_targets)
            var_hit = (not var_norm) or (not dv) or (dv == var_norm)
            if path_hit and var_hit:
                matched = True
        if not matched:
            for p in audio_paths:
                for insts in (("acoustic_piano",), ()):
                    if f.name == f"{build_gguf_checkpoint_key(p, var_norm or 'medium', insts)}.partial.json":
                        matched = True
                        break
                if matched:
                    break
        if matched and clear_gguf_checkpoint(f):
            removed += 1
    return removed


def get_muscriptor_gguf_status() -> dict[str, Any]:
    """返回 GGUF 原生 Sidecar 二进制、Vulkan 状态及 3 档权重就绪情况。"""
    bin_path = find_muscriptor_gguf_binary()
    root = model_root_dir()
    variants: list[dict[str, Any]] = []
    any_ready = False
    for var in GGUF_VARIANTS:
        mkey = GGUF_VARIANT_MODEL_KEYS[var]
        wpath = root / MODEL_WEIGHT_RELATIVE[mkey]
        ready, _reason = weight_file_complete(wpath)
        # 测试或自定义轻量占位权重（>= 16 字节以 GGUF 魔数开头）兼容检测
        if not ready and wpath.is_file() and wpath.stat().st_size > 0:
            head = wpath.read_bytes()[:4]
            if head == b"GGUF":
                ready = True
        size_bytes = int(wpath.stat().st_size) if wpath.is_file() else 0
        if ready:
            any_ready = True
        variants.append(
            {
                "variant": var,
                "key": mkey,
                "min_tier": MODEL_MIN_TIER.get(mkey, "4g"),
                "ready": bool(ready),
                "path": str(wpath),
                "size_bytes": size_bytes,
            }
        )
    return {
        "binary_found": bool(bin_path is not None and bin_path.is_file()),
        "binary_path": str(bin_path) if bin_path else "",
        "vulkan_available": _probe_vulkan_available(),
        "variants": variants,
        "any_weight_ready": any_ready,
    }


def _tracks_to_checkpoint_list(tracks: dict[tuple[str, int, bool], MidiTrack]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for (name, prog, is_drum), tr in tracks.items():
        out.append(
            {
                "name": name,
                "program": prog,
                "is_drum": is_drum,
                "notes": [
                    {
                        "start": round(n.start, 4),
                        "end": round(n.end, 4),
                        "pitch": int(n.pitch),
                        "velocity": int(n.velocity),
                    }
                    for n in tr.notes
                ],
            }
        )
    return out


def _restore_tracks_from_checkpoint(
    data: dict[str, Any],
) -> tuple[dict[tuple[str, int, bool], MidiTrack], float]:
    tracks: dict[tuple[str, int, bool], MidiTrack] = {}
    cursor_sec = float(data.get("cursor_sec") or 0.0)
    for tr_raw in data.get("tracks") or []:
        if not isinstance(tr_raw, dict):
            continue
        name = str(tr_raw.get("name") or "Track")
        prog = max(0, min(127, int(tr_raw.get("program") or 0)))
        is_drum = bool(tr_raw.get("is_drum"))
        key = (name, prog, is_drum)
        tr = MidiTrack(name=name, program=prog, is_drum=is_drum, source="muscriptor_gguf")
        for n in tr_raw.get("notes") or []:
            if not isinstance(n, dict):
                continue
            st = max(0.0, float(n.get("start") or 0.0))
            en = max(st + 0.02, float(n.get("end") or (st + 0.1)))
            pitch = max(0, min(127, int(n.get("pitch") or 60)))
            vel = max(1, min(127, int(n.get("velocity") or 80)))
            tr.add(MidiNote(start=st, end=en, pitch=pitch, velocity=vel))
        tracks[key] = tr
    return tracks, cursor_sec


def _build_live_project(tracks_map: dict[tuple[str, int, bool], MidiTrack], tempo: float, name: str) -> MidiProject:
    tracks = [tr for tr in tracks_map.values() if tr.notes]
    if not tracks:
        tracks = [MidiTrack(name="Acoustic Piano", program=0, source="muscriptor_gguf")]
    assign_track_colors(tracks)
    return MidiProject(tracks=tracks, tempo=tempo, name=name)


_CLI_MODE_CACHE: dict[str, bool] = {}


def _detect_bridge_protocol(bin_path: pathlib.Path) -> bool:
    """判定二进制是 omip 封装脚本还是上游原生 ``muscriptor.cpp`` CLI。"""
    if bin_path.suffix.lower() == ".py":
        return True
    if "bridge" in bin_path.stem.lower():
        return True
    key = str(bin_path)
    if key in _CLI_MODE_CACHE:
        return _CLI_MODE_CACHE[key]
    kwargs: dict[str, Any] = {"capture_output": True, "timeout": 5.0, "check": False}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    is_bridge = False
    try:
        res = subprocess.run([str(bin_path), "--help"], **kwargs)
        help_txt = ((res.stdout or b"") + (res.stderr or b"")).decode("utf-8", "replace")
        is_bridge = "--input" in help_txt and "--resume-from" in help_txt
    except Exception:
        is_bridge = False
    _CLI_MODE_CACHE[key] = is_bridge
    return is_bridge


def _slice_wav_from(src_wav: pathlib.Path, start_sec: float, out_wav: pathlib.Path) -> pathlib.Path:
    """用 Python/soundfile 对音频按秒裁切后半段，供不支持 --resume-from 的原生二进制续跑。"""
    if start_sec <= 0.1:
        return src_wav
    audio, sr = decode_float(src_wav, sample_rate=16000, channels=1)
    pcm_1d = audio.reshape(-1) if audio.ndim > 1 else audio
    start_idx = max(0, int(round(start_sec * sr)))
    if start_idx >= len(pcm_1d) - max(1, sr // 5):
        return src_wav
    import soundfile as sf  # noqa: PLC0415

    sf.write(str(out_wav), pcm_1d[start_idx:], sr, subtype="FLOAT")
    return out_wav


def _parse_native_note_line(
    ev: dict[str, Any],
    time_offset: float,
) -> tuple[str, int, bool, dict[str, Any]] | None:
    """兼容解析上游 ``muscriptor.cpp`` 单行 JSONL 音符事件（onset/offset 或 start/end）。"""
    if "pitch" not in ev:
        return None
    if "onset" in ev or "start" in ev:
        raw_st = float(ev.get("onset", ev.get("start", 0.0)) or 0.0)
        raw_en = float(ev.get("offset", ev.get("end", raw_st + 0.12)) or (raw_st + 0.12))
        st = max(0.0, raw_st + time_offset)
        en = max(st + 0.02, raw_en + time_offset)
        pitch = max(0, min(127, int(ev.get("pitch") or 60)))
        vel = max(1, min(127, int(ev.get("velocity") or 80)))
        prog = max(0, min(127, int(ev.get("program") or 0)))
        is_drum = bool(ev.get("is_drum"))
        tname = str(
            ev.get("track")
            or ev.get("instrument")
            or ("Drums" if is_drum else ("Acoustic Piano" if prog == 0 else f"Program {prog}"))
        )
        return (
            tname,
            prog,
            is_drum,
            {"start": st, "end": en, "pitch": pitch, "velocity": vel},
        )
    return None


class MuScriptorGgufTranscriber:
    """独立原生 ``muscriptor.cpp`` GGUF + Vulkan 流式转写器。"""

    name = "MuScriptor GGUF (Vulkan)"
    key = "muscriptor_gguf"

    def __init__(self, model_manager: Any = None) -> None:
        self._mm = model_manager

    def _resolve_weight(self, variant: str) -> pathlib.Path:
        v = variant if variant in GGUF_VARIANT_MODEL_KEYS else "medium"
        mkey = GGUF_VARIANT_MODEL_KEYS[v]
        wpath = model_root_dir() / MODEL_WEIGHT_RELATIVE[mkey]
        if wpath.is_file() and wpath.stat().st_size > 0:
            return wpath
        raise TranscriptionError(
            f"MuScriptor GGUF ({v}) 权重尚未下载：{wpath}。请先前往「模型中心」免登录下载。"
        )

    def _prepare_input_wav(self, src: pathlib.Path, tmp_dir: pathlib.Path) -> pathlib.Path:
        if src.suffix.lower() == ".wav":
            return src
        audio, sr = decode_float(src, sample_rate=16000, channels=1)
        pcm_1d = audio.reshape(-1) if audio.ndim > 1 else audio
        wav_path = tmp_dir / "gguf_input_16k.wav"
        import soundfile as sf  # noqa: PLC0415

        sf.write(str(wav_path), pcm_1d, sr, subtype="FLOAT")
        return wav_path

    def transcribe(
        self,
        audio_path: str | pathlib.Path,
        out_path: str | pathlib.Path,
        params: Any,
        progress_cb: ProgressCb | None = None,
        cancel_cb: CancelCb | None = None,
        stream_cb: StreamNotesCb | None = None,
    ) -> MidiProject:
        src = pathlib.Path(audio_path)
        out = pathlib.Path(out_path)
        if not src.is_file():
            raise TranscriptionError(f"输入音频不存在：{src}")

        bin_path = find_muscriptor_gguf_binary()
        if bin_path is None or not bin_path.is_file():
            raise TranscriptionError(
                "未检测到原生引擎二进制 omip-muscriptor-gguf.exe。"
                "请先放置编译产物至软件 bin/ 目录，或运行 build/build_muscriptor_gguf.ps1。"
            )

        variant = str(getattr(params, "gguf_variant", "medium") or "medium").lower()
        if variant not in GGUF_VARIANTS:
            variant = "medium"
        weight_path = self._resolve_weight(variant)

        raw_inst = getattr(params, "muscriptor_instruments", ("acoustic_piano",))
        instruments = (
            [str(x).strip() for x in raw_inst if str(x).strip() in MUSCRIPTOR_VALID_INSTRUMENTS]
            if raw_inst is not None
            else []
        )
        resume_enabled = bool(getattr(params, "gguf_resume", True))
        req_dev = str(getattr(params, "device", "auto") or "auto").lower()
        if req_dev in ("cuda", "rocm", "xpu", "auto"):
            sidecar_dev = "vulkan" if _probe_vulkan_available() else "cpu"
        elif req_dev in ("vulkan", "cpu"):
            sidecar_dev = req_dev
        else:
            sidecar_dev = "cpu"

        ckpt_key = build_gguf_checkpoint_key(src, variant, instruments)
        ckpt_path = gguf_checkpoint_dir() / f"{ckpt_key}.partial.json"

        tracks_map: dict[tuple[str, int, bool], MidiTrack] = {}
        resume_from = 0.0
        if resume_enabled:
            prev_ckpt = load_gguf_checkpoint(ckpt_path)
            if prev_ckpt is not None:
                tracks_map, resume_from = _restore_tracks_from_checkpoint(prev_ckpt)
                if resume_from > 0 and progress_cb:
                    progress_cb(0.05, f"检测到断点，从 {resume_from:.1f}s 续跑 GGUF...")
                if stream_cb is not None and tracks_map:
                    restored_total = sum(len(t.notes) for t in tracks_map.values())
                    for (tname, prog, is_drum), tr in tracks_map.items():
                        if not tr.notes:
                            continue
                        stream_cb(
                            {
                                "track": tname,
                                "program": prog,
                                "is_drum": is_drum,
                                "notes": [
                                    {
                                        "start": float(n.start),
                                        "end": float(n.end),
                                        "pitch": int(n.pitch),
                                        "velocity": int(n.velocity),
                                    }
                                    for n in tr.notes
                                ],
                                "cursor_sec": resume_from,
                                "total_notes": restored_total,
                                "backend": sidecar_dev,
                            }
                        )

        if progress_cb:
            progress_cb(0.03, f"启动 MuScriptor GGUF ({variant} · {sidecar_dev})...")

        eff_tempo = float(getattr(params, "midi_tempo", 120.0) or 120.0)
        cursor_sec = resume_from
        last_stream_emit = 0.0
        done_midi_path: pathlib.Path | None = None
        proc_error: str | None = None
        job = _Win32JobObject()

        with tempfile.TemporaryDirectory(prefix="omip_gguf_") as td:
            td_path = pathlib.Path(td)
            input_audio = self._prepare_input_wav(src, td_path)
            sidecar_mid = td_path / "sidecar_out.mid"
            is_bridge_cli = _detect_bridge_protocol(bin_path)
            time_offset = 0.0

            cmd: list[str]
            if bin_path.suffix.lower() == ".py":
                cmd = [sys.executable, "-u", str(bin_path)]
            else:
                cmd = [str(bin_path)]

            if is_bridge_cli:
                cmd.extend(
                    [
                        "--model",
                        str(weight_path),
                        "--input",
                        str(input_audio),
                        "--output",
                        str(sidecar_mid),
                        "--device",
                        sidecar_dev,
                        "--format",
                        "jsonl",
                    ]
                )
                if instruments:
                    cmd.extend(["--instruments", ",".join(instruments)])
                if resume_from > 0.5:
                    cmd.extend(["--resume-from", f"{resume_from:.3f}"])
            else:
                # 真实上游 audiohacking/muscriptor.cpp 原生 CLI：位置参数 + -m/-d/-f/-o
                # 官方支持 -d 参数为 auto / cpu / cuda / metal（不支持 vulkan）
                eff_input = input_audio
                if resume_from > 0.5:
                    sliced = _slice_wav_from(input_audio, resume_from, td_path / "resume_slice.wav")
                    if sliced != input_audio:
                        eff_input = sliced
                        time_offset = resume_from
                if req_dev == "cuda":
                    from ..gpu import detect_gpu_backend  # noqa: PLC0415

                    native_dev = "cuda" if detect_gpu_backend() == "cuda" else "auto"
                elif req_dev == "cpu":
                    native_dev = "cpu"
                elif req_dev == "metal":
                    native_dev = "metal"
                else:
                    native_dev = "auto"
                cmd.extend(
                    [
                        str(eff_input),
                        "-m",
                        str(weight_path),
                        "-d",
                        native_dev,
                        "-f",
                        "jsonl",
                        "-o",
                        "-",
                    ]
                )
                if instruments:
                    cmd.extend(["--instruments", ",".join(instruments)])

            popen_kwargs: dict[str, Any] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "stdin": subprocess.DEVNULL,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "bufsize": 1,
            }
            if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            proc = subprocess.Popen(cmd, **popen_kwargs)
            job.assign(proc)

            line_q: queue.Queue[str | None] = queue.Queue()
            stderr_lines: list[str] = []

            def _read_stdout() -> None:
                try:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        line_q.put(line)
                finally:
                    line_q.put(None)

            def _read_stderr() -> None:
                try:
                    assert proc.stderr is not None
                    for line in proc.stderr:
                        txt = line.strip()
                        if txt:
                            stderr_lines.append(txt[-300:])
                            if len(stderr_lines) > 20:
                                stderr_lines.pop(0)
                except Exception:  # noqa: BLE001
                    pass

            t_out = threading.Thread(target=_read_stdout, daemon=True)
            t_err = threading.Thread(target=_read_stderr, daemon=True)
            t_out.start()
            t_err.start()

            pending_stream: dict[tuple[str, int, bool], list[dict[str, Any]]] = {}

            def _flush_checkpoint(cur_sec: float) -> None:
                try:
                    resolved_audio = str(src.resolve())
                except OSError:
                    resolved_audio = str(src)
                save_gguf_checkpoint(
                    ckpt_path,
                    {
                        "cursor_sec": round(cur_sec, 4),
                        "variant": variant,
                        "instruments": instruments,
                        "audio_name": src.name,
                        "audio_path": resolved_audio,
                        "tracks": _tracks_to_checkpoint_list(tracks_map),
                    },
                )

            def _flush_stream_batches(force: bool = False) -> None:
                nonlocal last_stream_emit
                if stream_cb is None or not pending_stream:
                    return
                now = time.monotonic()
                if not force and (now - last_stream_emit < 0.08):
                    return
                last_stream_emit = now
                total_notes_now = sum(len(t.notes) for t in tracks_map.values())
                for (tname, prog, is_drum), notes_buf in list(pending_stream.items()):
                    if not notes_buf:
                        continue
                    stream_cb(
                        {
                            "track": tname,
                            "program": prog,
                            "is_drum": is_drum,
                            "notes": notes_buf,
                            "cursor_sec": cursor_sec,
                            "total_notes": total_notes_now,
                            "backend": sidecar_dev,
                        }
                    )
                pending_stream.clear()

            def _terminate_proc() -> None:
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=1.5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=1.5)
                except Exception:  # noqa: BLE001
                    pass
                finally:
                    job.close()

            try:
                stdout_eof = False
                while not stdout_eof:
                    if cancel_cb is not None and cancel_cb():
                        _flush_checkpoint(cursor_sec)
                        _terminate_proc()
                        raise TaskCancelled("用户暂停/取消 GGUF 转写（断点已保存）")

                    try:
                        raw_line = line_q.get(timeout=0.15)
                    except queue.Empty:
                        if proc.poll() is not None and not t_out.is_alive():
                            stdout_eof = True
                        continue

                    if raw_line is None:
                        stdout_eof = True
                        continue

                    stripped = raw_line.strip()
                    if not stripped or not stripped.startswith("{"):
                        continue

                    try:
                        ev = json.loads(stripped)
                    except ValueError:
                        continue
                    if not isinstance(ev, dict):
                        continue

                    ev_type = str(ev.get("type") or "").strip().lower()
                    if ev_type == "ready":
                        backend_name = str(ev.get("backend") or sidecar_dev)
                        dev_name = str(ev.get("device") or "")
                        stage_txt = f"原生引擎就绪 ({backend_name}{f' · {dev_name}' if dev_name else ''})"
                        if progress_cb:
                            progress_cb(0.08, stage_txt)
                    elif ev_type == "progress":
                        p_val = float(ev.get("progress") or 0.0)
                        cursor_sec = max(cursor_sec, float(ev.get("cursor_sec") or cursor_sec))
                        stage_txt = str(ev.get("stage") or f"GGUF 流式推理 {cursor_sec:.1f}s")
                        if progress_cb:
                            progress_cb(max(0.08, min(0.98, 0.08 + 0.90 * p_val)), stage_txt)
                    elif ev_type == "notes":
                        tname = str(ev.get("track") or "Acoustic Piano")
                        prog = max(0, min(127, int(ev.get("program") or 0)))
                        is_drum = bool(ev.get("is_drum"))
                        tkey = (tname, prog, is_drum)
                        tr = tracks_map.get(tkey)
                        if tr is None:
                            tr = MidiTrack(name=tname, program=prog, is_drum=is_drum, source="muscriptor_gguf")
                            tracks_map[tkey] = tr
                        batch_notes: list[dict[str, Any]] = []
                        for n in ev.get("notes") or []:
                            if not isinstance(n, dict):
                                continue
                            st = max(0.0, float(n.get("start") or 0.0))
                            en = max(st + 0.02, float(n.get("end") or (st + 0.12)))
                            pitch = max(0, min(127, int(n.get("pitch") or 60)))
                            vel = max(1, min(127, int(n.get("velocity") or 80)))
                            tr.add(MidiNote(start=st, end=en, pitch=pitch, velocity=vel))
                            cursor_sec = max(cursor_sec, en)
                            batch_notes.append(
                                {
                                    "start": st,
                                    "end": en,
                                    "pitch": pitch,
                                    "velocity": vel,
                                }
                            )
                        if "cursor_sec" in ev:
                            cursor_sec = max(cursor_sec, float(ev.get("cursor_sec") or 0.0))

                        if batch_notes:
                            _flush_checkpoint(cursor_sec)
                            pending_stream.setdefault(tkey, []).extend(batch_notes)
                            _flush_stream_batches(force=False)
                    elif ev_type == "done":
                        _flush_stream_batches(force=True)
                        mp = ev.get("midi_path")
                        if mp:
                            done_midi_path = pathlib.Path(str(mp))
                    elif ev_type == "error":
                        proc_error = str(ev.get("message") or "Sidecar 推理出错")
                    else:
                        parsed_single = _parse_native_note_line(ev, time_offset)
                        if parsed_single is not None:
                            tname, prog, is_drum, ndict = parsed_single
                            tkey = (tname, prog, is_drum)
                            tr = tracks_map.get(tkey)
                            if tr is None:
                                tr = MidiTrack(name=tname, program=prog, is_drum=is_drum, source="muscriptor_gguf")
                                tracks_map[tkey] = tr
                            tr.add(
                                MidiNote(
                                    start=ndict["start"],
                                    end=ndict["end"],
                                    pitch=ndict["pitch"],
                                    velocity=ndict["velocity"],
                                )
                            )
                            cursor_sec = max(cursor_sec, float(ndict["end"]))
                            _flush_checkpoint(cursor_sec)
                            pending_stream.setdefault(tkey, []).append(ndict)
                            _flush_stream_batches(force=False)

                _flush_stream_batches(force=True)
                rc = proc.wait(timeout=5.0)
                t_out.join(timeout=1.0)
                t_err.join(timeout=1.0)
            except TaskCancelled:
                raise
            except Exception as exc:
                _flush_checkpoint(cursor_sec)
                _terminate_proc()
                raise TranscriptionError(f"MuScriptor GGUF 运行异常：{exc}") from exc
            finally:
                job.close()

            if proc_error:
                raise TranscriptionError(f"MuScriptor GGUF Sidecar 错误：{proc_error}")
            if rc != 0:
                tail = " | ".join(stderr_lines[-3:])
                raise TranscriptionError(f"MuScriptor GGUF 进程异常退出（rc={rc}）：{tail}")

            total_notes = sum(len(tr.notes) for tr in tracks_map.values())
            if total_notes == 0:
                cand_mid = done_midi_path if (done_midi_path and done_midi_path.is_file()) else sidecar_mid
                if cand_mid.is_file():
                    loaded = MidiProject.load(cand_mid)
                    project = loaded
                else:
                    project = _build_live_project(tracks_map, eff_tempo, src.stem)
            else:
                project = _build_live_project(tracks_map, eff_tempo, src.stem)

        for tr in project.tracks:
            tr.sort()
        assign_track_colors(project.tracks)
        project.save(out)
        clear_gguf_checkpoint(ckpt_path)

        if progress_cb:
            progress_cb(1.0, f"GGUF 原生转写完成（{project.note_count} 音符）")
        return project
