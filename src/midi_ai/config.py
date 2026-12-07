"""全局配置：路径、常量、运行时环境。

设计要点：
- 开发态（``python -m midi_ai``）与打包态（PyInstaller onedir）使用同一套路径解析。
- ffmpeg / ffprobe 指向项目内 ``tools/ffmpeg``，不依赖系统 PATH。
- 输出、缓存、日志都落在项目内，绝不写入用户原始音频目录。
"""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import json
import os
import pathlib
import re
import shutil
import stat
import sys
import threading
import zipfile
from typing import Any

APP_NAME = "omip"
APP_EN_NAME = "omip"
APP_VERSION = "1.1.2"

# ---------------------------------------------------------------------------
# 路径解析
# ---------------------------------------------------------------------------


def project_root() -> pathlib.Path:
    """项目根目录。

    开发态：``src/midi_ai/config.py`` → ``parents[2]`` = 项目根。
    打包态：``sys.executable`` 所在目录（onedir 的 exe 目录）。
    """
    if getattr(sys, "frozen", False):
        return pathlib.Path(sys.executable).resolve().parent
    return pathlib.Path(__file__).resolve().parents[2]


def _package_dir() -> pathlib.Path:
    """``midi_ai`` 包目录（含 resources）。"""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return pathlib.Path(meipass) / "midi_ai"
        return pathlib.Path(sys.executable).resolve().parent / "midi_ai"
    return pathlib.Path(__file__).resolve().parent


PROJECT_ROOT = project_root()
PACKAGE_DIR = _package_dir()
RESOURCES_DIR = PACKAGE_DIR / "resources"
FONT_DIR = RESOURCES_DIR / "fonts"

# 正式发行默认音色：MuseScore General（MIT，仓库内即 FluidR3Mono_GM.sf3 的精确副本）。
DEFAULT_SOUNDFONT = FONT_DIR / "MuseScore_General.sf3"
LICENSE_DIR = RESOURCES_DIR / "licenses"

TOOLS_DIR = PROJECT_ROOT / "tools"
FFMPEG_DIR = TOOLS_DIR / "ffmpeg"
FFMPEG = FFMPEG_DIR / "ffmpeg.exe"
FFPROBE = FFMPEG_DIR / "ffprobe.exe"


# ---------------------------------------------------------------------------
# 用户可写目录（打包态必须写到 %LOCALAPPDATA%，安装目录可能只读）
# ---------------------------------------------------------------------------


def _is_dir_writable(path: pathlib.Path) -> bool:
    """探测目录是否可写（用于 Program Files 等只读安装目录兜底）。"""
    try:
        if not path.exists():
            return False
        probe = path / f".omip_write_probe_{os.getpid()}_{threading.get_ident()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _fallback_localappdata_dir() -> pathlib.Path:
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        base = str(pathlib.Path.home() / "AppData" / "Local")
    return pathlib.Path(base) / APP_NAME


def user_data_dir() -> pathlib.Path:
    """用户级数据目录。

    打包态或安装目录只读时（如 Program Files）：自动回退 ``%LOCALAPPDATA%\\omip``；
    可写开发态：项目内 ``.user_data``，避免污染系统目录。
    """
    if getattr(sys, "frozen", False) or not _is_dir_writable(PROJECT_ROOT):
        return _fallback_localappdata_dir()
    return PROJECT_ROOT / ".user_data"


def user_ffmpeg_dir() -> pathlib.Path:
    """用户目录内零配置安装的 LGPL FFmpeg 目录。"""
    return user_data_dir() / "tools" / "ffmpeg"


USER_DATA_DIR = user_data_dir()
USER_FONT_DIR = USER_DATA_DIR / "fonts"

# ---------------------------------------------------------------------------
# 本地设置持久化（模型存放目录等）
# ---------------------------------------------------------------------------
#
# 只保存「用户显式改过」的偏好，文件缺失 / 损坏时静默回退默认值。
# 写盘走临时文件 + os.replace，避免写一半被中断留下坏 JSON。

SETTINGS_PATH = USER_DATA_DIR / "settings.json"
_CACHE_LOCK = threading.Lock()
_SETTINGS_WRITE_LOCK = threading.RLock()
_SETTINGS_GEN: int = 0
_SETTINGS_CACHE: tuple[str, int, int, dict[str, Any]] | None = None
_WEIGHT_COMPLETE_CACHE: dict[tuple[str, int, int], tuple[bool, str]] = {}
_WEIGHT_CACHE_MIN_BYTES = 65536


def load_app_settings() -> dict[str, Any]:
    """读取本地设置；缺失 / 损坏时返回空字典（按 mtime_ns + size 线程安全缓存）。"""
    global _SETTINGS_CACHE
    try:
        target_path = SETTINGS_PATH
        st = target_path.stat()
        key = (str(target_path), st.st_mtime_ns, st.st_size)
        with _CACHE_LOCK:
            gen = _SETTINGS_GEN
            cached = _SETTINGS_CACHE
            if cached is not None and cached[:3] == key:
                return dict(cached[3])
        with target_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        with _CACHE_LOCK:
            _SETTINGS_CACHE = None
        return {}
    if isinstance(data, dict):
        with _CACHE_LOCK:
            if _SETTINGS_GEN == gen:
                _SETTINGS_CACHE = (key[0], key[1], key[2], dict(data))
        return data
    with _CACHE_LOCK:
        if _SETTINGS_GEN == gen:
            _SETTINGS_CACHE = None
    return {}


def save_app_settings(data: dict[str, Any]) -> None:
    """原子写回本地设置（线程安全）。"""
    global _SETTINGS_CACHE, _SETTINGS_GEN
    with _SETTINGS_WRITE_LOCK:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = SETTINGS_PATH.with_name(
            f".{SETTINGS_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            tmp.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(tmp, SETTINGS_PATH)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        with _CACHE_LOCK:
            _SETTINGS_GEN += 1
            _SETTINGS_CACHE = None


def update_app_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """线程安全地以「读-改-写」方式合并持久化设置。"""
    with _SETTINGS_WRITE_LOCK:
        data = load_app_settings()
        data.update(updates)
        save_app_settings(data)
        return data


def model_root_dir() -> pathlib.Path:
    """模型权重存放根目录：用户自定义优先，未设置 / 已失效时回退默认缓存目录。"""
    raw = load_app_settings().get("model_dir")
    if raw:
        try:
            candidate = pathlib.Path(str(raw)).expanduser()
            if candidate.is_dir():
                return candidate
        except OSError:
            pass
    return MODEL_DIR


def set_model_root_dir(path: os.PathLike | str) -> pathlib.Path:
    """设置并持久化模型存放根目录。"""
    target = pathlib.Path(path).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    update_app_settings({"model_dir": str(target)})
    os.environ["TORCH_HOME"] = str(target)
    return target


_LEGACY_SEPARATION_MAP: dict[str, str] = {
    "demucs_6s": "bs_roformer_6s",
    "mel_band_roformer": "bs_roformer_6s",
}

DEFAULT_UPDATE_SOURCE_URL = "https://api.github.com/repos/licawaca/omip/releases/latest"


def default_separation_model() -> str:
    """读取持久化的默认分离模型；自动迁移旧版 ``demucs_6s`` 配置至 ``bs_roformer_6s``。"""
    raw = str(load_app_settings().get("separation_model") or "").strip()
    raw = _LEGACY_SEPARATION_MAP.get(raw, raw)
    valid = {k for k, *_ in SEPARATION_MODELS}
    return raw if raw in valid else "bs_roformer_hyperace_2stage"


def set_default_separation_model(key: str) -> str:
    """持久化用户选择的默认分离模型（兼容旧键自动迁移）。"""
    mapped = _LEGACY_SEPARATION_MAP.get(str(key).strip(), str(key).strip())
    valid = {k for k, *_ in SEPARATION_MODELS}
    chosen = mapped if mapped in valid else "bs_roformer_hyperace_2stage"
    update_app_settings({"separation_model": chosen})
    return chosen


def default_transcription_engine() -> str:
    """读取默认钢琴转写引擎（默认 ``ensemble_pro``）。"""
    raw = str(load_app_settings().get("transcription_engine") or "").strip()
    valid = {
        "ensemble_ultra",
        "ensemble_pro",
        "transkun",
        "aria_amt",
        "bytedance_hr",
        "muscriptor_medium",
        "muscriptor_large",
        "muscriptor_gguf",
        "vocal_rmvpe",
        "drum_adtof",
    }
    return raw if raw in valid else "ensemble_pro"


def set_default_transcription_engine(key: str) -> str:
    valid = {
        "ensemble_ultra",
        "ensemble_pro",
        "transkun",
        "aria_amt",
        "bytedance_hr",
        "muscriptor_medium",
        "muscriptor_large",
        "muscriptor_gguf",
        "vocal_rmvpe",
        "drum_adtof",
    }
    chosen = key if key in valid else "ensemble_pro"
    update_app_settings({"transcription_engine": chosen})
    return chosen


def update_source_url() -> str:
    raw = str(load_app_settings().get("update_source_url") or "").strip()
    return raw or DEFAULT_UPDATE_SOURCE_URL


def set_update_source_url(url: str) -> str:
    cleaned = str(url or "").strip() or DEFAULT_UPDATE_SOURCE_URL
    update_app_settings({"update_source_url": cleaned})
    return cleaned


def auto_check_update_enabled() -> bool:
    """是否每次启动自动静默检查更新（默认开启）。"""
    raw = load_app_settings().get("auto_check_update")
    if isinstance(raw, bool):
        return raw
    return True


def set_auto_check_update(enabled: bool) -> bool:
    val = bool(enabled)
    update_app_settings({"auto_check_update": val})
    return val


def disable_animations_enabled() -> bool:
    """是否关闭全部界面动画效果（默认 False = 保留流畅动效）。"""
    raw = load_app_settings().get("disable_animations")
    if isinstance(raw, bool):
        return raw
    return False


def set_disable_animations(enabled: bool) -> bool:
    val = bool(enabled)
    update_app_settings({"disable_animations": val})
    return val


def highlight_repaired_notes_enabled() -> bool:
    """是否始终以黄色高亮局部重扒新增/改动音符（默认 False = 仅悬停顶部淡黄条时高亮）。"""
    raw = load_app_settings().get("highlight_repaired_notes")
    if isinstance(raw, bool):
        return raw
    return False


def set_highlight_repaired_notes(enabled: bool) -> bool:
    val = bool(enabled)
    update_app_settings({"highlight_repaired_notes": val})
    return val


SUPPORTED_LANGUAGES: tuple[str, ...] = ("zh-CN", "en", "zh-TW", "ja", "ru")


def default_language() -> str:
    """读取用户界面语言偏好（非法值自动回退简体中文 ``zh-CN``）。"""
    raw = str(load_app_settings().get("language") or "").strip()
    return raw if raw in SUPPORTED_LANGUAGES else "zh-CN"


def set_default_language(lang: str) -> str:
    cleaned = str(lang or "").strip()
    chosen = cleaned if cleaned in SUPPORTED_LANGUAGES else "zh-CN"
    update_app_settings({"language": chosen})
    return chosen


def default_device_pref() -> str:
    """读取首选计算设备（auto / cuda / xpu / cpu）。"""
    raw = str(load_app_settings().get("device") or "auto").strip().lower()
    if raw == "rocm":
        raw = "cuda"
    return raw if raw in {"auto", "cuda", "xpu", "cpu"} else "auto"


def set_default_device_pref(device: str) -> str:
    raw = str(device or "auto").strip().lower()
    if raw == "rocm":
        raw = "cuda"
    chosen = raw if raw in {"auto", "cuda", "xpu", "cpu"} else "auto"
    update_app_settings({"device": chosen})
    return chosen


def user_output_dir() -> pathlib.Path:
    """默认输出目录：用户自定义有效时优先，否则回退 ``OUTPUT_DIR``。"""
    raw = load_app_settings().get("output_dir")
    if raw:
        try:
            candidate = pathlib.Path(str(raw)).expanduser()
            if candidate.is_dir():
                return candidate
        except OSError:
            pass
    return OUTPUT_DIR


def set_user_output_dir(path: os.PathLike | str) -> pathlib.Path:
    target = pathlib.Path(path).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    update_app_settings({"output_dir": str(target)})
    return target


DEFAULT_ADVANCED_TRANSCRIBE: dict[str, Any] = {
    "onset_threshold": 0.5,
    "frame_threshold": 0.3,
    "minimum_note_length": 60.0,
    "segment_size": 16.0,
    "segment_hop": 8.0,
    "discard_second_half": False,
    "merge_incomplete": True,
}


def default_advanced_transcribe_params() -> dict[str, Any]:
    """读取可持久化高级转写参数，缺失字段自动填充默认值。"""
    raw = load_app_settings().get("advanced_transcribe")
    merged = dict(DEFAULT_ADVANCED_TRANSCRIBE)
    if isinstance(raw, dict):
        for k, default_val in DEFAULT_ADVANCED_TRANSCRIBE.items():
            if k not in raw:
                continue
            val = raw[k]
            try:
                if isinstance(default_val, bool):
                    merged[k] = bool(val)
                else:
                    merged[k] = float(val)
            except (TypeError, ValueError):
                pass
    # 旧版本默认 segment_hop=4.0 会触发 Transkun 4x 重叠碎音拼接 Bug；仅当显式沿用旧默认组合时自动升级到原生 8.0s
    if (
        abs(float(merged.get("segment_hop", 8.0)) - 4.0) < 1e-6
        and abs(float(merged.get("segment_size", 16.0)) - 16.0) < 1e-6
        and not bool(merged.get("discard_second_half", False))
    ):
        merged["segment_hop"] = 8.0
    return merged


def set_advanced_transcribe_params(patch: dict[str, Any]) -> dict[str, Any]:
    """合并并持久化高级转写参数。"""
    cur = default_advanced_transcribe_params()
    if isinstance(patch, dict):
        for k, default_val in DEFAULT_ADVANCED_TRANSCRIBE.items():
            if k not in patch:
                continue
            val = patch[k]
            try:
                if isinstance(default_val, bool):
                    cur[k] = bool(val)
                else:
                    cur[k] = float(val)
            except (TypeError, ValueError):
                pass
    update_app_settings({"advanced_transcribe": cur})
    return cur


_SECRET_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{6,}")


def mask_secret(text: str) -> str:
    """对日志和错误消息中的 Hugging Face Token 进行不可逆打码脱敏。"""
    if not text:
        return ""
    return _SECRET_TOKEN_RE.sub("hf_***", str(text))


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_byte)),
    ]


def _dpapi_protect(raw_bytes: bytes) -> bytes:
    if os.name != "nt":
        return base64.b64encode(raw_bytes)
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    in_blob = _DATA_BLOB(len(raw_bytes), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_byte)))
    out_blob = _DATA_BLOB()
    if not crypt32.CryptProtectData(
        ctypes.byref(in_blob), "omip_hf_token", None, None, None, 0x01, ctypes.byref(out_blob)
    ):
        raise OSError("Windows DPAPI CryptProtectData 失败")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(cipher_bytes: bytes) -> bytes:
    if os.name != "nt":
        return base64.b64decode(cipher_bytes)
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_buf = ctypes.create_string_buffer(cipher_bytes, len(cipher_bytes))
    in_blob = _DATA_BLOB(len(cipher_bytes), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_byte)))
    out_blob = _DATA_BLOB()
    if not crypt32.CryptUnprotectData(
        ctypes.byref(in_blob), None, None, None, None, 0x01, ctypes.byref(out_blob)
    ):
        raise OSError("Windows DPAPI CryptUnprotectData 失败")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def save_hf_token(token: str) -> None:
    """使用 Windows DPAPI 加密保存 HF Token（绝不以明文写入 settings.json）。"""
    cleaned = str(token or "").strip()
    if not cleaned:
        delete_hf_token()
        return
    encrypted = _dpapi_protect(cleaned.encode("utf-8"))
    b64 = base64.b64encode(encrypted).decode("ascii")
    with _SETTINGS_WRITE_LOCK:
        data = load_app_settings()
        data.pop("hf_token", None)
        data.pop("huggingface_token", None)
        data["hf_token_dpapi"] = b64
        save_app_settings(data)


def load_hf_token() -> str:
    """读取并解密已保存的 HF Token；未配置或损坏时返回空串。"""
    raw = load_app_settings().get("hf_token_dpapi")
    if not raw:
        return ""
    try:
        cipher = base64.b64decode(str(raw).encode("ascii"))
        return _dpapi_unprotect(cipher).decode("utf-8").strip()
    except Exception:
        return ""


def delete_hf_token() -> None:
    with _SETTINGS_WRITE_LOCK:
        data = load_app_settings()
        data.pop("hf_token", None)
        data.pop("huggingface_token", None)
        data.pop("hf_token_dpapi", None)
        save_app_settings(data)


def has_hf_token() -> bool:
    return bool(load_hf_token())

# 输出 / 缓存 / 日志 / 模型缓存的根目录：
# 开发态在项目内；打包态或只读目录回退到用户目录。
_USE_USER_ROOT = getattr(sys, "frozen", False) or not _is_dir_writable(PROJECT_ROOT)
WRITE_ROOT = USER_DATA_DIR if _USE_USER_ROOT else PROJECT_ROOT

OUTPUT_DIR = WRITE_ROOT / "output"
CACHE_DIR = WRITE_ROOT / ".cache"
TMP_DIR = CACHE_DIR / "tmp"
LOG_DIR = CACHE_DIR / "logs"
MODEL_DIR = CACHE_DIR / "models"
# 任务独占工作目录：转写输入解码副本放这里。
# 故意不放在 CACHE_DIR / OUTPUT_DIR / LOG_DIR 之下——缓存清理只扫描这三个根，
# 因此运行中的任务文件不会被误删（再叠加 core.in_use 登记做双保险）。
TASK_DIR = WRITE_ROOT / "tasks"

# 支持的音频扩展名（导入时按扩展名初筛，实际能否解码交给 ffmpeg）
SUPPORTED_AUDIO_EXTS = {
    ".wav", ".wave", ".mp3", ".flac", ".ogg", ".oga", ".m4a", ".aac",
    ".opus", ".wma", ".aiff", ".aif", ".wv", ".mpc", ".amr", ".au", ".snd",
}

AUDIO_EXTS_PRETTY = "音频文件 (*.wav *.mp3 *.flac *.ogg *.m4a *.opus *.aac *.wma *.aiff)"

DEMUCS_MODEL_NAME = "htdemucs"
DEMUCS_SOURCES = ["drums", "bass", "other", "vocals"]

#: 音源分离模型选项：(model_key, 界面场景名, 底层模型名, 最低推荐显存档位)
SEPARATION_MODELS: tuple[tuple[str, str, str, str], ...] = (
    ("bs_roformer_hyperace_2stage", "两阶段超净 6 轨 · HyperACE v2（日常默认 · 流行首选）", "bs_roformer_hyperace_2stage", "6g"),
    ("bs_roformer_resurrection_2stage", "两阶段超净 6 轨 · Resurrection（难啃流行混音备选）", "bs_roformer_resurrection_2stage", "6g"),
    ("bs_roformer_6s", "BS-RoFormer 6 轨（单阶段高速 · 含钢琴）", "bs_roformer_6s", "6g"),
    ("bs_roformer_hyperace", "BS-RoFormer HyperACE v2 2 轨（伴奏 / 人声主力）", "bs_roformer_hyperace", "6g"),
    ("bs_roformer_resurrection", "BS-RoFormer Resurrection 2 轨（伴奏专精 · 难啃混音）", "bs_roformer_resurrection", "6g"),
    ("bs_roformer_revive2", "BS-RoFormer Revive 2 2 轨（超低串音去人声）", "bs_roformer_revive2", "6g"),
    ("bs_roformer_sw_2stage", "两阶段超净 6 轨 · ViperX（经典兼容）", "bs_roformer_sw_2stage", "6g"),
    ("bs_roformer_vocals", "BS-RoFormer ViperX 2 轨（经典人声 / 伴奏）", "bs_roformer_vocals", "6g"),
    ("bs_roformer_4s", "BS-RoFormer 4 轨（超精分离）", "bs_roformer_4s", "6g"),
    ("demucs_ft", "Demucs htdemucs_ft（经典 4 轨）", "htdemucs_ft", "6g"),
    ("demucs", "Demucs htdemucs（轻量 4 轨）", "htdemucs", "4g"),
)

#: 工作台紧凑下拉框短名
SEPARATION_MODEL_SHORT_LABELS: dict[str, str] = {
    "bs_roformer_hyperace_2stage": "HyperACE 超净 6 轨",
    "bs_roformer_resurrection_2stage": "Resurrection 超净 6 轨",
    "bs_roformer_sw_2stage": "ViperX 两阶段 6 轨",
    "bs_roformer_6s": "BS-RoFormer 6 轨",
    "bs_roformer_hyperace": "HyperACE v2 2 轨",
    "bs_roformer_resurrection": "Resurrection 2 轨",
    "bs_roformer_revive2": "Revive 2 超净 2 轨",
    "bs_roformer_vocals": "BS-RoFormer 2 轨人声",
    "bs_roformer_4s": "BS-RoFormer 4 轨",
    "demucs_ft": "Demucs htdemucs_ft",
    "demucs": "Demucs htdemucs",
}

#: 全站统一模型精度等级（S / A+ / A / B / C）
MODEL_QUALITY_TIERS: dict[str, str] = {
    # 分轨与预处理模型
    "bs_roformer_hyperace_2stage": "S",
    "bs_roformer_resurrection_2stage": "S",
    "bs_roformer_hyperace": "S",
    "bs_roformer_resurrection": "S",
    "bs_roformer_revive2": "S",
    "bs_roformer_sw_2stage": "S",
    "bs_roformer_6s": "S",
    "bs_roformer_vocals": "S",
    "dereverb_mel_band_roformer": "S",
    "bs_roformer_4s": "A+",
    "demucs_ft": "B",
    "demucs": "C",
    # 音频转 MIDI / 乐理专精模型
    "ensemble_ultra": "S",
    "ensemble_pro": "S",
    "muscriptor_large": "S",
    "muscriptor_medium": "S",
    "muscriptor_gguf": "S",
    "muscriptor_gguf_large": "S",
    "muscriptor_gguf_medium": "A+",
    "muscriptor_gguf_small": "B",
    "aria_amt": "A+",
    "btc_chord": "A+",
    "vocal_rmvpe": "A+",
    "drum_adtof": "A+",
    "transkun": "A",
    "beat_this": "A",
    "bytedance_hr": "B",
}

#: 模型推荐最低显存档位：cpu / 4g / 6g / 8g
MODEL_MIN_TIER: dict[str, str] = {
    "transkun": "cpu",
    "aria_amt": "4g",
    "bytedance_hr": "4g",
    "bs_roformer_hyperace": "6g",
    "bs_roformer_resurrection": "6g",
    "bs_roformer_revive2": "6g",
    "bs_roformer_6s": "6g",
    "bs_roformer_vocals": "6g",
    "bs_roformer_4s": "6g",
    "dereverb_mel_band_roformer": "6g",
    "demucs_ft": "6g",
    "demucs": "4g",
    "muscriptor_medium": "6g",
    "muscriptor_large": "8g",
    "muscriptor_gguf_small": "cpu",
    "muscriptor_gguf_medium": "4g",
    "muscriptor_gguf_large": "6g",
    "beat_this": "cpu",
    "btc_chord": "cpu",
    "vocal_rmvpe": "cpu",
    "drum_adtof": "cpu",
}

# 各模型在「模型存放根目录」下的主权重相对路径：下载落盘与存在性检测共用。
MODEL_WEIGHT_RELATIVE: dict[str, pathlib.Path] = {
    "transkun": pathlib.Path("transkun") / "2.0.pt",
    "aria_amt": pathlib.Path("aria_amt") / "piano-medium-double-1.0.safetensors",
    "bytedance_hr": pathlib.Path("bytedance_hr") / "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth",
    "bs_roformer_hyperace": pathlib.Path("bs_roformer_hyperace") / "bs_roformer_inst_hyperacev2.ckpt",
    "bs_roformer_resurrection": pathlib.Path("bs_roformer_resurrection") / "BS-Roformer-Resurrection-Inst.ckpt",
    "bs_roformer_revive2": pathlib.Path("bs_roformer_revive2") / "bs_roformer_revive2.ckpt",
    "bs_roformer_6s": pathlib.Path("bs_roformer_6s") / "BS-Rofo-SW-Fixed.ckpt",
    "bs_roformer_vocals": pathlib.Path("bs_roformer_vocals") / "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "bs_roformer_4s": pathlib.Path("bs_roformer_4s") / "model_bs_roformer_ep_17_sdr_9.6568.ckpt",
    "dereverb_mel_band_roformer": (
        pathlib.Path("dereverb_mel_band_roformer")
        / "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"
    ),
    "demucs": pathlib.Path("demucs") / "htdemucs.th",
    "demucs_ft": pathlib.Path("demucs_ft") / "f7e0c4bc-ba3fe64a.th",
    "muscriptor_medium": pathlib.Path("muscriptor") / "model.safetensors",
    "muscriptor_large": pathlib.Path("muscriptor_large") / "model.safetensors",
    "muscriptor_gguf_small": pathlib.Path("muscriptor_gguf") / "muscriptor-small-f16.gguf",
    "muscriptor_gguf_medium": pathlib.Path("muscriptor_gguf") / "muscriptor-medium-f16.gguf",
    "muscriptor_gguf_large": pathlib.Path("muscriptor_gguf") / "muscriptor-large-f16.gguf",
    "beat_this": pathlib.Path("beat_this") / "final0.ckpt",
    "btc_chord": pathlib.Path("btc_chord") / "btc_model_large_voca.pt",
    "vocal_rmvpe": pathlib.Path("rmvpe") / "rmvpe.pt",
    "drum_adtof": pathlib.Path("adtof") / "adtof_frame_rnn_pytorch_weights.pth",
}

_DEMUCS_FT_FILES = (
    "f7e0c4bc-ba3fe64a.th",
    "d12395a8-e57c48e6.th",
    "92cfc3b6-ef3bcb9c.th",
    "04573f0d-f3cf25b2.th",
)

# 下载源：优先阿里魔搭（modelscope.cn）与国内 HF 镜像（hf-mirror.com），其次官方直链；
# 已随 Python 包内置的模型（transkun）直接本地复制，秒级完成。
MODEL_DOWNLOAD_SOURCES: dict[str, dict[str, Any]] = {
    "transkun": {
        "urls": [],
        "package": ("transkun", "pretrained/2.0.pt"),
        "extra": [("transkun", "pretrained/2.0.conf")],
        "sha256": None,
        "license": "MIT",
        "note": "古典与流行钢琴主力转写模型，权重已内置，点击即可本地复制就绪。",
    },
    "aria_amt": {
        "urls": [
            "https://hf-mirror.com/datasets/loubb/aria-midi/resolve/main/piano-medium-double-1.0.safetensors",
            "https://hf-mirror.com/AEmotionStudio/aria-amt-models/resolve/main/piano-medium-double-1.0.safetensors",
            "https://hf-cdn.sufy.com/datasets/loubb/aria-midi/resolve/main/piano-medium-double-1.0.safetensors",
            "https://hf-cdn.sufy.com/AEmotionStudio/aria-amt-models/resolve/main/piano-medium-double-1.0.safetensors",
            "https://huggingface.co/datasets/loubb/aria-midi/resolve/main/piano-medium-double-1.0.safetensors",
            "https://huggingface.co/AEmotionStudio/aria-amt-models/resolve/main/piano-medium-double-1.0.safetensors",
        ],
        "package": None,
        "sha256": "089d3129dbe93246aeda55efe668c8a48af08afaf9dd15c64cef0a07c0fb30a4",
        "expected_size": 446_577_344,
        "license": "Apache-2.0",
        "note": "擅长大混响与实录钢琴声学表现，自动支持极弱音保护与长曲防截断。",
    },
    "bytedance_hr": {
        "urls": [
            "https://hf-mirror.com/Genius-Society/piano_trans/resolve/main/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth",
            "https://hf-cdn.sufy.com/Genius-Society/piano_trans/resolve/main/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth",
            "https://huggingface.co/Genius-Society/piano_trans/resolve/main/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth",
            "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1",
        ],
        "package": None,
        "sha256": None,
        "license": "CC BY 4.0",
        "note": "和弦与延音踏板识别稳定，既是独立引擎也是三模型融合核心成员。",
    },
    "bs_roformer_hyperace": {
        "files": [
            {
                "rel": pathlib.Path("bs_roformer_hyperace") / "bs_roformer_inst_hyperacev2.ckpt",
                "urls": [
                    "https://hf-mirror.com/pcunwa/BS-Roformer-HyperACE/resolve/main/v2_inst/bs_roformer_inst_hyperacev2.ckpt",
                    "https://hf-cdn.sufy.com/pcunwa/BS-Roformer-HyperACE/resolve/main/v2_inst/bs_roformer_inst_hyperacev2.ckpt",
                    "https://huggingface.co/pcunwa/BS-Roformer-HyperACE/resolve/main/v2_inst/bs_roformer_inst_hyperacev2.ckpt",
                ],
                "sha256": None,
            },
            {
                "rel": pathlib.Path("bs_roformer_hyperace") / "config.yaml",
                "urls": [
                    "https://hf-mirror.com/pcunwa/BS-Roformer-HyperACE/raw/main/v2_inst/config.yaml",
                    "https://hf-cdn.sufy.com/pcunwa/BS-Roformer-HyperACE/raw/main/v2_inst/config.yaml",
                    "https://huggingface.co/pcunwa/BS-Roformer-HyperACE/raw/main/v2_inst/config.yaml",
                ],
                "sha256": None,
            },
        ],
        "urls": [],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "日常主力 S 旗舰：BS-RoFormer HyperACE v2（MVSEP Multisong 人声 11.39 / 伴奏 17.70 dB），可单独拆 2 轨或作为两阶段超净 6 轨的一阶段去人声引擎。",
    },
    "bs_roformer_resurrection": {
        "files": [
            {
                "rel": pathlib.Path("bs_roformer_resurrection") / "BS-Roformer-Resurrection-Inst.ckpt",
                "urls": [
                    "https://hf-mirror.com/pcunwa/BS-Roformer-Resurrection/resolve/main/BS-Roformer-Resurrection-Inst.ckpt",
                    "https://hf-cdn.sufy.com/pcunwa/BS-Roformer-Resurrection/resolve/main/BS-Roformer-Resurrection-Inst.ckpt",
                    "https://huggingface.co/pcunwa/BS-Roformer-Resurrection/resolve/main/BS-Roformer-Resurrection-Inst.ckpt",
                ],
                "sha256": None,
            },
            {
                "rel": pathlib.Path("bs_roformer_resurrection") / "BS-Roformer-Resurrection-Inst-Config.yaml",
                "urls": [
                    "https://hf-mirror.com/pcunwa/BS-Roformer-Resurrection/raw/main/BS-Roformer-Resurrection-Inst-Config.yaml",
                    "https://hf-cdn.sufy.com/pcunwa/BS-Roformer-Resurrection/raw/main/BS-Roformer-Resurrection-Inst-Config.yaml",
                    "https://huggingface.co/pcunwa/BS-Roformer-Resurrection/raw/main/BS-Roformer-Resurrection-Inst-Config.yaml",
                ],
                "sha256": None,
            },
        ],
        "urls": [],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "难啃流行混音备选：BS-RoFormer Resurrection 伴奏专精（约 195 MB），对厚和声、强压缩流行歌去人声干脆且较少误伤钢琴音头。",
    },
    "bs_roformer_revive2": {
        "files": [
            {
                "rel": pathlib.Path("bs_roformer_revive2") / "bs_roformer_revive2.ckpt",
                "urls": [
                    "https://hf-mirror.com/pcunwa/BS-Roformer-Revive/resolve/main/bs_roformer_revive2.ckpt",
                    "https://hf-cdn.sufy.com/pcunwa/BS-Roformer-Revive/resolve/main/bs_roformer_revive2.ckpt",
                    "https://huggingface.co/pcunwa/BS-Roformer-Revive/resolve/main/bs_roformer_revive2.ckpt",
                ],
                "sha256": None,
            },
            {
                "rel": pathlib.Path("bs_roformer_revive2") / "config.yaml",
                "urls": [
                    "https://hf-mirror.com/pcunwa/BS-Roformer-Revive/raw/main/config.yaml",
                    "https://hf-cdn.sufy.com/pcunwa/BS-Roformer-Revive/raw/main/config.yaml",
                    "https://huggingface.co/pcunwa/BS-Roformer-Revive/raw/main/config.yaml",
                ],
                "sha256": None,
            },
        ],
        "urls": [],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "超低串音专精（Bleedless 极高）：BS-RoFormer Revive 2（约 610 MB），人声残留极少，适合极致清人声场景。",
    },
    "dereverb_mel_band_roformer": {
        "files": [
            {
                "rel": pathlib.Path("dereverb_mel_band_roformer") / "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
                "urls": [
                    "https://hf-mirror.com/anvuew/dereverb_mel_band_roformer/resolve/main/dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
                    "https://hf-cdn.sufy.com/anvuew/dereverb_mel_band_roformer/resolve/main/dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
                    "https://huggingface.co/anvuew/dereverb_mel_band_roformer/resolve/main/dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
                ],
                "sha256": None,
            },
            {
                "rel": pathlib.Path("dereverb_mel_band_roformer") / "dereverb_mel_band_roformer_anvuew.yaml",
                "urls": [
                    "https://hf-mirror.com/anvuew/dereverb_mel_band_roformer/raw/main/dereverb_mel_band_roformer_anvuew.yaml",
                    "https://hf-cdn.sufy.com/anvuew/dereverb_mel_band_roformer/raw/main/dereverb_mel_band_roformer_anvuew.yaml",
                    "https://huggingface.co/anvuew/dereverb_mel_band_roformer/raw/main/dereverb_mel_band_roformer_anvuew.yaml",
                ],
                "sha256": None,
            },
        ],
        "urls": [],
        "package": None,
        "sha256": None,
        "license": "GPL-3.0",
        "note": "独立「去混响」预处理开关模型（anvuew less-aggressive 18.81 dB）：温和收干大厅/Live 回声而不压垮立体声钢琴声像，可挂在分轨或原曲直转之前执行。",
    },
    "bs_roformer_6s": {
        "files": [
            {
                "rel": pathlib.Path("bs_roformer_6s") / "BS-Rofo-SW-Fixed.ckpt",
                "urls": [
                    "https://hf-cdn.sufy.com/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
                    "https://hf-mirror.com/FractalSurfer/BS-RoFormer-SW-6stem/resolve/main/BS-Rofo-SW-Fixed.ckpt",
                    "https://hf-mirror.com/ChanTrail/BS-RoFormer/resolve/main/BS-Rofo-SW-Fixed.ckpt",
                    "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
                    "https://huggingface.co/FractalSurfer/BS-RoFormer-SW-6stem/resolve/main/BS-Rofo-SW-Fixed.ckpt",
                    "https://hf-mirror.com/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
                ],
                "sha256": None,
            },
            {
                "rel": pathlib.Path("bs_roformer_6s") / "BS-Rofo-SW-Fixed.yaml",
                "urls": [
                    "https://hf-cdn.sufy.com/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.yaml",
                    "https://hf-mirror.com/FractalSurfer/BS-RoFormer-SW-6stem/resolve/main/BS-Rofo-SW-Fixed.yaml",
                    "https://hf-mirror.com/ChanTrail/BS-RoFormer/resolve/main/BS-Rofo-SW-Fixed.yaml",
                    "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.yaml",
                    "https://huggingface.co/FractalSurfer/BS-RoFormer-SW-6stem/resolve/main/BS-Rofo-SW-Fixed.yaml",
                    "https://hf-mirror.com/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.yaml",
                ],
                "sha256": None,
            },
        ],
        "urls": [],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "默认首选：可将歌曲拆成钢琴、吉他、人声、鼓组、贝斯与其他乐器共 6 轨。",
    },
    "bs_roformer_vocals": {
        "files": [
            {
                "rel": pathlib.Path("bs_roformer_vocals") / "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                "urls": [
                    "https://hf-mirror.com/Eddycrack864/Music-Source-Separation-Training/resolve/main/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                    "https://ghfast.top/https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                    "https://huggingface.co/Eddycrack864/Music-Source-Separation-Training/resolve/main/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                ],
                "sha256": None,
            },
            {
                "rel": pathlib.Path("bs_roformer_vocals") / "model_bs_roformer_ep_317_sdr_12.9755.yaml",
                "urls": [
                    "https://hf-mirror.com/Eddycrack864/Music-Source-Separation-Training/raw/main/model_bs_roformer_ep_317_sdr_12.9755.yaml",
                    "https://ghfast.top/https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml",
                    "https://huggingface.co/Eddycrack864/Music-Source-Separation-Training/raw/main/model_bs_roformer_ep_317_sdr_12.9755.yaml",
                    "https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml",
                ],
                "sha256": None,
            },
        ],
        "urls": [],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "BS-RoFormer ViperX-1297 旗舰 2 轨模型（SDR 12.98 dB），既可单独极净分离人声/伴奏，也可配合 6 轨做两阶段超净去人声分离。",
    },
    "bs_roformer_4s": {
        "files": [
            {
                "rel": pathlib.Path("bs_roformer_4s") / "model_bs_roformer_ep_17_sdr_9.6568.ckpt",
                "urls": [
                    "https://ghfast.top/https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/model_bs_roformer_ep_17_sdr_9.6568.ckpt",
                    "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/model_bs_roformer_ep_17_sdr_9.6568.ckpt",
                ],
                "sha256": None,
            },
            {
                "rel": pathlib.Path("bs_roformer_4s") / "config_bs_roformer_384_8_2_485100.yaml",
                "urls": [
                    "https://ghfast.top/https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/config_bs_roformer_384_8_2_485100.yaml",
                    "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.12/config_bs_roformer_384_8_2_485100.yaml",
                ],
                "sha256": None,
            },
        ],
        "urls": [],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "高精度 4 轨分离（人声/鼓组/贝斯/伴奏其他），干净度优于传统 Demucs。",
    },
    "demucs": {
        "urls": [
            "https://www.modelscope.cn/models/pengzhendong/uvr-demucs/resolve/master/v3_v4_repo/955717e8-8726e21a.th",
            "https://www.modelscope.cn/models/Harmonese/demucs-htdemucs/resolve/master/955717e8-8726e21a.th",
            "https://hf-mirror.com/Derur/UVR-models/resolve/main/htdemucs/955717e8-8726e21a.th",
            "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",
        ],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "轻量级 4 轨分离模型，体积小巧，适合 4GB 显存或纯 CPU 电脑兜底使用。",
    },
    "demucs_ft": {
        "files": [
            {
                "rel": pathlib.Path("demucs_ft") / fname,
                "urls": [
                    f"https://www.modelscope.cn/models/pengzhendong/uvr-demucs/resolve/master/v3_v4_repo/{fname}",
                    f"https://www.modelscope.cn/models/EdogawaAi/demucs-htdemucs-ft/resolve/master/{fname}",
                    f"https://www.modelscope.cn/models/yaohf96/audio-separator-models/resolve/master/{fname}",
                    f"https://hf-mirror.com/Derur/UVR-models/resolve/main/htdemucs_ft/{fname}",
                    f"https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/{fname}",
                ],
                "sha256": None,
            }
            for fname in _DEMUCS_FT_FILES
        ],
        "urls": [],
        "package": None,
        "extra": [("demucs", "remote/htdemucs_ft.yaml")],
        "sha256": None,
        "license": "MIT",
        "note": "经典精细微调版 4 轨分离（共 4 个权重文件），可与 BS-RoFormer 音色对比。",
    },
    "muscriptor_medium": {
        "requires_token": True,
        "hf_repo": "MuScriptor/muscriptor-medium",
        "license": "CC BY-NC 4.0",
        "files": [
            {
                "rel": pathlib.Path("muscriptor") / "model.safetensors",
                "urls": [
                    "https://hf-mirror.com/MuScriptor/muscriptor-medium/resolve/main/model.safetensors",
                    "https://huggingface.co/MuScriptor/muscriptor-medium/resolve/main/model.safetensors",
                ],
                "sha256": None,
            },
            {
                "rel": pathlib.Path("muscriptor") / "config.json",
                "urls": [
                    "https://hf-mirror.com/MuScriptor/muscriptor-medium/resolve/main/config.json",
                    "https://huggingface.co/MuScriptor/muscriptor-medium/resolve/main/config.json",
                ],
                "sha256": None,
            },
        ],
        "urls": [],
        "package": None,
        "sha256": None,
        "note": "多乐器高精度大模型，需先通过 4 步向导绑定 Hugging Face Read 密钥方可使用。",
    },
    "muscriptor_large": {
        "requires_token": True,
        "hf_repo": "MuScriptor/muscriptor-large",
        "license": "CC BY-NC 4.0",
        "files": [
            {
                "rel": pathlib.Path("muscriptor_large") / "model.safetensors",
                "urls": [
                    "https://hf-mirror.com/MuScriptor/muscriptor-large/resolve/main/model.safetensors",
                    "https://huggingface.co/MuScriptor/muscriptor-large/resolve/main/model.safetensors",
                ],
                "sha256": None,
            },
            {
                "rel": pathlib.Path("muscriptor_large") / "config.json",
                "urls": [
                    "https://hf-mirror.com/MuScriptor/muscriptor-large/resolve/main/config.json",
                    "https://huggingface.co/MuScriptor/muscriptor-large/resolve/main/config.json",
                ],
                "sha256": None,
            },
        ],
        "urls": [],
        "package": None,
        "sha256": None,
        "note": "1.4B 参数 48 层旗舰多乐器大模型（BF16 显存约 3.5 GB 适配 8G 显卡），复杂混合编曲与细节远超 Medium（需绑定 HF Read 密钥）。",
    },
    "muscriptor_gguf_small": {
        "requires_token": False,
        "optional_token": True,
        "hf_repo": "DamRsn/muscriptor-gguf",
        "license": "CC BY-NC 4.0",
        "urls": [
            "https://hf-mirror.com/DamRsn/muscriptor-gguf/resolve/main/v1/muscriptor-small-f16.gguf",
            "https://huggingface.co/DamRsn/muscriptor-gguf/resolve/main/v1/muscriptor-small-f16.gguf",
        ],
        "package": None,
        "sha256": None,
        "note": "原生 GGUF+Vulkan 轻量多乐器权重（约 200 MB），免 PyTorch/免 Token，适合核显或纯 CPU。",
    },
    "muscriptor_gguf_medium": {
        "requires_token": False,
        "optional_token": True,
        "hf_repo": "DamRsn/muscriptor-gguf",
        "license": "CC BY-NC 4.0",
        "urls": [
            "https://hf-mirror.com/DamRsn/muscriptor-gguf/resolve/main/v1/muscriptor-medium-f16.gguf",
            "https://huggingface.co/DamRsn/muscriptor-gguf/resolve/main/v1/muscriptor-medium-f16.gguf",
        ],
        "package": None,
        "sha256": None,
        "note": "原生 GGUF+Vulkan 主力均衡多乐器权重（约 590 MB），A/I/N 全显卡通用加速且支持流式实时出音。",
    },
    "muscriptor_gguf_large": {
        "requires_token": False,
        "optional_token": True,
        "hf_repo": "DamRsn/muscriptor-gguf",
        "license": "CC BY-NC 4.0",
        "urls": [
            "https://hf-mirror.com/DamRsn/muscriptor-gguf/resolve/main/v1/muscriptor-large-f16.gguf",
            "https://huggingface.co/DamRsn/muscriptor-gguf/resolve/main/v1/muscriptor-large-f16.gguf",
        ],
        "package": None,
        "sha256": None,
        "note": "原生 GGUF+Vulkan 旗舰 1.4B 多乐器权重（约 2.6 GB），免 PyTorch 享旗舰全乐器转写精度。",
    },
    "beat_this": {
        "urls": [
            "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
        ],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "CPJKU 深度学习节拍、强拍与拍号追踪模型（约 80 MB），离线未下载时自动使用 librosa 节拍兜底。",
    },
    "btc_chord": {
        "urls": [
            "https://hf-mirror.com/puar-playground/btc-chord/resolve/main/btc_model_large_voca.pt",
            "https://huggingface.co/puar-playground/btc-chord/resolve/main/btc_model_large_voca.pt",
        ],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "BTC-ISMIR19 神经网络 170 类大词表和弦识别模型（约 12 MB），精准识别 maj7/m7/add9/sus4 等复杂和弦；未下载时自动回退模板匹配。",
    },
    "vocal_rmvpe": {
        "urls": [
            "https://hf-mirror.com/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
            "https://hf-mirror.com/IAHispano/Applio/resolve/main/Resources/rmvpe.pt",
            "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
            "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/rmvpe.pt",
        ],
        "package": None,
        "sha256": None,
        "license": "MIT",
        "note": "RMVPE 人声主旋律专精模型（约 173 MB），抗混响/抗伴奏提取高准度人声 F0 并转为单声部 MIDI，适合配合人声分轨使用。",
    },
    "drum_adtof": {
        "urls": [
            "https://ghfast.top/https://raw.githubusercontent.com/xavriley/ADTOF-pytorch/main/data/adtof_frame_rnn_pytorch_weights.pth",
            "https://raw.githubusercontent.com/xavriley/ADTOF-pytorch/main/data/adtof_frame_rnn_pytorch_weights.pth",
        ],
        "package": None,
        "sha256": None,
        "license": "CC BY-NC-SA 4.0",
        "note": "ADTOF Frame-RNN 鼓组专精转写模型（约 3.6 MB），高准度识别底鼓、军鼓、踩镲、桶鼓与吊镲并生成 GM Channel 10 鼓轨。",
    },
}


def _resolve_model_key(key: str) -> str:
    return _LEGACY_SEPARATION_MAP.get(key, key)


def model_required_files(key: str) -> list[pathlib.Path]:
    """返回该模型完整就绪所需的全部权重文件路径（支持多文件模型如 htdemucs_ft）。"""
    eff = _resolve_model_key(key)
    root = model_root_dir()
    spec = MODEL_DOWNLOAD_SOURCES.get(eff, {})
    files = spec.get("files")
    if files:
        return [root / pathlib.Path(entry["rel"]) for entry in files]
    return [root / MODEL_WEIGHT_RELATIVE[eff]]


def model_weight_candidates(key: str) -> list[pathlib.Path]:
    """某个模型权重的唯一来源：用户设置的「模型存放目录」。

    严格单一路径：不再回退随包 / 已安装包 / 开发目录里的隐藏副本，
    避免出现「模型目录为空却显示已加载」的矛盾。
    """
    eff = _resolve_model_key(key)
    return [model_root_dir() / MODEL_WEIGHT_RELATIVE[eff]]


_SAFETENSORS_MAX_HEADER = 100 << 20


def safetensors_required_size(path: os.PathLike | str) -> int | None:
    """读取 safetensors 文件头，返回完整文件应有的字节数。

    safetensors 是自描述格式：前 8 字节为小端 uint64 头长度，随后是 JSON 头，
    每个张量带 ``data_offsets``。完整文件大小恒等于
    ``8 + header_len + max(data_offsets 末端)``。只读文件头（几十 KB），
    不加载权重本体。头部缺失 / 损坏时返回 ``None``。
    """
    try:
        p = pathlib.Path(path)
        size = p.stat().st_size
        if size < 8:
            return None
        with p.open("rb") as fh:
            header_len = int.from_bytes(fh.read(8), "little")
            if header_len <= 1 or header_len > _SAFETENSORS_MAX_HEADER:
                return None
            if 8 + header_len > size:
                return None
            header = json.loads(fh.read(header_len).decode("utf-8"))
        if not isinstance(header, dict):
            return None
        max_end = 0
        tensor_count = 0
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            offsets = meta.get("data_offsets") if isinstance(meta, dict) else None
            if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
                return None
            if isinstance(offsets[0], bool) or isinstance(offsets[1], bool):
                return None
            start_off, end_off = int(offsets[0]), int(offsets[1])
            if start_off < 0 or end_off < start_off:
                return None
            tensor_count += 1
            max_end = max(max_end, end_off)
        if tensor_count == 0 or max_end <= 0:
            return None
        return 8 + header_len + max_end
    except (OSError, ValueError, TypeError, UnicodeDecodeError):
        return None


def safetensors_integrity(path: os.PathLike | str) -> tuple[bool, str]:
    """校验 safetensors 文件是否完整：返回 ``(是否完整, 原因)``。"""
    try:
        size = pathlib.Path(path).stat().st_size
    except OSError as exc:
        return False, f"无法读取：{exc}"
    required = safetensors_required_size(path)
    if required is None:
        return False, "文件头损坏或不是 safetensors 格式"
    if size < required:
        pct = size / required * 100 if required else 0
        return False, (
            f"文件不完整（{size / 1048576:.1f} / {required / 1048576:.1f} MB，"
            f"{pct:.0f}%）")
    if size > required:
        return False, "文件尾部有多余数据"
    return True, ""


_TORCH_ZIP_EXTS = frozenset({".pt", ".pth", ".th", ".ckpt"})


def torch_zip_integrity(path: os.PathLike | str) -> tuple[bool, str]:
    """若 PyTorch 权重以 ZIP 魔数 ``PK\\x03\\x04`` 开头，校验其 ZIP 尾部目录是否完整；
    若以 HTML / Git LFS 指针文本开头，直接判定为错误下载。
    """
    p = pathlib.Path(path)
    try:
        with p.open("rb") as fh:
            head = fh.read(64)
    except OSError as exc:
        return False, f"无法读取：{exc}"
    stripped = head.lstrip().lower()
    if stripped.startswith((b"<!doctype", b"<html", b"version https://git-lfs.github.com/")):
        return False, "权重文件实际为网页或 Git LFS 指针文本，请重新下载"
    if head[:4] == b"PK\x03\x04" and not zipfile.is_zipfile(p):
        return False, "权重压缩包不完整（ZIP 尾部缺失）"
    return True, ""


def safe_load_roformer_yaml(path: os.PathLike | str) -> dict[str, Any]:
    """安全加载含 ``!!python/tuple`` 的 RoFormer YAML 配置（拒绝任意危险标签）。"""
    import yaml  # noqa: PLC0415

    class _RoformerYamlLoader(yaml.SafeLoader):
        pass

    def _construct_python_tuple(loader: yaml.Loader, node: yaml.Node) -> tuple[Any, ...]:
        return tuple(loader.construct_sequence(node))

    _RoformerYamlLoader.add_constructor("tag:yaml.org,2002:python/tuple", _construct_python_tuple)
    raw = pathlib.Path(path).read_text(encoding="utf-8")
    data = yaml.load(raw, Loader=_RoformerYamlLoader)  # noqa: S506
    if not isinstance(data, dict):
        raise ValueError("YAML 根节点不是字典")
    return data


def yaml_integrity(path: os.PathLike | str) -> tuple[bool, str]:
    """校验 YAML 配置文件：非空、非 HTML/Git LFS 指针、可安全解析。"""
    p = pathlib.Path(path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        return False, f"无法读取：{exc}"
    if not raw:
        return False, "配置文件为空"
    head = raw[:128].lstrip().lower()
    if head.startswith((b"<!doctype", b"<html", b"version https://git-lfs.github.com/")):
        return False, "配置文件实际为网页或 Git LFS 指针文本，请重新下载"
    try:
        safe_load_roformer_yaml(p)
    except Exception as exc:  # noqa: BLE001
        return False, f"YAML 解析失败：{exc}"
    return True, ""


def weight_file_complete(path: os.PathLike | str) -> tuple[bool, str]:
    """单个权重或配置文件是否可用：存在、非空；对 safetensors / PyTorch ZIP / YAML / JSON 做结构校验。"""
    p = pathlib.Path(path)
    try:
        st = p.stat()
        if not stat.S_ISREG(st.st_mode):
            return False, "文件不存在"
        if st.st_size <= 0:
            return False, "文件为空"
    except OSError as exc:
        return False, f"无法读取：{exc}"

    cache_key: tuple[str, int, int] | None = None
    if st.st_size >= _WEIGHT_CACHE_MIN_BYTES:
        cache_key = (str(p), st.st_mtime_ns, st.st_size)
        with _CACHE_LOCK:
            cached = _WEIGHT_COMPLETE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    suffix = p.suffix.lower()
    if suffix == ".safetensors":
        res = safetensors_integrity(p)
    elif suffix in _TORCH_ZIP_EXTS:
        res = torch_zip_integrity(p)
    elif suffix in (".yaml", ".yml"):
        res = yaml_integrity(p)
    elif suffix == ".json":
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            res = (True, "") if isinstance(obj, dict) else (False, "JSON 配置无效")
        except Exception as exc:  # noqa: BLE001
            res = (False, f"JSON 解析失败：{exc}")
    else:
        res = (True, "")

    if cache_key is not None:
        with _CACHE_LOCK:
            if len(_WEIGHT_COMPLETE_CACHE) >= 128:
                _WEIGHT_COMPLETE_CACHE.clear()
            _WEIGHT_COMPLETE_CACHE[cache_key] = res
    return res


def model_total_size(key: str) -> tuple[bool, int]:
    """检查模型所需全部权重是否齐备，返回 ``(是否完整存在, 总字节数)``。

    ``.safetensors`` 权重会校验文件头声明的长度，半截文件视为未下载，
    这样模型页会重新出现「下载模型」按钮并从断点续传。
    """
    required = model_required_files(key)
    total = 0
    for path in required:
        ok, _reason = weight_file_complete(path)
        if not ok:
            return False, 0
        try:
            total += path.stat().st_size
        except OSError:
            return False, 0
    return bool(required), total


def model_partial_bytes(key: str) -> int:
    """未完成下载已落盘的字节数（``.part`` 残片或半截最终文件），用于提示续传。"""
    done = 0
    for path in model_required_files(key):
        best = 0
        for cand in (path, path.with_name(path.name + ".part")):
            try:
                if cand.is_file():
                    best = max(best, cand.stat().st_size)
            except OSError:
                continue
        if best and not weight_file_complete(path)[0]:
            done += best
    return done


def find_model_weight(key: str) -> pathlib.Path | None:
    """返回存在且完整的权重主路径；任一必需子文件缺失则返回 ``None``。"""
    ok, _total = model_total_size(key)
    if not ok:
        return None
    return model_required_files(key)[0]


def model_weight_path(key: str) -> pathlib.Path:
    """有效权重路径：存在则返回首个存在者，否则返回自定义目录下的目标路径。"""
    eff = _resolve_model_key(key)
    found = find_model_weight(eff)
    if found is not None:
        return found
    return model_root_dir() / MODEL_WEIGHT_RELATIVE[eff]


def transkun_weight_path() -> pathlib.Path:
    """Transkun 权重路径：模型存放目录下的 transkun/2.0.pt。"""
    return model_weight_path("transkun")


def transkun_conf_path() -> pathlib.Path:
    """Transkun 配置路径：与权重同目录（模型存放目录）。"""
    return model_root_dir() / "transkun" / "2.0.conf"


def aria_amt_weight_path() -> pathlib.Path:
    """Aria-AMT 权重路径：模型存放目录下的 aria_amt/piano-medium-double-1.0.safetensors。"""
    return model_weight_path("aria_amt")


def bytedance_weight_path() -> pathlib.Path:
    """ByteDance High-Res 钢琴转写权重路径。"""
    return model_weight_path("bytedance_hr")


def beat_this_weight_path() -> pathlib.Path:
    """Beat This 深度学习节拍追踪权重路径。"""
    return model_weight_path("beat_this")


def btc_chord_weight_path() -> pathlib.Path:
    """BTC-ISMIR19 170 类神经网络和弦识别权重路径。"""
    return model_weight_path("btc_chord")


def rmvpe_weight_path() -> pathlib.Path:
    """RMVPE 人声主旋律权重路径。"""
    return model_weight_path("vocal_rmvpe")


def adtof_weight_path() -> pathlib.Path:
    """ADTOF 鼓组专精权重路径。"""
    return model_weight_path("drum_adtof")


def roformer_weight_and_config(model_key: str) -> tuple[pathlib.Path, pathlib.Path]:
    """返回 RoFormer 的 (ckpt_path, yaml_path)。"""
    reqs = model_required_files(model_key)
    ckpt = next((p for p in reqs if p.suffix.lower() == ".ckpt"), reqs[0])
    yaml_p = next((p for p in reqs if p.suffix.lower() in (".yaml", ".yml")), ckpt.with_suffix(".yaml"))
    return ckpt, yaml_p


def muscriptor_model_dir() -> pathlib.Path:
    """MuScriptor Medium 模型统一定向目录：``model_root_dir() / "muscriptor"``。"""
    return model_root_dir() / "muscriptor"


def muscriptor_large_model_dir() -> pathlib.Path:
    """MuScriptor Large (1.4B) 模型统一定向目录：``model_root_dir() / "muscriptor_large"``。"""
    return model_root_dir() / "muscriptor_large"


def muscriptor_gguf_dir() -> pathlib.Path:
    """MuScriptor GGUF 原生权重目录：``model_root_dir() / "muscriptor_gguf"``。"""
    return model_root_dir() / "muscriptor_gguf"


def find_muscriptor_gguf_binary() -> pathlib.Path | None:
    """定位独立原生 muscriptor-gguf Sidecar 可执行文件。"""
    env_bin = str(os.environ.get("OMIP_MUSCRIPTOR_GGUF_BIN") or "").strip()
    if env_bin:
        p = pathlib.Path(env_bin).expanduser()
        if p.is_file():
            return p

    candidates = [
        PROJECT_ROOT / "bin" / "omip-muscriptor-gguf.exe",
        user_data_dir() / "bin" / "omip-muscriptor-gguf.exe",
        PROJECT_ROOT / "bin" / "omip-muscriptor-gguf",
        PROJECT_ROOT / "bin" / "muscriptor.exe",
        user_data_dir() / "bin" / "muscriptor.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    for exe_name in ("omip-muscriptor-gguf", "muscriptor-cli", "muscriptor"):
        found = shutil.which(exe_name)
        if found:
            return pathlib.Path(found)
    return None


def demucs_repo_dir(model_key: str = "demucs") -> pathlib.Path:
    """demucs 本地权重仓库目录：支持 ``demucs`` / ``demucs_6s`` / ``demucs_ft``。"""
    if model_key in ("demucs_6s", "demucs_ft"):
        return model_root_dir() / model_key
    return model_root_dir() / "demucs"


# ---------------------------------------------------------------------------
# SoundFont 解析
# ---------------------------------------------------------------------------


def resolve_soundfont(explicit: str | os.PathLike | None = None) -> pathlib.Path | None:
    """解析可用的 SoundFont。

    优先级：显式配置路径 → 用户设置 ``soundfont`` → 随包默认（MuseScore General）。
    返回 ``None`` 表示没有任何可用音色，调用方需给出提示而不是崩。
    """
    if explicit:
        p = pathlib.Path(str(explicit)).expanduser()
        if p.is_file():
            return p
    configured = str(load_app_settings().get("soundfont") or "").strip()
    if configured:
        p_cfg = pathlib.Path(configured).expanduser()
        if p_cfg.is_file():
            return p_cfg
    if DEFAULT_SOUNDFONT.is_file():
        return DEFAULT_SOUNDFONT
    return None

# 转写默认参数
DEFAULT_SAMPLE_RATE = 44100
DEFAULT_SEGMENT_SIZE = 16.0
DEFAULT_SEGMENT_HOP = 4.0
DEFAULT_MIDI_TEMPO = 120.0
DEFAULT_MIDI_TICKS_PER_BEAT = 480

# 播放默认值
DEFAULT_RENDER_SAMPLE_RATE = 44100
DEFAULT_RENDER_TAIL_SECONDS = 1.5


def ensure_dirs() -> None:
    """创建运行期目录。

    打包态下 ``FONT_DIR`` 位于只读的随包资源目录（``_internal``），
    不需要也不应该写入；遇到权限不足时跳过，避免安装目录只读时启动失败。
    """
    for d in (OUTPUT_DIR, TMP_DIR, LOG_DIR, MODEL_DIR, TASK_DIR, FONT_DIR,
              USER_FONT_DIR, model_root_dir()):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            if getattr(sys, "frozen", False) and d == FONT_DIR:
                continue
            raise


def ffmpeg_env(extra_path: os.PathLike | str | None = None) -> dict[str, str]:
    """返回加入 ffmpeg 目录后的环境变量副本。

    demucs 的 ``AudioFile`` 直接调用 ``ffmpeg``，依赖 PATH，
    因此分离模块在调用前用此环境变量。
    """
    env = os.environ.copy()
    parts = [env.get("PATH", "")]
    if extra_path is not None:
        parts.insert(0, str(extra_path))
    parts.insert(0, str(FFMPEG_DIR))
    uff = user_ffmpeg_dir()
    if uff.is_dir():
        parts.insert(0, str(uff))
    env["PATH"] = os.pathsep.join(p for p in parts if p)
    # demucs 权重已本地缓存，禁止联网检查（本机 HF 不可达）
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["TORCH_HOME"] = str(model_root_dir())
    return env


def patch_runtime_env() -> None:
    """把 ffmpeg 目录写回当前进程 PATH（demucs/pydub 直接依赖 PATH）。"""
    parts = [str(FFMPEG_DIR), os.environ.get("PATH", "")]
    uff = user_ffmpeg_dir()
    if uff.is_dir():
        parts.insert(0, str(uff))
    os.environ["PATH"] = os.pathsep.join(p for p in parts if p)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(model_root_dir()))


def is_cuda_available() -> bool:
    from .core.gpu import detect_gpu_backend  # noqa: PLC0415

    return detect_gpu_backend() in ("cuda", "rocm", "xpu")


def default_device() -> str:
    """默认设备：走真实 CUDA 算子探针，失败自动回退 CPU。

    注意 ``is_cuda_available()`` 只看 ``torch.cuda.is_available()``，旧驱动 /
    计算能力不匹配时会误报可用；因此这里改用 ``core.gpu.resolve_device``。
    """
    from .core.gpu import resolve_device  # noqa: PLC0415

    return resolve_device("auto")[0]


def format_time(seconds: float) -> str:
    """秒 → mm:ss.t"""
    import math  # noqa: PLC0415

    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "--:--"
    tenths = int(round(float(seconds) * 10.0))
    m, rem = divmod(tenths, 600)
    return f"{m:02d}:{rem / 10.0:04.1f}"
