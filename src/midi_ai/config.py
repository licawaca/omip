"""全局配置：路径、常量、运行时环境。

设计要点：
- 开发态（``python -m midi_ai``）与打包态（PyInstaller onedir）使用同一套路径解析。
- ffmpeg / ffprobe 指向项目内 ``tools/ffmpeg``，不依赖系统 PATH。
- 输出、缓存、日志都落在项目内，绝不写入用户原始音频目录。
"""

from __future__ import annotations

import json
import os
import pathlib
import stat
import sys
import threading
import zipfile
from typing import Any

APP_NAME = "omip"
APP_EN_NAME = "omip"
APP_VERSION = "0.1.0"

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


def user_data_dir() -> pathlib.Path:
    """用户级数据目录。

    打包态：``%LOCALAPPDATA%\\MIDI AI Studio``（安装目录只读也能运行）。
    开发态：项目内 ``.user_data``，避免污染系统目录。
    """
    if getattr(sys, "frozen", False):
        base = os.environ.get("LOCALAPPDATA")
        if not base:
            base = str(pathlib.Path.home() / "AppData" / "Local")
        return pathlib.Path(base) / APP_NAME
    return PROJECT_ROOT / ".user_data"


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


def default_separation_model() -> str:
    """读取持久化的默认分离模型；缺省或非法时回退 ``demucs_6s``（6 轨含钢琴）。"""
    raw = str(load_app_settings().get("separation_model") or "").strip()
    valid = {k for k, *_ in SEPARATION_MODELS}
    return raw if raw in valid else "demucs_6s"


def set_default_separation_model(key: str) -> str:
    """持久化用户选择的默认分离模型。"""
    valid = {k for k, *_ in SEPARATION_MODELS}
    chosen = key if key in valid else "demucs_6s"
    update_app_settings({"separation_model": chosen})
    return chosen

# 输出 / 缓存 / 日志 / 模型缓存的根目录：
# 开发态在项目内；打包态在用户目录（否则会往只读的安装目录写文件）。
WRITE_ROOT = USER_DATA_DIR if getattr(sys, "frozen", False) else PROJECT_ROOT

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
    ("demucs_6s", "6 轨含钢琴（推荐 · 4G+）", "htdemucs_6s", "4g"),
    ("demucs", "标准 4 轨（快 · 4G+）", "htdemucs", "4g"),
    ("demucs_ft", "高质 4 轨（更干净 · 6G+）", "htdemucs_ft", "6g"),
)

#: 工作台紧凑下拉框短名
SEPARATION_MODEL_SHORT_LABELS: dict[str, str] = {
    "demucs_6s": "6 轨含钢琴",
    "demucs": "标准 4 轨",
    "demucs_ft": "高质 4 轨",
}

#: 模型推荐最低显存档位：cpu / 4g / 6g / 8g
MODEL_MIN_TIER: dict[str, str] = {
    "transkun": "cpu",
    "aria_amt": "4g",
    "demucs_6s": "4g",
    "demucs": "4g",
    "demucs_ft": "6g",
}

# 各模型在「模型存放根目录」下的主权重相对路径：下载落盘与存在性检测共用。
MODEL_WEIGHT_RELATIVE: dict[str, pathlib.Path] = {
    "transkun": pathlib.Path("transkun") / "2.0.pt",
    "aria_amt": pathlib.Path("aria_amt") / "piano-medium-double-1.0.safetensors",
    "demucs_6s": pathlib.Path("demucs_6s") / "5c90dfd2-34c22ccb.th",
    "demucs": pathlib.Path("demucs") / "htdemucs.th",
    "demucs_ft": pathlib.Path("demucs_ft") / "f7e0c4bc-ba3fe64a.th",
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
        "note": "权重与配置已随包内置，直接本地复制",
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
        # 两个上游仓库的 Git LFS OID（真实文件 SHA256，注意 Xet 的 ETag 是 xetHash 而非 SHA256）；
        # expected_size 用于防截断落盘。
        "sha256": "089d3129dbe93246aeda55efe668c8a48af08afaf9dd15c64cef0a07c0fb30a4",
        "expected_size": 446_577_344,
        "note": "Aria-AMT 钢琴转写旗舰权重（国内 HF 镜像优先 + 多线程分片加速）",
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
        "note": "标准 4 轨分离权重（魔搭国内高速源优先）",
    },
    "demucs_6s": {
        "urls": [
            "https://www.modelscope.cn/models/pengzhendong/uvr-demucs/resolve/master/v3_v4_repo/5c90dfd2-34c22ccb.th",
            "https://www.modelscope.cn/models/Zzzzzzorz/BandBuddy-Models/resolve/master/5c90dfd2-34c22ccb.th",
            "https://hf-mirror.com/Derur/UVR-models/resolve/main/htdemucs_6s/5c90dfd2-34c22ccb.th",
            "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th",
        ],
        "package": None,
        "extra": [("demucs", "remote/htdemucs_6s.yaml")],
        "sha256": None,
        "note": "6 轨乐器分离权重（含独立钢琴与吉他，魔搭国内高速源优先）",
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
        "note": "高质 4 轨分离权重（4 个文件，魔搭国内高速源优先）",
    },
}


def model_required_files(key: str) -> list[pathlib.Path]:
    """返回该模型完整就绪所需的全部权重文件路径（支持多文件模型如 htdemucs_ft）。"""
    root = model_root_dir()
    spec = MODEL_DOWNLOAD_SOURCES.get(key, {})
    files = spec.get("files")
    if files:
        return [root / pathlib.Path(entry["rel"]) for entry in files]
    return [root / MODEL_WEIGHT_RELATIVE[key]]


def model_weight_candidates(key: str) -> list[pathlib.Path]:
    """某个模型权重的唯一来源：用户设置的「模型存放目录」。

    严格单一路径：不再回退随包 / 已安装包 / 开发目录里的隐藏副本，
    避免出现「模型目录为空却显示已加载」的矛盾。
    """
    return [model_root_dir() / MODEL_WEIGHT_RELATIVE[key]]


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


def weight_file_complete(path: os.PathLike | str) -> tuple[bool, str]:
    """单个权重文件是否可用：存在、非空；``.safetensors`` / PyTorch ZIP 额外做结构完整性校验。"""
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
    found = find_model_weight(key)
    if found is not None:
        return found
    return model_root_dir() / MODEL_WEIGHT_RELATIVE[key]


def transkun_weight_path() -> pathlib.Path:
    """Transkun 权重路径：模型存放目录下的 transkun/2.0.pt。"""
    return model_weight_path("transkun")


def transkun_conf_path() -> pathlib.Path:
    """Transkun 配置路径：与权重同目录（模型存放目录）。"""
    return model_root_dir() / "transkun" / "2.0.conf"


def aria_amt_weight_path() -> pathlib.Path:
    """Aria-AMT 权重路径：模型存放目录下的 aria_amt/piano-medium-double-1.0.safetensors。"""
    return model_weight_path("aria_amt")


def demucs_repo_dir(model_key: str = "demucs_6s") -> pathlib.Path:
    """demucs 本地权重仓库目录：支持 ``demucs`` / ``demucs_6s`` / ``demucs_ft``。"""
    if model_key in ("demucs_6s", "demucs_ft"):
        return model_root_dir() / model_key
    return model_root_dir() / "demucs"


# ---------------------------------------------------------------------------
# SoundFont 解析
# ---------------------------------------------------------------------------


def resolve_soundfont(explicit: str | os.PathLike | None = None) -> pathlib.Path | None:
    """解析可用的 SoundFont。

    优先级：显式配置路径 → 随包默认（MuseScore General）。
    返回 ``None`` 表示没有任何可用音色，调用方需给出提示而不是崩。
    """
    if explicit:
        p = pathlib.Path(str(explicit)).expanduser()
        if p.is_file():
            return p
    if DEFAULT_SOUNDFONT.is_file():
        return DEFAULT_SOUNDFONT
    return None

# 转写默认参数
DEFAULT_SAMPLE_RATE = 44100
DEFAULT_SEGMENT_SIZE = 16.0
DEFAULT_SEGMENT_HOP = 8.0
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
    env["PATH"] = os.pathsep.join(p for p in parts if p)
    # demucs 权重已本地缓存，禁止联网检查（本机 HF 不可达）
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["TORCH_HOME"] = str(model_root_dir())
    return env


def patch_runtime_env() -> None:
    """把 ffmpeg 目录写回当前进程 PATH（demucs/pydub 直接依赖 PATH）。"""
    parts = [str(FFMPEG_DIR), os.environ.get("PATH", "")]
    os.environ["PATH"] = os.pathsep.join(p for p in parts if p)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(model_root_dir()))


def is_cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415
    except Exception:
        return False
    return bool(torch.cuda.is_available())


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
