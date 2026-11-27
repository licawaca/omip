"""应用状态：导入文件、分离结果、转写工程、设置。

GUI 层共享状态集中在这里，页之间通过信号刷新。

本轮（工作台重构）新增：
- 每首歌曲独立 ``song_id``：任务唯一性键 ``song_id + operation + stem_id`` 的基础。
- 每首歌曲独立的分离/转写状态字段，切换歌曲时按歌曲恢复，不继承其它歌曲的
  「分离中 / 转写中」。
- BPM 相关字段：``bpm_detected``（自动估算）、``bpm_confidence``、``bpm_user``
  （用户手动值）、``tempo_override``（MIDI 工程 BPM 覆盖）。
"""

from __future__ import annotations

import gc
import logging
import pathlib
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QObject, Signal

from ..config import default_separation_model, load_app_settings, update_app_settings
from ..core.audio import AudioInfo
from ..core.midi_project import MidiProject
from ..core.postprocess import PostprocessParams
from ..core.separation import Stem
from ..core.transcription import TranscribeParams

log = logging.getLogger(__name__)

# 分离状态机（每首歌独立）
SEP_IDLE = "idle"
SEP_RUNNING = "running"
SEP_DONE = "done"
SEP_FAILED = "failed"
SEP_CANCELLED = "cancelled"


def _new_song_id() -> str:
    return uuid.uuid4().hex[:10]


@dataclass
class TranscriptionResult:
    """一次转写任务的稳定结果标识（P0-8：预览/播放只绑定到这里）。"""

    task_id: str
    engine: str
    source: str
    project: MidiProject
    midi_path: pathlib.Path
    render_path: pathlib.Path
    label: str = ""
    variant: str = "final"  # final | raw
    raw_note_count: int = 0
    final_note_count: int = 0
    removed_count: int = 0
    created_at: float = 0.0
    # 与 project.tracks 顺序一致的分轨渲染 WAV（供分轨音量 / 静音 / 独奏）；
    # 空列表表示该结果没有分轨音频，界面退化为单路 MIDI 音量。
    track_render_paths: list[pathlib.Path] = field(default_factory=list)

    @property
    def result_id(self) -> str:
        return f"{self.task_id}:{self.engine}:{self.source}:{self.variant}"

    @property
    def is_raw(self) -> bool:
        return self.variant == "raw"


@dataclass
class ImportedFile:
    info: AudioInfo
    stems: list[Stem] = field(default_factory=list)
    separation_task_id: str | None = None
    projects: list[MidiProject] = field(default_factory=list)
    midi_paths: list[pathlib.Path] = field(default_factory=list)
    render_paths: list[pathlib.Path] = field(default_factory=list)
    results: list[TranscriptionResult] = field(default_factory=list)
    selected_source: str = ""
    selected_engine: str = "transkun"
    selected_result_id: str = ""
    selected_stems: list[str] = field(default_factory=list)
    last_error: str = ""

    # --- 多歌曲状态隔离 ---------------------------------------------------
    song_id: str = field(default_factory=_new_song_id)
    separation_state: str = SEP_IDLE
    # source key -> 状态（running/done/failed/cancelled）；只保留最近一次
    transcription_states: dict[str, str] = field(default_factory=dict)
    # source key -> task id（用于「同一歌曲同一音轨不重复提交」与失败恢复）
    transcription_task_ids: dict[str, str] = field(default_factory=dict)
    # 音频解码/波形是否就绪（导入后异步补齐）
    decoded: bool = False
    # 用户是否手动改过分离结果（用于「重新分离」确认）
    separation_revision: int = 0

    # --- BPM ---------------------------------------------------------------
    # 原曲自动估算值（永远是估算，可能半拍/双拍偏差）
    bpm_detected: float | None = None
    bpm_confidence: float = 0.0
    bpm_alternatives: list[float] = field(default_factory=list)
    bpm_method: str = ""
    # 用户手动设置的原曲 BPM；一旦写入，自动检测不得覆盖
    bpm_user: float | None = None
    # MIDI 工程 BPM 覆盖（None = 跟随选中结果自身的 tempo）
    tempo_override: float | None = None

    # --- 播放 ---------------------------------------------------------------
    # 播放状态按歌曲归属：切歌 / 删除文件后不会把播放目标算到别的歌上
    play_mode: str = "none"      # none / original / midi / stem / mix
    active_stem: str = ""        # 当前播放目标若是分离音轨，记录其 key
    play_layers: dict = field(default_factory=dict)

    @property
    def path(self) -> pathlib.Path:
        return pathlib.Path(self.info.path)

    @property
    def name(self) -> str:
        return pathlib.Path(self.info.path).name

    @property
    def display_name(self) -> str:
        return pathlib.Path(self.info.path).stem

    @property
    def is_separating(self) -> bool:
        return self.separation_state == SEP_RUNNING

    @property
    def has_stems(self) -> bool:
        return bool(self.stems)

    @property
    def bpm(self) -> float | None:
        """原曲 BPM 的当前有效值：用户手动值优先。"""
        if self.bpm_user is not None:
            return self.bpm_user
        return self.bpm_detected

    @property
    def bpm_is_estimate(self) -> bool:
        return self.bpm_user is None and self.bpm_detected is not None

    def stem(self, key: str) -> Stem | None:
        for stem in self.stems:
            if stem.key == key:
                return stem
        return None

    def source_path(self) -> pathlib.Path:
        if self.selected_source == "original":
            return self.path
        for stem in self.stems:
            if stem.key == self.selected_source:
                return pathlib.Path(stem.path)
        return self.path

    def source_path_for(self, source: str) -> pathlib.Path:
        """按指定音源解析本地路径（提交时固化，避免运行期选择漂移）。

        ``original`` → 原曲；否则在 stems 中按 key 精确匹配；未命中回退原曲，
        与 ``source_path`` 的兜底语义一致。
        """
        if source == "original":
            return self.path
        for stem in self.stems:
            if stem.key == source:
                return pathlib.Path(stem.path)
        return self.path


@dataclass
class Settings:
    device: str = "auto"
    separation_model: str = field(default_factory=default_separation_model)
    soundfont: str = ""
    output_dir: str = ""
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3
    minimum_note_length: float = 60.0
    segment_size: float = 16.0
    segment_hop: float = 8.0
    discard_second_half: bool = False
    merge_incomplete: bool = True
    use_postprocess: bool = True
    auto_detect_bpm: bool = True
    postprocess: PostprocessParams = field(default_factory=PostprocessParams)

    @classmethod
    def load_persisted(cls) -> "Settings":
        """从本地 settings.json 读取已保存的设置（未配置字段保留默认）。"""
        raw = load_app_settings()
        s = cls()
        if not raw:
            return s
        try:
            if isinstance(raw.get("device"), str) and raw["device"] in ("auto", "cuda", "cpu"):
                s.device = raw["device"]
            if isinstance(raw.get("soundfont"), str):
                s.soundfont = raw["soundfont"]
            if isinstance(raw.get("output_dir"), str):
                s.output_dir = raw["output_dir"]
            for fkey, lo, hi in (
                ("onset_threshold", 0.01, 0.99),
                ("frame_threshold", 0.01, 0.99),
                ("minimum_note_length", 10.0, 1000.0),
                ("segment_size", 1.0, 120.0),
                ("segment_hop", 0.5, 60.0),
            ):
                if isinstance(raw.get(fkey), (int, float)) and not isinstance(raw.get(fkey), bool):
                    val = float(raw[fkey])
                    if lo <= val <= hi:
                        setattr(s, fkey, val)
            for bkey in ("discard_second_half", "merge_incomplete", "use_postprocess", "auto_detect_bpm"):
                if isinstance(raw.get(bkey), bool):
                    setattr(s, bkey, raw[bkey])
            pp = raw.get("postprocess")
            if isinstance(pp, dict):
                if isinstance(pp.get("min_note_duration"), (int, float)) and not isinstance(pp.get("min_note_duration"), bool):
                    s.postprocess.min_note_duration = max(0.0, min(2.0, float(pp["min_note_duration"])))
                if isinstance(pp.get("merge_gap"), (int, float)) and not isinstance(pp.get("merge_gap"), bool):
                    s.postprocess.merge_gap = max(0.0, min(1.0, float(pp["merge_gap"])))
                if isinstance(pp.get("target_velocity"), (int, float)) and not isinstance(pp.get("target_velocity"), bool):
                    s.postprocess.target_velocity = max(1, min(127, int(pp["target_velocity"])))
                if isinstance(pp.get("quantize"), bool):
                    s.postprocess.quantize = pp["quantize"]
        except Exception:  # noqa: BLE001
            pass
        return s

    def to_persisted_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "separation_model": self.separation_model,
            "soundfont": self.soundfont,
            "output_dir": self.output_dir,
            "onset_threshold": float(self.onset_threshold),
            "frame_threshold": float(self.frame_threshold),
            "minimum_note_length": float(self.minimum_note_length),
            "segment_size": float(self.segment_size),
            "segment_hop": float(self.segment_hop),
            "discard_second_half": bool(self.discard_second_half),
            "merge_incomplete": bool(self.merge_incomplete),
            "use_postprocess": bool(self.use_postprocess),
            "auto_detect_bpm": bool(self.auto_detect_bpm),
            "postprocess": {
                "min_note_duration": float(self.postprocess.min_note_duration),
                "merge_gap": float(self.postprocess.merge_gap),
                "target_velocity": int(self.postprocess.target_velocity),
                "quantize": bool(self.postprocess.quantize),
            },
        }

    def transcribe_params(self, **overrides: Any) -> TranscribeParams:
        base = TranscribeParams(
            onset_threshold=self.onset_threshold,
            frame_threshold=self.frame_threshold,
            minimum_note_length=self.minimum_note_length,
            segment_size=self.segment_size,
            segment_hop=self.segment_hop,
            discard_second_half=self.discard_second_half,
            merge_incomplete=self.merge_incomplete,
        )
        for key, value in overrides.items():
            if hasattr(base, key):
                setattr(base, key, value)
        return base


class AppState(QObject):
    files_changed = Signal()
    file_changed = Signal(int)
    settings_changed = Signal()
    current_changed = Signal(int)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.files: list[ImportedFile] = []
        self.settings = Settings.load_persisted()
        self.current_index = -1
        self.active_task_id: str | None = None
        # 清空前的钩子：让 GUI / 模型层先释放与旧文件绑定的缓存（波形、Pixmap、
        # 媒体源），避免长时间使用后内存单调增长。
        self.on_clear: Callable[[], None] | None = None

    # ------------------------------------------------------------------
    def add_file(self, info: AudioInfo | ImportedFile) -> ImportedFile:
        item = info if isinstance(info, ImportedFile) else ImportedFile(info=info)
        if not item.song_id:
            item.song_id = _new_song_id()
        self.files.append(item)
        self.current_index = len(self.files) - 1
        self.files_changed.emit()
        self.current_changed.emit(self.current_index)
        return item

    def remove_file(self, index: int) -> None:
        if 0 <= index < len(self.files):
            removed = self.files.pop(index)
            self._remove_render_wavs(removed)
            if index < self.current_index:
                self.current_index -= 1
            elif self.current_index >= len(self.files):
                self.current_index = len(self.files) - 1
            self.files_changed.emit()
            self.current_changed.emit(self.current_index)

    @staticmethod
    def _remove_render_wavs(item: ImportedFile) -> None:
        """删除 item 的临时预览/分轨渲染 WAV（不动 MIDI/原曲/stems）。"""
        candidates: list[pathlib.Path] = list(item.render_paths)
        track_dirs: list[pathlib.Path] = []
        seen: set[str] = set()
        for result in item.results:
            candidates.append(result.render_path)
            candidates.extend(result.track_render_paths)
        for raw in candidates:
            path = pathlib.Path(raw)
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            try:
                if path.is_file():
                    path.unlink(missing_ok=True)
            except OSError:
                continue
            if path.parent.name.endswith("_tracks"):
                track_dirs.append(path.parent)
        for directory in track_dirs:
            try:
                directory.rmdir()
            except OSError:
                pass

    def clear(self) -> None:
        """清空全部文件，并删除其临时渲染 WAV（一次只处理一个音频时用）。

        先回调 ``on_clear`` 让持有旧数据的组件释放缓存（波形峰值、Pixmap、
        媒体源），再删文件；最后强制 GC 回收无引用的 numpy / Qt 对象。
        """
        hook = self.on_clear
        if hook is not None:
            try:
                hook()
            except Exception:  # noqa: BLE001 - 清理失败不能阻断导入
                log.debug("AppState.on_clear 执行失败", exc_info=True)
        for item in self.files:
            self._remove_render_wavs(item)
        self.files.clear()
        self.current_index = -1
        gc.collect(0)
        self.files_changed.emit()
        self.current_changed.emit(self.current_index)

    def current(self) -> ImportedFile | None:
        if 0 <= self.current_index < len(self.files):
            return self.files[self.current_index]
        return None

    def set_current(self, index: int) -> None:
        if 0 <= index < len(self.files):
            self.current_index = index
            self.current_changed.emit(index)

    def index_of(self, item: ImportedFile | None) -> int:
        """按对象身份查索引（任务闭包持有 item，不用相等比较）。"""
        if item is None:
            return -1
        for i, existing in enumerate(self.files):
            if existing is item:
                return i
        return -1

    def find_by_song_id(self, song_id: str) -> tuple[ImportedFile | None, int]:
        for i, item in enumerate(self.files):
            if item.song_id == song_id:
                return item, i
        return None, -1

    def update_settings(self, persist: bool = False, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if hasattr(self.settings, key):
                setattr(self.settings, key, value)
        if persist:
            self.save_settings_to_disk()
        self.settings_changed.emit()

    def save_settings_to_disk(self) -> None:
        try:
            update_app_settings(self.settings.to_persisted_dict())
        except Exception:  # noqa: BLE001
            log.debug("保存 settings.json 失败", exc_info=True)

    def describe(self) -> str:
        return f"{len(self.files)} 个文件 | 当前：{self.current().name if self.current() else '无'}"
