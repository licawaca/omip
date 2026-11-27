"""工作台页：顶部全局控制栏 + 左侧乐器面板 + 右侧工作区。

布局（参考 NeuralNote 的分区，只借鉴界面结构，不复制其资源 / 代码）：

- **顶部**：``TransportBar`` —— 软件名称 / 回到开头 / 播放暂停 / 循环 / 当前时间 /
  总时长 / 转写模型 / ORIG ↔ MIDI 混音 / 主输出音量 / 静音。
  （设置入口只保留左侧导航栏；顶部原曲 / MIDI 独立音量滑块已删除，
  只保留 ORIG ↔ MIDI 混音与 MASTER 总音量。）
- **左侧**：``InstrumentsPanel`` —— 文件列表、当前文件的转写操作与分离音轨。
  MIDI 乐器的混音 / 试听统一由顶部主播放栏承担，左侧不再重复渲染 MIDI 轨道行。
- **右侧**：A 音频标题与导出工具栏 / B 原曲时间轴波形 / C MIDI 钢琴卷帘 /
  D 底部状态区。

时间轴：原曲波形与钢琴卷帘共用同一时间轴（``_tl_total`` = 原曲与 MIDI 的最大
时长），卷帘缩放 / 滚动时原曲波形同步跟随，播放头同步移动。

播放语义（明确区分，不复用错误入口）：

- ``original``：只播原曲；``midi``：只播当前选中 MIDI 的合成音频；
- ``stem``：播当前勾选的分离音轨，播放中可动态增删（``updateAudioRequested``）；
- ``mix``：原曲 + MIDI 合成同时播放，由顶部 ORIG ↔ MIDI 滑块控制相对比例。
"""

from __future__ import annotations

import dataclasses
import gc
import os
import pathlib
import shutil
import time

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThread, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ...config import (
    DEFAULT_RENDER_SAMPLE_RATE,
    DEFAULT_RENDER_TAIL_SECONDS,
    DEFAULT_SOUNDFONT,
    MODEL_MIN_TIER,
    MODEL_WEIGHT_RELATIVE,
    OUTPUT_DIR,
    SEPARATION_MODELS,
    SUPPORTED_AUDIO_EXTS,
    find_model_weight,
    model_partial_bytes,
    model_root_dir,
    resolve_soundfont,
    set_default_separation_model,
)
from ...core.audio import (
    AudioInfo,
    decode_float_wav,
    decode_wav,
    probe_audio,
    task_work_dir,
)
from ...core.bpm import BpmEstimate, detect_bpm
from ...core.gpu import (
    VRAM_TIER_LABELS,
    model_fits_tier,
    recommend_vram_tier,
    resolve_device,
)
from ...core.in_use import register, unregister
from ...core.midi_project import MidiProject, export_midi
from ...core.playback import MIDI_RENDER_VERSION
from ...core.postprocess import process_project
from ...core.separation import (
    STEM_DISPLAY,
    STEM_EXPORT_FILTERS,
    DemucsSeparator,
    allowed_transcribe_sources,
    default_stem_export_name,
    export_stem,
    infer_stem_export_ext,
    mix_stems_to_wav,
    recommended_transcribe_source,
    separate_audio,
)
from ...core.tasks import TaskConflict, TaskContext, TaskManager, TaskState
from ...core.transcription import available_transcribers, get_transcriber
from ...core.transcription_quality import note_summary
from ...exceptions import TaskCancelled
from ...logging_setup import get_logger
from ..player import AudioPlayer, AudioSource
from ..state import (
    SEP_CANCELLED,
    SEP_DONE,
    SEP_FAILED,
    SEP_IDLE,
    SEP_RUNNING,
    AppState,
    ImportedFile,
    TranscriptionResult,
)
from ..style import COLORS
from ..widgets.bpm_box import BpmBox
from ..widgets.elided_label import ElidedLabel
from ..render_bridge import RenderBridge
from ..widgets.instruments_panel import InstrumentsPanel
from ..widgets.piano_roll import PianoRoll
from ..widgets.timeline_waveform import TimelineWaveform
from ..widgets.transport_bar import TransportBar
from ..widgets.waveform_loader import WaveformLoader

_FILTER = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_AUDIO_EXTS))

log = get_logger("workspace")

#: 「开始转写 / 分离音轨」前必弹的卡顿提醒（每次点击都弹，不做会话记忆）。
OPERATION_CONFIRM_TITLE = "操作提示"
OPERATION_CONFIRM_TEXT = (
    "转换音频或分离音轨期间界面可能会出现短暂卡顿，"
    "请耐心等待处理完成后再继续操作。是否立即开始？"
)


# ----------------------------------------------------------------------
# 后台导入：probe + 波形都在线程池里做，主线程只接结果
# ----------------------------------------------------------------------
class _ProbeSignals(QObject):
    ready = Signal(str, object)
    failed = Signal(str, str)


class _ProbeJob(QRunnable):
    """单个文件的探测任务：``probe_audio`` + 波形峰值。

    ``signals`` 必须由调用方持有（parent 为工作台）：QRunnable 跑完会被
    Qt 自动销毁，如果信号对象挂在 runnable 上，跨线程排队的那次 emit
    会随着对象析构一起丢失，界面永远收不到结果。
    """

    def __init__(self, path: str, signals: _ProbeSignals, buckets: int = 800, alive: list[bool] | None = None):
        super().__init__()
        self.path = path
        self.buckets = buckets
        self.signals = signals
        self.alive = alive

    def run(self) -> None:  # noqa: D401
        if self.alive is not None and not self.alive[0]:
            return
        try:
            info = probe_audio(self.path)
        except Exception as exc:  # noqa: BLE001 - 交给 GUI 提示
            if self.alive is None or self.alive[0]:
                try:
                    self.signals.failed.emit(self.path, str(exc))
                except RuntimeError:
                    pass
            return
        if self.alive is None or self.alive[0]:
            try:
                self.signals.ready.emit(self.path, info)
            except RuntimeError:
                pass


class _BpmJob(QRunnable):
    """BPM 估算任务：librosa 节拍跟踪，几十毫秒到数秒，必须离开主线程。"""

    def __init__(self, path: str, signals: _ProbeSignals, alive: list[bool] | None = None):
        super().__init__()
        self.path = path
        self.signals = signals
        self.alive = alive

    def run(self) -> None:  # noqa: D401
        if self.alive is not None and not self.alive[0]:
            return
        try:
            estimate = detect_bpm(self.path)
        except Exception as exc:  # noqa: BLE001 - 估算失败不影响其它功能
            if self.alive is None or self.alive[0]:
                try:
                    self.signals.failed.emit(self.path, str(exc))
                except RuntimeError:
                    pass
            return
        if self.alive is None or self.alive[0]:
            try:
                self.signals.ready.emit(self.path, estimate)
            except RuntimeError:
                pass


class WorkspacePage(QWidget):
    # 整体替换播放源并从头播放
    playAudioRequested = Signal(list, int)
    # 增量更新播放源（保留位置与播放状态），用于播放中勾选/取消音轨
    updateAudioRequested = Signal(list, int)
    stopAudioRequested = Signal()
    # 波形点击定位：直接 seek 当前播放源
    seekAudioRequested = Signal(float)
    # 波形点击定位：该音轨未在播放 → 从指定秒开始播放
    playFromRequested = Signal(list, int, float)
    # 单路音量/静音/独奏调整（不重启播放）
    sourceVolumeRequested = Signal(str, float)
    sourceMuteRequested = Signal(str, bool)
    sourceSoloRequested = Signal(str, bool)
    # 切歌 / 停止 / 重新导入：释放不再使用的媒体源，避免解码器常驻内存
    mediaReleaseRequested = Signal()
    # 缺失模型确认下载：通知主窗口切到「模型」页并开始下载该模型
    modelDownloadRequested = Signal(str)
    # 设置入口只在左侧导航栏保留（顶部重复入口已删除），故不再有 openSettingsRequested

    def __init__(
        self,
        state: AppState,
        task_manager: TaskManager,
        player: AudioPlayer,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._state = state
        self._tm = task_manager
        self._player = player
        self._active_index = -1
        self._roll_index: int | None = None
        # 卷帘当前显示的是哪一条结果（用于判断是否需要重载预览）
        self._roll_result_id: str = ""
        # 测试注入的确认框回答（None = 走真实 QMessageBox）
        self._confirm_hook = None
        # 记住上次下载单条音轨的目录，连续保存多条音轨时不必重复选路径
        self._last_stem_export_dir: pathlib.Path | None = None
        # MIDI 渲染走独立子进程（QProcess），主线程不再被合成/归一化抢 GIL。
        self._render_bridge = RenderBridge(self)
        self._render_bridge.progress.connect(
            lambda ticket, frac, stage: log.debug(
                "渲染进度 %.2f %s", frac, stage
            )
        )
        self._task_index: dict[str, int] = {}
        # 任务捕获的 ImportedFile：任务运行期间即使工作台顺序变化也不串台
        self._task_items: dict[str, ImportedFile] = {}
        # 当前播放源，用于把播放位置映射回对应音轨波形
        self._playing_sources: list = []
        self._playing_index: int | None = None
        # 当前播放模式：none / original / midi / stem / mix
        self._play_mode = "none"
        # set_playing_sources 预解析出的刷新目标（("wave",) / ("stem", key, dur)），
        # 供 30 FPS 的 set_playhead 热路径使用。
        self._playing_targets: list[tuple] = []
        self._playing_result_id: str = ""
        # 顶部播放栏是否拥有当前播放：分轨试听时为 False，
        # 顶部键保持「▶ 播放」且进度条不作为分轨控制器。
        self._transport_owns = False
        # 启动播放期间忽略 set_sources() 产生的瞬态 "stopped"：
        # 主窗口会先 set_sources（内部停止旧媒体并 emit stopped）再 play()，
        # 若不复位守卫，_begin_play 刚写入的 _play_mode 会被这个 stopped 吞掉。
        self._starting_playback = False
        # MIDI 预览时间轴总时长（来自工程，而不是渲染音频的尾部时长）
        self._roll_total = 0.0
        # 全局时间轴时长 = max(原曲时长, MIDI 时长)
        self._tl_total = 0.0
        self._wave_view_key: tuple[float, float] | None = None
        # 当前结果每条 MIDI 轨道对应的渲染音频（与 project.tracks 同序）
        self._track_paths: dict[str, str] = {}
        self._wave_loader = WaveformLoader(buckets=800, parent=self)
        self._wave_loader.ready.connect(self._on_waveform_ready)
        # 重新导入 / 清空工程时先释放旧缓存，再让 state 删文件
        self._state.on_clear = self._release_media_resources
        # 后台线程池：导入探测与 BPM 估算拆分独立池，避免 librosa 冷加载阻塞快速重导入
        self._probe_pool = QThreadPool(self)
        self._probe_pool.setMaxThreadCount(2)
        self._probe_pool.setThreadPriority(QThread.Priority.LowPriority)
        self._bpm_pool = QThreadPool(self)
        self._bpm_pool.setMaxThreadCount(1)
        self._bpm_pool.setThreadPriority(QThread.Priority.LowPriority)
        self._import_generation = 0
        self._cleared_generation = 0
        self._pending_imports = 0
        # 每个导入路径属于哪一批：旧批次的结果回来后只入状态、不抢选中项
        self._import_gen_by_path: dict[str, int] = {}
        self._bpm_inflight: set[str] = set()
        # 后台任务的信号对象由工作台持有：QRunnable 跑完即被销毁，
        # 挂在 runnable 上的信号会连同排队中的 emit 一起丢失。
        self._probe_signals = _ProbeSignals(self)
        self._probe_signals.ready.connect(self._on_probe_ready)
        self._probe_signals.failed.connect(self._on_probe_failed)
        self._bpm_signals = _ProbeSignals(self)
        self._bpm_signals.ready.connect(self._on_bpm_ready)
        self._bpm_signals.failed.connect(self._on_bpm_failed)
        # 当前大波形显示的目标指纹与结果摘要缓存（避免每次进度刷新重算 O(N) / 击穿双缓存）
        self._wave_target: tuple[str, ...] = ("empty",)
        self._last_wave_peaks_sig: tuple | None = None
        self._summary_cache: tuple[MidiProject, int, dict] | None = None
        self._last_running_stems: tuple[int, frozenset[str]] | None = None
        alive = [True]
        self._alive = alive
        self.destroyed.connect(lambda *_a, a=alive: a.__setitem__(0, False))

        # ── 顶部：全局播放与混音控制栏 ──
        self._transport = TransportBar(player, self)
        self._transport.engineChanged.connect(self._on_transport_engine)
        self._transport.playRequested.connect(self._on_play_requested)
        self._transport.stopRequested.connect(self._on_stop_requested)
        self._transport.seekFractionRequested.connect(self._on_transport_seek)
        # 播放器自然结束 / 暂停时同步左侧按钮与工作台播放态。
        self._player.stateChanged.connect(self._on_player_state)

        # ── 左侧：文件工具栏 + 乐器面板 ──
        self._btn_import = QPushButton("导入音频")
        self._btn_import.setObjectName("primary")
        self._btn_import.setMinimumWidth(104)
        # 分离操作只保留一个入口：左侧乐器面板的「分离音轨 / 重新分离 / 分离中…」
        # 按钮（带状态与进度）。顶部不再放「分离全部音轨」，避免出现第二个可点击
        # 的分离控件。批量分离能力保留在 `_separate_all()`，仅不再暴露为界面按钮。
        self._hint = ElidedLabel("支持 wav / mp3 / flac / m4a / opus / ogg 等；可拖拽文件到此处")
        self._hint.setObjectName("muted")
        file_bar = QHBoxLayout()
        file_bar.setSpacing(8)
        file_bar.addWidget(self._btn_import)
        file_bar.addWidget(self._hint, 1)

        self._panel = InstrumentsPanel(self)
        self._panel.setMinimumWidth(322)
        self._panel.setMaximumWidth(430)
        left = QWidget(self)
        left.setObjectName("card")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(4, 6, 4, 6)
        left_layout.setSpacing(6)
        left_layout.addLayout(file_bar)
        left_layout.addWidget(self._panel, 1)

        # ── 右侧 A：音频标题与导出工具栏 ──
        # 文件名统一右端省略 + tooltip 全文（跑马灯会从左端丢字符，出现半截字）。
        self._file_name = ElidedLabel("未加载音频")
        self._file_name.setObjectName("fileName")
        self._file_name.setMinimumWidth(108)
        self._result_info = ElidedLabel("")
        self._result_info.setObjectName("muted")
        self._result_info.setMinimumWidth(84)
        self._result_box = QComboBox()
        # 结果标签很长（引擎 + 来源 + 变体 + 音符统计）。默认策略会让下拉框
        # 的最小宽度跟着最长条目膨胀，把整窗最小宽度顶到 1280 以上；
        # 这里改成按字符数封顶，完整文本走 tooltip / 悬停查看。
        self._result_box.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._result_box.setMinimumContentsLength(8)
        self._result_box.setMinimumWidth(120)
        self._result_box.setToolTip("选择要预览 / 对比的 MIDI 结果")
        self._btn_export = QPushButton("导出 MIDI")
        self._btn_export.setMinimumWidth(122)
        self._btn_export.setToolTip("导出当前选中的 MIDI 结果")
        file_toolbar = QHBoxLayout()
        file_toolbar.setSpacing(6)
        file_toolbar.addWidget(self._file_name, 1)
        file_toolbar.addWidget(self._result_info, 2)
        file_toolbar.addWidget(self._result_box)
        file_toolbar.addWidget(self._btn_export)

        # ── 右侧 A2：波形目标 + BPM ──
        self._wave_target_label = ElidedLabel("波形：—")
        self._wave_target_label.setObjectName("muted")
        self._wave_target_label.setMinimumWidth(96)
        # 只保留一个 BPM 控件（用户要求「应该直接是 bpm」）：显示当前 MIDI 工程
        # 速度，影响节拍网格与导出 tick 换算。原「原曲 BPM」控件已删除；原曲速度
        # 仍在后台自动检测（item.bpm_detected），只是不再单独占用一个控件。
        self._bpm = BpmBox(
            "BPM",
            tooltip=(
                "当前速度：影响节拍网格显示与导出 MIDI 的 tick 换算。"
                "原曲速度由后台自动检测。"
            ),
        )
        bpm_bar = QHBoxLayout()
        bpm_bar.setSpacing(10)
        bpm_bar.addWidget(self._wave_target_label, 1)
        bpm_bar.addWidget(self._bpm)

        # ── 右侧 B：原曲时间轴波形 ──
        self._wave = TimelineWaveform(height=120)

        # ── 右侧 C：MIDI 钢琴卷帘 ──
        self._roll_label = ElidedLabel("MIDI 预览")
        self._roll_label.setObjectName("muted")
        # 卷帘需要足够的可视高度：画布最小 280，加上控制行/进度条/滚动条
        self._roll = PianoRoll(height=280)
        self._roll.setMinimumHeight(320)
        roll_wrap = QWidget()
        roll_wrap.setObjectName("card")
        roll_layout = QVBoxLayout(roll_wrap)
        roll_layout.setContentsMargins(4, 6, 4, 6)
        roll_layout.setSpacing(4)
        roll_layout.addWidget(self._roll_label)
        roll_layout.addWidget(self._roll, 1)

        # 右上卡片：文件信息 + 波形目标 / BPM + 原曲波形
        top_card = QWidget()
        top_card.setObjectName("card")
        top_layout = QVBoxLayout(top_card)
        top_layout.setContentsMargins(4, 6, 4, 6)
        top_layout.setSpacing(6)
        top_layout.addLayout(file_toolbar)
        top_layout.addLayout(bpm_bar)
        top_layout.addWidget(self._wave)

        # 原曲波形与卷帘按 1:4 分配右侧高度（可拖动调整）
        right_split = QSplitter(Qt.Orientation.Vertical)
        right_split.addWidget(top_card)
        right_split.addWidget(roll_wrap)
        right_split.setStretchFactor(0, 1)
        right_split.setStretchFactor(1, 4)
        right_split.setSizes([200, 440])
        right_split.setCollapsible(0, False)
        right_split.setCollapsible(1, False)

        # ── 右侧 D：底部状态区 ──
        # 七个状态项排成两行：单行时它们的文字总宽会把窗口最小宽度顶到
        # 1280 以上（模型名一项就有 195px）。两行既保留完整文字，
        # 又把最小宽度压到单行最长的那一组。
        self._st_instruments = self._status_item("乐器 0")
        self._st_notes = self._status_item("音符 0")
        self._st_model = self._status_item("模型 —")
        self._st_range = self._status_item("音域 —")
        self._st_duration = self._status_item("时长 0.00s")
        self._st_progress = self._status_item("进度 —")
        self._st_task = self._status_item("状态 空闲")
        status_rows = QVBoxLayout()
        status_rows.setContentsMargins(0, 0, 0, 0)
        status_rows.setSpacing(0)
        for group in (
            (self._st_instruments, self._st_notes, self._st_range, self._st_duration),
            (self._st_model, self._st_progress, self._st_task),
        ):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(12)
            for label in group:
                row.addWidget(label)
            row.addStretch(1)
            status_rows.addLayout(row)
        status_wrap = QWidget()
        status_wrap.setLayout(status_rows)
        status_wrap.setStyleSheet(f"QWidget {{ background-color: {COLORS['surface']}; }}")
        # 状态栏并入右下钢琴卷帘卡片底部：左右两张主卡片底边完全齐平，
        # 状态统计不再单独占一行、也不破坏卡片边框的完整性。
        roll_layout.addWidget(status_wrap)

        right = QWidget(self)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        # 注意：file_toolbar / bpm_bar 属于 top_card（见上方 top_layout），
        # 不能再 addLayout 到这里——重复挂载只会得到一句
        # 「QLayout::addChildLayout: layout already has a parent」并且第二次
        # 添加被 Qt 直接丢弃。
        right_layout.addWidget(right_split, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 900])
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        # 左侧栏固定宽度区间，右侧编辑区吃掉所有剩余空间
        splitter.setStretchFactor(0, 0)
        self._splitter = splitter

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._transport)
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet(f"color: {COLORS['border']};")
        outer.addWidget(line)
        outer.addWidget(splitter, 1)

        self._btn_import.clicked.connect(self._import_dialog)
        self._result_box.currentIndexChanged.connect(self._on_result_box_index)
        self._btn_export.clicked.connect(lambda: self._export_midi(self._active_index))
        self._bpm.valueEdited.connect(self._on_bpm_edited)
        self._wave.seekRequested.connect(self._on_wave_seek)
        self._panel.fileSelected.connect(self._set_active)
        self._panel.originalPlayRequested.connect(self._play_original)
        self._panel.transcribeRequested.connect(self._start_transcribe)
        self._panel.separateRequested.connect(self._start_separate)
        self._panel.separationModelChanged.connect(self._on_panel_separation_model_changed)

        self._panel.sourceChanged.connect(self._on_source_changed)
        self._panel.exportRequested.connect(self._export_midi)
        self._panel.stemVolumeChanged.connect(self._on_stem_volume_changed)
        self._panel.stemMuteChanged.connect(self._on_stem_mute_changed)
        self._panel.stemSoloChanged.connect(self._on_stem_solo_changed)
        self._panel.stemPlayRequested.connect(self._play_stem)
        self._panel.stemDownloadRequested.connect(self._download_stem)
        self._panel.stemTranscribeRequested.connect(self._start_stem_transcribe)
        self._panel.stemWaveSeekRequested.connect(self._on_stem_wave_seek)
        self._panel.stemSelectionChanged.connect(self._on_stem_selection_changed)
        self._panel.stemSelectAllRequested.connect(self._on_stem_select_all_requested)

        self._state.files_changed.connect(self._on_files_changed)
        self._state.file_changed.connect(self._on_file_changed)
        self._state.settings_changed.connect(self._on_settings_changed)
        self._panel.set_separation_model(self._state.settings.separation_model)
        self._roll.seekRequested.connect(self._on_roll_seek)
        self._roll.zoomChanged.connect(lambda _v: self._sync_wave_view())
        self._roll.scrollChanged.connect(lambda _v: self._sync_wave_view())
        self._tm.signals.task_finished.connect(self._on_task_finished)
        self._tm.signals.task_updated.connect(self._on_task_updated)
        self._tm.signals.task_added.connect(self._on_task_added)

        self.setAcceptDrops(True)
        self._rebuild_panel()
        self._update_bpm_boxes(None)
        self._update_file_bar()

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    @staticmethod
    def _status_item(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("statusItem")
        return label

    def _active_item(self) -> ImportedFile | None:
        if 0 <= self._active_index < len(self._state.files):
            return self._state.files[self._active_index]
        return None

    @staticmethod
    def _norm_path(path) -> str:
        try:
            resolved = str(pathlib.Path(path).resolve())
        except OSError:
            resolved = str(path)
        return os.path.normcase(os.path.normpath(resolved))

    @classmethod
    def _path_under(cls, path, directory) -> bool:
        """大小写无关地判断 ``path`` 是否位于 ``directory`` 目录内。"""
        p = cls._norm_path(path)
        d = cls._norm_path(directory).rstrip(os.sep)
        return p == d or p.startswith(d + os.sep)

    # ------------------------------------------------------------------
    # 导入
    # ------------------------------------------------------------------
    def _update_import_button(self) -> None:
        """已有音频时按钮变「重新导入」，一次只处理一个文件。"""
        has_files = bool(self._state.files)
        self._btn_import.setText("重新导入" if has_files else "导入音频")
        self._btn_import.setToolTip(
            "重新导入会替换当前音频（一次一个文件）"
            if has_files
            else "导入一个音频文件"
        )

    def _import_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择音频文件", "", f"音频文件 ({_FILTER})"
        )
        if not path:
            return
        # 一次只处理一个文件：已有音频时先清空，再导入新文件。
        if self._state.files:
            self._stop_playback()
            self._state.clear()
        self._import_paths([path])

    def _import_paths(self, paths: list[str]) -> None:
        """异步导入：探测与波形计算都在线程池，主线程不做长解码。

        每批导入带一个递增 ``_import_generation``：旧批次的结果回来后，
        如果已经开始了新批次，只把文件加进状态，不再改界面选中项，
        避免「旧请求覆盖新选中」。
        """
        existing = {self._norm_path(item.path) for item in self._state.files}
        todo: list[str] = []
        for raw in paths:
            p = pathlib.Path(raw)
            if not p.exists():
                self._toast("导入失败", f"{p.name}\n文件不存在")
                continue
            norm = self._norm_path(p)
            if norm in existing or norm in self._import_gen_by_path:
                continue
            existing.add(norm)
            todo.append(str(p))
        if not todo:
            return
        self._import_generation += 1
        generation = self._import_generation
        self._pending_imports += len(todo)
        self._panel.set_status(f"正在导入 {len(todo)} 个文件…", "muted")
        for path in todo:
            self._import_gen_by_path[self._norm_path(path)] = generation
            self._probe_pool.start(_ProbeJob(path, self._probe_signals, alive=self._alive))

    def _on_probe_ready(self, path: str, info: AudioInfo) -> None:
        if not self._alive[0]:
            return
        generation = self._import_gen_by_path.pop(self._norm_path(path), None)
        self._pending_imports = max(0, self._pending_imports - 1)
        if generation is None or generation <= self._cleared_generation:
            return
        item = self._state.add_file(info)
        # 导入即后台算波形并预热播放缓存（MP3/M4A 提前解码，点击秒开不卡主线程）
        self._wave_loader.load(item.path)
        self._player.prewarm_file(item.path)
        if generation == self._import_generation:
            self._rebuild_panel()
            self._state.set_current(self._active_index)
        if self._pending_imports == 0:
            self._panel.set_status(f"已导入 {item.name}", "muted")
        # 稍微错开 450ms 再启动 BPM 估算，让波形与播放预解码先秒级完成，避免 librosa 冷导入抢锁卡顿
        alive = self._alive
        QTimer.singleShot(
            450,
            lambda it=item, a=alive: self._request_bpm_estimate(it)
            if (a[0] and it in self._state.files)
            else None,
        )

    def _on_probe_failed(self, path: str, error: str) -> None:
        self._import_gen_by_path.pop(self._norm_path(path), None)
        self._pending_imports = max(0, self._pending_imports - 1)
        self._toast("导入失败", f"{pathlib.Path(path).name}\n{error}")
        if self._pending_imports == 0:
            self._panel.set_status("导入失败", "danger")

    # ------------------------------------------------------------------
    # BPM 自动估算
    # ------------------------------------------------------------------
    def _request_bpm_estimate(self, item: ImportedFile) -> None:
        if not self._state.settings.auto_detect_bpm:
            return
        if item.bpm_user is not None:
            return  # 用户手动值优先，自动检测不得覆盖
        if item.bpm_detected is not None:
            return
        if self._norm_path(item.path) in self._bpm_inflight:
            return
        self._bpm_inflight.add(self._norm_path(item.path))
        self._bpm_pool.start(_BpmJob(str(item.path), self._bpm_signals, alive=self._alive))

    def _on_bpm_ready(self, path: str, estimate: BpmEstimate) -> None:
        self._bpm_inflight.discard(self._norm_path(path))
        item, _index = self._item_by_path(path)
        if item is None:
            return
        if item.bpm_user is not None:
            return  # 期间用户已手动设置，不覆盖
        item.bpm_detected = float(estimate.bpm)
        item.bpm_confidence = float(estimate.confidence)
        item.bpm_alternatives = list(estimate.alternatives)
        item.bpm_method = estimate.method

    def _on_bpm_failed(self, path: str, error: str) -> None:
        self._bpm_inflight.discard(self._norm_path(path))
        log.debug("BPM 估算失败：%s（%s）", path, error)

    def _item_by_path(self, path) -> tuple[ImportedFile | None, int]:
        target = self._norm_path(path)
        for i, item in enumerate(self._state.files):
            if self._norm_path(item.path) == target:
                return item, i
        return None, -1

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._sync_wave_view()

    def dropEvent(self, event) -> None:  # noqa: N802
        raw_paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if not raw_paths:
            return
        valid_audio = [
            p
            for p in raw_paths
            if pathlib.Path(p).is_file()
            and pathlib.Path(p).suffix.lower() in SUPPORTED_AUDIO_EXTS
        ]
        if not valid_audio:
            supported = " / ".join(ext.lstrip(".") for ext in SUPPORTED_AUDIO_EXTS)
            self._toast("不支持的文件格式", f"请拖入音频文件（支持 {supported}）。")
            return
        # 与「导入音频 / 重新导入」保持一致：一次只处理一个文件，拖入新音频时先停播并替换
        if self._state.files:
            self._stop_playback()
            self._state.clear()
        self._import_paths([valid_audio[0]])

    # ------------------------------------------------------------------
    # 面板与右侧信息
    # ------------------------------------------------------------------
    def _rebuild_panel(self) -> None:
        self._panel.set_files(self._state.files)
        if self._active_index >= len(self._state.files):
            self._active_index = len(self._state.files) - 1
        if self._active_index < 0 and self._state.files:
            self._active_index = 0
        self._set_active(self._active_index, force=True)

    def _set_active(self, index: int, force: bool = False) -> None:
        if not force and index == self._active_index:
            return
        if not (0 <= index < len(self._state.files)):
            self._active_index = -1
            self._last_running_stems = None
            self._stop_playback()
            self._release_active_media()
            self._transport.set_play_ready(False)
            self._panel.set_active_index(-1)
            self._clear_preview()
            self._panel.set_stems([])
            self._wave.clear()
            self._wave_target = ("empty",)
            self._last_wave_peaks_sig = None
            self._sync_separation_ui()
            self._sync_transcribe_ui()
            self._update_file_bar()
            self._update_timeline_total()
            self._update_status()
            return
        previous = self._active_index
        self._active_index = index
        self._last_running_stems = None
        if previous != index:
            # 播放状态属于上一首歌：切歌时停掉，避免播放器还在放别的歌而
            # 界面已经切到新歌（进度条 / 波形 / 卷帘会一起串台）。
            self._stop_playback()
            # 旧歌的媒体源不再使用：立即释放解码器，不等它自然析构。
            self._release_active_media()
        item = self._active_item()
        valid_engines = {k for k, _ in available_transcribers()}
        if item is not None and item.selected_engine not in valid_engines:
            item.selected_engine = "transkun"
        # 先更新 _active 再重建，保证轨道状态按当前文件读取
        self._panel.set_active_index(index)
        self._transport.set_engine(item.selected_engine if item else "transkun")
        self._transport.set_play_ready(item is not None)
        # 预览必须按当前歌曲重新加载：有结果就显示自己的，没有就清空。
        self._load_song_preview(index)
        self._panel.set_stems(item.stems if item else [])
        # 每首歌的分离 / 转写状态独立恢复，绝不继承别的歌的「分离中」
        self._sync_separation_ui()
        self._sync_transcribe_ui()
        self._update_stem_statuses(index)
        self._apply_cached_waveforms(index)
        self._update_file_bar()
        self._update_timeline_total()
        self._update_status()
        self._sync_wave_view()

    def _load_song_preview(self, index: int) -> None:
        """按 ``ImportedFile`` 加载它自己的 MIDI 预览。

        这里是「不同歌曲 MIDI 结果串用」的唯一修复点：预览、卷帘工程、
        轨道渲染路径、工程 BPM 全部从当前歌曲自己的结果取；当前歌曲没有
        结果时清空，而不是继续显示上一首的音符。
        """
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        result = self._selected_result(index) if item is not None else None
        if item is None or result is None:
            self._clear_preview()
            return
        self._apply_result(item, result)

    def _clear_preview(self) -> None:
        """清空 MIDI 预览（无结果 / 切到没转写的歌曲时调用）。"""
        self._roll_index = None
        self._roll_result_id = ""
        self._roll_total = 0.0
        self._track_paths = {}
        self._roll.set_project(None)
        self._roll.set_total_seconds(0.0)
        self._roll.set_bpm(120.0)
        self._roll.set_position_manual(0.0)
        self._roll_label.set_full_text("MIDI 预览 · 暂无 MIDI 数据")
        self._panel.set_result(None)

    def _on_files_changed(self) -> None:
        self._rebuild_panel()
        self._update_import_button()

    def _on_file_changed(self, index: int) -> None:
        if index == self._active_index:
            item = self._active_item()
            self._panel.set_stems(item.stems if item else [])
            # 重建音轨行会丢弃按钮的播放态；单轨独播中勾选复选框也会走这里，
            # 必须按当前播放源把 ▶ / ⏸ 恢复回来（规则 3：勾选不中途切轨）。
            self._sync_row_play_buttons()
            # 只有当「界面上显示的结果」已经不是这首歌选中的结果时才重载，
            # 避免每次音量 / 勾选变化都把播放位置重置到 0。
            selected = self._selected_result(index)
            shown = self._roll_result_id if self._roll_index == index else None
            if (selected.result_id if selected else None) != shown:
                self._load_song_preview(index)
            else:
                self._panel.set_result(selected)
            self._update_stem_statuses(index)
            self._apply_cached_waveforms(index)
            self._update_file_bar()
            self._update_timeline_total()
            self._update_status()
            self._transport.set_play_ready(True)
        elif index in self._task_index.values():
            self._update_status()

    def _update_file_bar(self) -> None:
        item = self._active_item()
        if item is None:
            self._file_name.set_full_text("未加载音频")
            self._result_info.set_full_text("")
            self._result_box.blockSignals(True)
            self._result_box.clear()
            self._result_box.addItem("（暂无 MIDI 结果）", "")
            self._result_box.blockSignals(False)
            self._result_box.setVisible(False)
            self._btn_export.setVisible(False)
            self._btn_export.setEnabled(False)
            self._bpm.set_value(None)
            return
        self._file_name.set_full_text(item.name)
        has_results = bool(item.results)
        # 无结果时隐藏结果下拉框与导出按钮，避免右上角出现悬空控件
        self._result_box.setVisible(has_results)
        self._btn_export.setVisible(has_results)
        self._result_box.blockSignals(True)
        self._result_box.clear()
        if not item.results:
            self._result_box.addItem("（暂无 MIDI 结果）", "")
        else:
            for result in item.results:
                label = self._result_label(item, result)
                tooltip = self._result_tooltip(item, result)
                self._result_box.addItem(label, result.result_id)
                # 条目文本会被下拉框宽度截断，完整内容放到 tooltip
                self._result_box.setItemData(
                    self._result_box.count() - 1, tooltip, Qt.ItemDataRole.ToolTipRole
                )
            for i in range(self._result_box.count()):
                if self._result_box.itemData(i) == item.selected_result_id:
                    self._result_box.setCurrentIndex(i)
                    break
        self._result_box.blockSignals(False)
        self._fit_result_box_width()
        self._update_bpm_boxes(item)
        result = self._selected_result(self._active_index)
        if result is None:
            self._result_info.set_full_text("")
            self._btn_export.setEnabled(False)
            return
        source = (
            "原曲"
            if result.source == "original"
            else f"分离：{STEM_DISPLAY.get(result.source, result.source)}"
        )
        variant = "原始模型输出" if result.is_raw else "后处理"
        stats = self._result_summary(result.project)
        self._result_info.set_full_text(
            f"{engine_label(result.engine)} · {source} · {variant} · "
            f"{stats['notes']} 音符 · 音高 {stats['pitch_min']}-{stats['pitch_max']} · "
            f"{stats['duration_s']:.2f}s"
        )
        self._btn_export.setEnabled(True)

    # ------------------------------------------------------------------
    # BPM
    # ------------------------------------------------------------------
    def _update_bpm_boxes(self, item: ImportedFile | None) -> None:
        """单个 BPM 控件：显示当前 MIDI 工程速度（节拍网格与导出用）。"""
        if item is None:
            self._bpm.set_value(None)
            return
        result = self._selected_result(self._active_index)
        if result is None:
            self._bpm.set_value(None)
            return
        tempo = item.tempo_override if item.tempo_override is not None else result.project.tempo
        self._bpm.set_value(float(tempo))

    def _on_bpm_edited(self, value: float) -> None:
        """用户手动设置 BPM：写入 tempo_override，影响节拍网格与导出 tick 换算。"""
        item = self._active_item()
        if item is None:
            return
        result = self._selected_result(self._active_index)
        if result is None:
            return
        item.tempo_override = float(value)
        self._roll.set_bpm(float(value))
        self._state.file_changed.emit(self._active_index)
        self._panel.set_status(f"BPM 已设为 {value:.0f}", "muted")

    def _update_timeline_total(self) -> None:
        item = self._active_item()
        original_duration = float(item.info.duration or 0.0) if item and item.info else 0.0
        tl = max(original_duration, self._roll_total)
        self._tl_total = tl
        self._wave.set_duration(original_duration)
        self._wave.set_time_total(tl)
        self._roll.set_time_total(tl)
        self._wave_view_key = None
        self._sync_wave_view()

    def _sync_wave_view(self) -> None:
        """让原曲波形与钢琴卷帘共用同一时间窗口（缩放 / 滚动同步）。"""
        canvas = self._roll._canvas
        total = canvas.total_seconds()
        width = canvas.width()
        zoom = canvas.zoom()
        if total <= 0 or width <= 0 or zoom <= 0:
            return
        sec_per_px = total / max(1.0, width - 20.0) / zoom
        start = canvas.visible_start()
        key = (round(start, 4), round(sec_per_px, 6))
        if key == self._wave_view_key:
            return
        self._wave_view_key = key
        self._wave.set_view(start, sec_per_px)

    def _result_summary(self, project: MidiProject) -> dict:
        if (
            self._summary_cache is not None
            and self._summary_cache[0] is project
            and self._summary_cache[1] == project.note_count
        ):
            return self._summary_cache[2]
        summary = note_summary(project)
        self._summary_cache = (project, project.note_count, summary)
        return summary

    @staticmethod
    def _set_label_if_changed(label: QLabel, text: str) -> None:
        if label.text() != text:
            label.setText(text)

    def _update_task_status_labels(self) -> None:
        """轻量刷新任务进度与状态两项文案（供高频 task_updated 热路径使用）。"""
        task = self._active_task(self._active_index)
        if task is None:
            self._set_label_if_changed(self._st_progress, "进度 —")
            self._set_label_if_changed(self._st_task, "状态 空闲")
        else:
            pct = "" if task.progress < 0 else f"{int(task.progress * 100)}%"
            self._set_label_if_changed(self._st_progress, f"进度 {pct or '—'}")
            self._set_label_if_changed(self._st_task, f"状态 {task.state.value}")

    def _update_status(self) -> None:
        item = self._active_item()
        result = self._selected_result(self._active_index) if item is not None else None
        if item is None:
            self._set_label_if_changed(self._st_instruments, "乐器 0")
            self._set_label_if_changed(self._st_notes, "音符 0")
            self._set_label_if_changed(self._st_model, "模型 —")
            self._set_label_if_changed(self._st_range, "音域 —")
            self._set_label_if_changed(self._st_duration, "时长 0.00s")
        else:
            self._set_label_if_changed(
                self._st_instruments,
                f"乐器 {result.project.track_count if result else 0}",
            )
            self._set_label_if_changed(
                self._st_notes,
                f"音符 {result.project.note_count if result else 0}",
            )
            self._set_label_if_changed(
                self._st_model, f"模型 {engine_label(item.selected_engine)}"
            )
            if result is not None:
                stats = self._result_summary(result.project)
                self._set_label_if_changed(
                    self._st_range,
                    f"音域 {stats['pitch_min']}-{stats['pitch_max']}",
                )
            else:
                self._set_label_if_changed(self._st_range, "音域 —")
            self._set_label_if_changed(
                self._st_duration,
                f"时长 {item.info.duration:.2f}s" if item.info else "时长 0.00s",
            )
        self._update_task_status_labels()

    def _active_task(self, index: int):
        for tid, idx in self._task_index.items():
            if idx != index:
                continue
            task = self._tm.get(tid)
            if task is not None:
                return task
        return None

    # ------------------------------------------------------------------
    # 波形
    # ------------------------------------------------------------------
    def _on_waveform_ready(self, path: str, peaks) -> None:
        """按路径把峰值贴回原曲时间轴或对应音轨波形（各自独立，不串台）。"""
        target = self._norm_path(path)
        for index, item in enumerate(self._state.files):
            if self._norm_path(item.path) == target or any(
                self._norm_path(stem.path) == target for stem in item.stems
            ):
                self._apply_cached_waveforms(index)
                return

    # ------------------------------------------------------------------
    # 大波形目标：跟随当前播放目标（原曲 / 单条音轨 / 多轨混合）
    # ------------------------------------------------------------------
    def _wave_spec(self, index: int) -> tuple[tuple[str, ...], list[tuple[str, float]]]:
        """当前大波形应该显示什么。

        返回 ``(spec_key, [(路径, 权重), ...])``。spec_key 用于去重，
        权重用于把多条音轨的峰值包络合成一条「混音波形」。
        """
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return ("empty",), []
        playing_here = self._playing_index == index and bool(self._playing_sources)
        if playing_here:
            # 分轨试听时主波形保持「波形：原曲」，不切换成该分轨的波形。
            if self._play_mode == "stem":
                return ("original",), [(str(item.path), 1.0)]
            parts: list[tuple[str, float]] = []
            keys: list[str] = []
            for source in self._playing_sources:
                weight = float(getattr(source, "volume", 1.0) or 0.0)
                if getattr(source, "muted", False):
                    weight = 0.0
                parts.append((str(source.path), weight))
                keys.append(f"{source.role}:{source.key or '-'}")
            return ("play", *keys), parts
        # 未播放：默认显示原曲；若已勾选分离音轨则显示勾选音轨的混合
        selected = [s for s in item.stems if s.key in item.selected_stems]
        if selected:
            parts = []
            for stem in selected:
                state = self._panel.stem_state(stem.key, index)
                weight = 0.0 if state["muted"] else float(state["volume"])
                parts.append((str(stem.path), weight))
            return ("sel", *[s.key for s in selected]), parts
        return ("original",), [(str(item.path), 1.0)]

    @staticmethod
    def _combine_peaks(items: list[tuple[np.ndarray, float]]) -> np.ndarray:
        """把多条峰值包络按权重相加成一条混音波形。"""
        if not items:
            return np.zeros((0, 2), dtype=np.float32)
        base = None
        acc = None
        for peaks, weight in items:
            if peaks is None or len(peaks) == 0:
                continue
            if base is None:
                base = np.zeros((len(peaks), 2), dtype=np.float32)
                acc = np.zeros((len(peaks), 2), dtype=np.float32)
            if len(peaks) != len(base):
                # 不同长度的包络按索引比例重采样，保证能叠加
                idx = (np.arange(len(base)) * (len(peaks) / len(base))).astype(np.int64)
                idx = np.clip(idx, 0, len(peaks) - 1)
                peaks = peaks[idx]
            acc += peaks * float(weight)
        if acc is None:
            return np.zeros((0, 2), dtype=np.float32)
        peak = float(np.abs(acc).max())
        if peak > 1.0:
            acc = acc / peak
        return acc.astype(np.float32)

    def _apply_cached_waveforms(self, index: int) -> None:
        """把已算好的峰值贴回界面；没算过的提交后台计算。

        大波形不再是「永远原曲」：按当前播放目标取对应峰值，
        多音轨时用权重叠加成混音波形，并在标题上标明当前目标。
        """
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return
        if index != self._active_index:
            # 非当前歌曲只负责预热缓存，不动界面
            self._wave_loader.load(item.path)
            for stem in item.stems:
                self._wave_loader.load(stem.path)
            return

        spec, parts = self._wave_spec(index)
        self._wave_target = spec
        ready: list[tuple[np.ndarray, float]] = []
        pending = False
        for path, weight in parts:
            cached = self._wave_loader.cached(path)
            if cached is None:
                self._wave_loader.load(path)
                pending = True
            else:
                ready.append((cached, weight))
        if ready:
            sig = (spec, tuple((id(p), round(float(w), 4)) for p, w in ready))
            if sig != self._last_wave_peaks_sig or self._wave.peaks() is None:
                self._last_wave_peaks_sig = sig
                if len(ready) == 1 and abs(float(ready[0][1]) - 1.0) < 1e-6:
                    self._wave.set_peaks(ready[0][0])
                else:
                    self._wave.set_peaks(self._combine_peaks(ready))
        elif not pending:
            self._last_wave_peaks_sig = None
            self._wave.clear()
        self._update_wave_target_label(item, spec, pending)

        for stem in item.stems:
            p = self._wave_loader.cached(stem.path)
            if p is not None:
                self._panel.set_stem_waveform(stem.key, p)
            else:
                self._wave_loader.load(stem.path)

    @property
    def _dead(self) -> bool:
        return not self._alive[0]

    def _on_destroyed(self, *_args) -> None:
        self._alive[0] = False

    def _update_wave_target_label(
        self, item: ImportedFile, spec: tuple[str, ...], pending: bool
    ) -> None:
        kind = spec[0] if spec else ""
        if kind == "play" or kind == "sel":
            names: list[str] = []
            for entry in spec[1:]:
                if kind == "sel":
                    # 未播放时勾选的音轨，spec 里直接是 stem key
                    names.append(STEM_DISPLAY.get(str(entry), str(entry) or "音轨"))
                    continue
                # 播放中：spec 项形如 "role:key"，role 决定显示名
                role, _, key = str(entry).partition(":")
                if role == "original":
                    names.append("原曲")
                elif role == "midi":
                    names.append("MIDI")
                elif role == "stem":
                    names.append(STEM_DISPLAY.get(key, key or "音轨"))
                else:
                    names.append(key or role or "—")
            if not names:
                names = ["原曲"]
            if len(names) == 1:
                body = names[0]
            else:
                body = f"混合（{' + '.join(names)}）"
            # 播放中明确写出「正在播放：X」，避免用户把「选择音轨」和
            # 「播放原曲」混为一谈。
            text = f"正在播放：{body}" if kind == "play" else f"波形：{body}"
        elif kind == "original":
            text = "波形：原曲"
        else:
            text = "波形：—"
        if pending:
            text += " · 计算中"
        self._wave_target_label.set_full_text(text)

    def _update_stem_statuses(self, index: int) -> None:
        """每条音轨的转写状态：未转写 / 转写中 / N 音符。

        状态来自**该歌曲自己的** ``transcription_states`` 与任务元数据，
        不看全局 UI 变量，切歌不会串台。
        """
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None or not item.stems:
            return
        running = self._active_transcribe_sources(index)
        for stem in item.stems:
            if stem.key in running:
                self._panel.set_stem_status(stem.key, "转写中…", running=True)
                continue
            done = [r for r in item.results if r.source == stem.key]
            if done:
                self._panel.set_stem_status(stem.key, f"{done[-1].final_note_count} 音符")
            elif item.transcription_states.get(stem.key) == SEP_FAILED:
                self._panel.set_stem_status(stem.key, "转写失败")
            else:
                self._panel.set_stem_status(stem.key, "未转写")

    def _active_transcribe_sources(self, index: int) -> set[str]:
        """当前正在为该文件运行的转写任务所选的源。"""
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return set()
        sources: set[str] = set()
        for tid in list(self._task_index):
            if self._task_items.get(tid) is not item:
                continue
            task = self._tm.get(tid)
            if not (task and task.kind == "transcribe" and task.is_active):
                continue
            source = task.meta.get("source") or item.selected_source
            if source:
                sources.add(str(source))
        return sources

    # ------------------------------------------------------------------
    # 选择变化
    # ------------------------------------------------------------------
    def _on_source_changed(self, index: int, key: str) -> None:
        if 0 <= index < len(self._state.files):
            self._state.files[index].selected_source = key
            self._state.file_changed.emit(index)
            self._sync_transcribe_ui()
            self._update_stem_statuses(index)

    def _on_transport_engine(self, engine: str) -> None:
        item = self._active_item()
        if item is None:
            return
        item.selected_engine = engine
        self._state.file_changed.emit(self._active_index)
        self._update_status()

    def _on_result_box_index(self, idx: int) -> None:
        result_id = self._result_box.itemData(idx) or ""
        if not (0 <= self._active_index < len(self._state.files)):
            return
        item = self._state.files[self._active_index]
        item.selected_result_id = result_id
        if (
            self._play_mode in ("midi", "mix")
            and self._playing_index == self._active_index
            and self._playing_result_id != result_id
        ):
            self._stop_playback()
        if not result_id:
            self._clear_preview()
            self._update_timeline_total()
            self._update_status()
            return
        result = self._find_result(self._active_index, result_id)
        if result is not None:
            self._apply_result(item, result)

    # ------------------------------------------------------------------
    # 任务提交（唯一性 + 确认 + 失败恢复）
    # ------------------------------------------------------------------
    @staticmethod
    def _separate_key(item: ImportedFile) -> str:
        return f"{item.song_id}:separation"

    @staticmethod
    def _transcribe_key(item: ImportedFile, source: str) -> str:
        return f"{item.song_id}:transcription:{source}"

    def _confirm(self, title: str, text: str, ok_text: str = "继续") -> bool:
        """同步确认框（用户在场，需要真实回答）。

        offscreen / 无交互环境下（``QT_QPA_PLATFORM=offscreen`` 或测试模式）
        无法点击按钮，直接按「取消」处理，避免自动化流程被模态框挂住；
        真正的重复提交保护由任务层的 ``TaskConflict`` 兜底。

        自动化测试可通过 ``set_confirm_hook`` 注入回答，从而覆盖「确认后
        重新分离 / 重新转写」这条正向路径（否则永远只能测到取消分支）。
        """
        if self._confirm_hook is not None:
            return bool(self._confirm_hook(title, text, ok_text))
        if os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal"):
            return False
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(title)
        box.setText(text)
        yes = box.addButton(ok_text, QMessageBox.ButtonRole.AcceptRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is yes

    def set_confirm_hook(self, hook) -> None:
        """注入确认框回答（测试用）：``hook(title, text, ok_text) -> bool``。"""
        self._confirm_hook = hook

    def _confirm_operation_start(self) -> bool:
        """每次开始转换/分离前的卡顿提醒。

        刻意**不**做「不再提示」复选框、也不记会话状态：需求要求每次点击都稳定
        弹出，让用户对短暂卡顿有预期。测试通过 ``_confirm_hook`` 注入，不会被
        模态框卡住。
        """
        return self._confirm(
            OPERATION_CONFIRM_TITLE, OPERATION_CONFIRM_TEXT, "确定"
        )

    def _reject_duplicate(self, existing_id: str, what: str) -> None:
        task = self._tm.get(existing_id)
        label = task.label if task is not None else existing_id
        # 明确指出「哪首歌正在占用资源」，用户才知道该等谁
        text = f"当前已有歌曲正在{what}（{label}），请等待当前任务完成后再试。"
        self._panel.set_status(text, "warning")
        self._toast(f"{what}任务进行中", f"{text}\n\n进行中的任务：{label}（{existing_id}）")

    def _on_settings_changed(self) -> None:
        self._panel.set_separation_model(self._separation_model_key())

    def _on_panel_separation_model_changed(self, model_key: str) -> None:
        valid = {k for k, *_ in SEPARATION_MODELS}
        chosen = model_key if model_key in valid else "demucs"
        try:
            set_default_separation_model(chosen)
        except OSError:
            log.debug("工作台持久化分离模型失败", exc_info=True)
        if self._state.settings.separation_model != chosen:
            self._state.update_settings(separation_model=chosen)
        else:
            self._panel.set_separation_model(chosen)
        label = self._model_display_name(chosen)
        if find_model_weight(chosen) is not None:
            self._panel.set_status(f"已切换分离模型：{label}", "muted")
        else:
            self._panel.set_status(
                f"已切换分离模型：{label}（未下载，点「分离音轨」时可一键下载）",
                "warning",
            )

    def _separation_model_key(self) -> str:
        raw = str(self._state.settings.separation_model or "demucs_6s")
        valid = {k for k, *_ in SEPARATION_MODELS}
        return raw if raw in valid else "demucs_6s"

    @staticmethod
    def _model_display_name(key: str) -> str:
        for k, label, _model_name, _tier in SEPARATION_MODELS:
            if k == key:
                return label
        return dict(available_transcribers()).get(key, key)

    def _vram_tight_suffix(self, model_key: str) -> str:
        """若模型推荐档位高于当前显卡，返回温和提示后缀（绝不硬拦截）。"""
        min_tier = MODEL_MIN_TIER.get(model_key, "cpu")
        try:
            info = recommend_vram_tier(self._state.settings.device)
        except Exception:  # noqa: BLE001
            return ""
        if info["device"] == "cuda" and not model_fits_tier(min_tier, info["tier"]):
            want = VRAM_TIER_LABELS.get(min_tier, min_tier)
            return f"（当前显存低于推荐 {want}，显存不足将自动切 CPU）"
        return ""

    def _require_model(self, key: str) -> bool:
        """模型未下载时弹出确认框询问是否立即下载；点「确定」直接开始下载，点「取消」不下载。"""
        if find_model_weight(key) is not None:
            return True
        rel = MODEL_WEIGHT_RELATIVE.get(key)
        target = model_root_dir() / rel if rel else model_root_dir()
        label = self._model_display_name(key)

        if self._tm.find_active(f"model:{key}") is not None:
            self._toast(
                "模型正在下载中",
                f"「{label}」正在下载中，请等待完成后再试。\n"
                "可在左侧「模型」页面查看下载进度。",
            )
            self._panel.set_status(f"模型「{label}」正在下载中，请稍候", "muted")
            return False

        title = "模型尚未下载"
        text = (
            f"未检测到已下载的「{label}」模型，是否立即开始下载？\n\n"
            f"下载位置：{target}"
        )
        try:
            partial = model_partial_bytes(key)
        except OSError:
            partial = 0
        if partial > 0:
            title = "模型未下载完整"
            text = (
                f"「{label}」上次下载中途断开，目前只下载了 "
                f"{partial / 1048576:.0f} MB，文件不完整无法使用。\n"
                "是否立即继续下载？会从断点接着补齐，不必从头重下。\n\n"
                f"下载位置：{target}"
            )
        self._panel.set_status(f"模型「{label}」未下载，等待确认下载", "warning")

        if self._confirm_hook is not None:
            if bool(self._confirm_hook(title, text, "确定")):
                self._request_model_download(key)
            else:
                self._panel.set_status(f"已取消下载「{label}」", "muted")
            return False

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(title)
        box.setText(text)
        yes = box.addButton("确定", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(yes)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def _on_clicked(btn, k=key, ok_btn=yes, lbl=label) -> None:
            if btn is ok_btn:
                self._request_model_download(k)
            else:
                self._panel.set_status(f"已取消下载「{lbl}」", "muted")

        box.buttonClicked.connect(_on_clicked)
        box.open()
        return False

    def _request_model_download(self, key: str) -> None:
        label = self._model_display_name(key)
        self._panel.set_status(f"已开始下载模型「{label}」", "muted")
        self.modelDownloadRequested.emit(key)

    def _start_transcribe(self, index: int) -> None:
        if not (0 <= index < len(self._state.files)):
            return
        item = self._state.files[index]

        # 0) 必须先分轨再转写钢琴 MIDI（不支持原曲直转）
        if not item.stems:
            if item.is_separating or self._tm.find_active(self._separate_key(item)) is not None:
                self._panel.set_status("音轨正在分离中，请等待分离完成后再开始转写", "muted")
                self._toast("音轨分离进行中", "当前音频正在分离音轨，请等待完成后再开始转写钢琴 MIDI。")
                return
            if self._confirm(
                "请先分离音轨",
                "转写钢琴 MIDI 前需要先分离音轨。\n\n"
                "6 轨模式支持转写「钢琴」或「钢琴+其他（防漏音）」，4 轨模式支持转写「其他」轨。\n\n"
                "是否立即开始分离音轨？",
                "立即分离音轨",
            ):
                self._start_separate(index)
            else:
                self._panel.set_status("请先点击「分离音轨」，完成后再开始转写", "muted")
            return

        allowed = allowed_transcribe_sources(item.stems)
        source = item.selected_source or ""
        if source in ("", "original"):
            source = recommended_transcribe_source(item.stems)
            item.selected_source = source
            self._panel._rebuild_source_box()
            self._state.file_changed.emit(index)
        if not source or source not in allowed:
            self._toast(
                "不支持该音轨转写",
                "钢琴转写仅支持 6 轨分离的「钢琴」「钢琴+其他（防漏音）」，或 4 轨分离的「其他」音轨。",
            )
            self._panel.set_status("请选择允许的钢琴相关分离音轨后再转写", "muted")
            return

        engine = item.selected_engine
        engines = [k for k, _ in available_transcribers()]
        if engine not in engines:
            self._toast("转写模型不可用", f"未知引擎：{engine}")
            return
        if not self._require_model(engine):
            return

        key = self._transcribe_key(item, source)

        # 1) 同一歌曲 + 同一音轨已有结果 → 需要用户确认才重新转写
        existing = [r for r in item.results if r.source == source]
        if existing:
            source_label = f"分离：{STEM_DISPLAY.get(source, source)}"
            if not self._confirm(
                "已有转写结果",
                f"「{source_label}」已经完成转写（{len(existing)} 个结果）。\n是否重新转写？",
                "重新转写",
            ):
                self._panel.set_status("已取消重新转写，保留原有结果", "muted")
                return

        # 2) 每次提交前必弹卡顿提醒（确定才执行，取消直接返回）
        if not self._confirm_operation_start():
            self._panel.set_status("已取消转写", "muted")
            return
        index = self._state.index_of(item)
        if index < 0:
            return

        # 3) 提交：任务层原子检查，重复提交直接抛 TaskConflict
        try:
            task = self._tm.submit(
                "transcribe",
                f"转写：{item.name}",
                self._make_transcribe_task(item, engine, source),
                key=key,
                meta={"song_id": item.song_id, "source": source},
            )
        except TaskConflict as conflict:
            self._reject_duplicate(conflict.existing_id, "转写")
            return
        self._task_index[task.id] = index
        self._task_items[task.id] = item
        item.transcription_states[source] = SEP_RUNNING
        item.transcription_task_ids[source] = task.id
        suffix = self._vram_tight_suffix(engine)
        self._panel.set_status(
            f"已提交：{engine_label(engine)}{suffix}",
            "warning" if suffix else "muted",
        )
        self._update_stem_statuses(index)
        if index == self._active_index:
            # 点击后立刻进入禁用 / 加载态，防连点（真正的去重由 TaskManager 兜底）
            self._sync_transcribe_ui()
        self._update_status()

    def _start_stem_transcribe(self, index: int, key: str) -> None:
        """单独转写某一条允许的钢琴相关分离音轨。"""
        if not (0 <= index < len(self._state.files)):
            return
        item = self._state.files[index]
        allowed = allowed_transcribe_sources(item.stems)
        if key not in allowed:
            self._panel.set_status(
                "钢琴转写仅支持 6 轨「钢琴 / 钢琴+其他」或 4 轨「其他」音轨", "muted"
            )
            return
        item.selected_source = key
        self._state.file_changed.emit(index)
        self._start_transcribe(index)

    def _start_separate(self, index: int) -> None:
        if not (0 <= index < len(self._state.files)):
            return
        item = self._state.files[index]
        sep_model = self._separation_model_key()
        if not self._require_model(sep_model):
            return
        key = self._separate_key(item)

        # 情况 C：已有分离任务在跑（本曲或其它曲）→ 提示等待，不建新任务
        active = self._tm.find_active(key)
        if active is None:
            for task in self._tm.tasks():
                if task.kind == "separate" and task.is_active:
                    active = task
                    break
        if active is not None:
            self._reject_duplicate(active.id, "分离")
            return

        # 情况 B：本曲已经分离完成 → 确认后才重新分离
        if item.stems or item.separation_state == SEP_DONE:
            if not self._confirm(
                "已有分离结果",
                "当前音频已经完成音轨分离，是否重新分离？",
                "重新分离",
            ):
                self._panel.set_status("已取消重新分离，保留原有音轨", "muted")
                return

        # 每次提交前必弹卡顿提醒（确定才执行，取消直接返回）
        if not self._confirm_operation_start():
            self._panel.set_status("已取消分离", "muted")
            return
        index = self._state.index_of(item)
        if index < 0:
            return

        # 若播放器正持有该歌曲旧分轨的文件句柄（播放中、暂停态或播完停在末尾），
        # 先释放句柄，避免 Windows 上重新分离覆盖同名 WAV 时触发 [WinError 5]。
        stem_dir = self._stem_dir(item)
        for stem_obj in list(item.stems):
            if self._path_under(stem_obj.path, stem_dir):
                self._wave_loader.forget(stem_obj.path)
        if self._player is not None and self._player.has_media:
            holding_stems = any(
                self._path_under(s.path, stem_dir)
                for s in self._player.sources
            )
            if holding_stems or (
                self._play_mode == "stem" and self._playing_index == index
            ):
                self._stop_playback()
                self._release_active_media()
                self._player.release_handles_under(stem_dir)

        # 情况 A：正常提交
        try:
            task = self._tm.submit(
                "separate",
                f"分离：{item.name}",
                self._make_separate_task(item),
                key=key,
                meta={"song_id": item.song_id, "sep_model": sep_model},
            )
        except TaskConflict as conflict:
            self._reject_duplicate(conflict.existing_id, "分离")
            return
        self._task_index[task.id] = index
        self._task_items[task.id] = item
        item.separation_state = SEP_RUNNING
        item.separation_task_id = task.id
        suffix = self._vram_tight_suffix(sep_model)
        if suffix:
            self._panel.set_status(
                f"已提交分离：{self._model_display_name(sep_model)}{suffix}",
                "warning",
            )
        self._sync_separation_ui()
        self._update_status()

    def _separate_all(self) -> None:
        """批量分离：跳过已完成与正在运行的歌曲，只提交尚未分离的。"""
        if not self._state.files:
            return
        pending = [
            i for i, item in enumerate(self._state.files)
            if not item.stems and not item.is_separating
        ]
        if not pending:
            self._panel.set_status("所有歌曲都已分离完成", "muted")
            return
        if not self._require_model(self._separation_model_key()):
            return
        if len(pending) < len(self._state.files):
            if not self._confirm(
                "批量分离",
                f"有 {len(pending)} 首尚未分离，将逐首提交；"
                f"已分离的 {len(self._state.files) - len(pending)} 首会跳过。是否继续？",
                "开始分离",
            ):
                return
        for i in pending:
            self._start_separate(i)

    def _sync_separation_ui(self) -> None:
        """按**当前选中歌曲**的状态刷新分离按钮（不继承别的歌）。"""
        item = self._active_item()
        separating = bool(item is not None and item.is_separating)
        has_result = bool(item is not None and (item.stems or item.separation_state == SEP_DONE))
        self._panel.set_separating(separating, has_result)

    def _sync_transcribe_ui(self) -> None:
        """按当前歌曲自己的任务状态刷新转写按钮（禁用态由状态机决定）。"""
        index = self._active_index
        item = self._active_item()
        if item is None:
            self._panel.set_transcribing(False)
            return
        running = self._active_transcribe_sources(index)
        task = self._active_task(index)
        if task is not None and task.kind == "transcribe" and task.is_active:
            pct = "" if task.progress < 0 else f" · {int(task.progress * 100)}%"
            self._panel.set_transcribing(
                True, f"正在转写 {item.name}{pct}（可到任务页取消）"
            )
            return
        self._panel.set_transcribing(bool(running))

    # ------------------------------------------------------------------
    # MIDI 渲染（QProcess 独立子进程，主线程保持响应）
    # ------------------------------------------------------------------
    def _render_params(self, target_peak: float = 0.95) -> dict:
        return {
            "soundfont": str(self._soundfont()),
            "sample_rate": DEFAULT_RENDER_SAMPLE_RATE,
            "tail_seconds": DEFAULT_RENDER_TAIL_SECONDS,
            "target_peak": float(target_peak),
        }

    def _render_preview(
        self,
        midi_path: str | pathlib.Path,
        out_path: str | pathlib.Path,
        ctx,
        base: float,
        span: float,
        target_peak: float = 0.95,
    ) -> pathlib.Path:
        """经子进程渲染单个 MIDI；取消时 ``wait`` 直接杀子进程并抛 TaskCancelled。"""
        ticket = self._render_bridge.submit(
            "render",
            {
                **self._render_params(target_peak),
                "midi": str(midi_path),
                "out": str(out_path),
            },
        )
        ticket.progress_cb = lambda f, s: ctx.update_progress(base + span * f, s)
        try:
            ticket.wait(cancel_cb=ctx.is_cancelled)
        except TaskCancelled:
            # 任务取消时立即杀掉渲染子进程，绝不让它继续在后台跑到结束。
            self._render_bridge.cancel(ticket)
            raise
        return pathlib.Path(out_path)

    def _render_tracks(
        self,
        project: MidiProject,
        track_dir: str | pathlib.Path,
        ctx,
        base: float,
        span: float,
    ) -> list[pathlib.Path]:
        """分轨批量渲染（单次子进程调用，减少进程创建开销）。"""
        track_dir = pathlib.Path(track_dir)
        track_dir.mkdir(parents=True, exist_ok=True)
        entries: list[dict] = []
        temp_mids: list[pathlib.Path] = []
        try:
            for i, track in enumerate(project.tracks):
                sub = MidiProject(
                    tracks=[track],
                    tempo=project.tempo,
                    ticks_per_beat=project.ticks_per_beat,
                    name=project.name,
                )
                tmp_mid = track_dir / f"_track_{i:02d}.mid"
                export_midi(sub, tmp_mid)
                temp_mids.append(tmp_mid)
                entries.append(
                    {
                        "midi": str(tmp_mid),
                        "out": str(track_dir / f"track_{i:02d}.wav"),
                        "target_peak": 0.75,
                    }
                )
            ticket = self._render_bridge.submit(
                "batch", {**self._render_params(0.75), "entries": entries}
            )
            ticket.progress_cb = lambda f, s: ctx.update_progress(
                base + span * f, s
            )
            try:
                ticket.wait(cancel_cb=ctx.is_cancelled)
            except TaskCancelled:
                self._render_bridge.cancel(ticket)
                raise
            return [pathlib.Path(entry["out"]) for entry in entries]
        finally:
            for path in temp_mids:
                try:
                    path.unlink()
                except OSError:
                    pass

    def stop_render_jobs(self) -> None:
        """切换版本 / 重新转写 / 切歌 / 关闭软件时立即回收渲染子进程。"""
        self._render_bridge.kill_all()

    # ------------------------------------------------------------------
    def _make_separate_task(self, item: ImportedFile, sep_model: str | None = None):
        """捕获 ``item`` 而不是 ``index``：任务运行期间工作台顺序可能变化。"""
        model_key = sep_model or self._separation_model_key()

        def _task(ctx: TaskContext):
            out_dir = self._stem_dir(item)
            device = self._resolve_device()

            def _release_before_write() -> None:
                # 兜底：若分离耗时期间用户又试听了旧分轨，写出前立即释放文件句柄
                if self._player is not None:
                    self._player.release_handles_under(out_dir)
                self._wave_loader.wait_for_all(1500)

            stems = separate_audio(
                item.path,
                out_dir,
                model_key=model_key,
                device=device,
                progress_cb=lambda f, s: ctx.update_progress(f, s),
                cancel_cb=ctx.is_cancelled,
                before_write=_release_before_write,
            )
            # 切换不同轨数模型（如 6 轨 → 2 轨）成功后清理多余旧音轨 wav
            keep_names = {s.path.name for s in stems}
            for old_wav in out_dir.glob("*.wav"):
                if old_wav.name not in keep_names:
                    try:
                        old_wav.unlink(missing_ok=True)
                    except OSError:
                        pass
            item.stems = stems
            ctx.set_message(f"已生成 {len(stems)} 条音轨")
            return {"stems": stems, "sep_model": model_key}

        return _task

    def _make_transcribe_task(self, item: ImportedFile, engine: str, source: str):
        """转写任务闭包。

        捕获 ``item`` 而非 ``index``：任务排队/运行期间用户可能增删文件，
        用 index 会读到别的文件、串台甚至越界。
        ``source`` 为提交时固化的音源，避免运行期切换 ``_source_box`` 漂移。
        """
        sep_model = self._separation_model_key()

        def _task(ctx: TaskContext):
            device = self._resolve_device()
            task_id = getattr(getattr(ctx, "task", None), "id", "") or "task"

            # 1) 需要分离但未分离 → 先分离
            if source != "original" and not item.stems:
                ctx.set_stage("分离音轨")
                out_dir = self._stem_dir(item)

                def _release_before_write() -> None:
                    if self._player is not None:
                        self._player.release_handles_under(out_dir)
                    self._wave_loader.wait_for_all(1500)

                stems = separate_audio(
                    item.path,
                    out_dir,
                    model_key=sep_model,
                    device=device,
                    progress_cb=lambda f, s: ctx.update_progress(0.02 + 0.26 * f, s),
                    cancel_cb=ctx.is_cancelled,
                    before_write=_release_before_write,
                )
                item.stems = stems
                cur_idx = self._state.index_of(item)
                if cur_idx >= 0:
                    self._state.file_changed.emit(cur_idx)

            src = item.source_path_for(source)
            ctx.set_stage("解码音频")
            # 任务独占工作目录：不落在 CACHE_DIR/OUTPUT_DIR/LOG_DIR 之下，
            # 缓存清理根本扫描不到；再叠加 in_use 登记，双重保证运行中不被删。
            work = task_work_dir(task_id)
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True, exist_ok=True)
            protected: list[str] = [register(work)]
            if source == "piano+other":
                piano_stem = item.stem("piano")
                other_stem = item.stem("other")
                parts = [
                    p.path for p in (piano_stem, other_stem)
                    if p is not None and pathlib.Path(p.path).is_file()
                ]
                if parts:
                    ctx.update_progress(0.29, "合成「钢琴+其他」防漏音音源")
                    src = mix_stems_to_wav(parts, work / "piano_other_mix.wav")
                    protected.append(register(src))
            created_at = time.time()
            ctx.log(
                f"[任务 {task_id}] 原始音频路径：{src} "
                f"（exists={pathlib.Path(src).exists()}）"
            )
            ctx.log(
                f"[任务 {task_id}] 任务工作目录已创建：{work} "
                f"（created_at={created_at:.3f}）"
            )
            try:
                ctx.update_progress(
                    0.30,
                    "解码为 PCM16 WAV" if engine == "transkun" else "解码为 float32 WAV",
                )
                if engine == "transkun":
                    # transkun 的 readAudio 只认 16-bit 语义，必须喂 PCM16
                    wav = decode_wav(src, out_path=work / "input.wav")
                else:
                    # 其它引擎保留完整动态范围，避免 PCM16 量化削弱弱音（P0-10）
                    wav = decode_float_wav(src, out_path=work / "input_f32.wav")
                protected.append(register(wav))
                ctx.log(
                    f"[任务 {task_id}] 解码完成：{wav}（size={wav.stat().st_size} bytes）"
                )
                ctx.check_cancel()

                # 2) 转写
                params = self._state.settings.transcribe_params(device=device)
                transcriber = get_transcriber(engine)
                stem = self._output_dir()
                out_raw = stem / f"{item.display_name}_{engine}_{task_id}_raw.mid"
                protected.append(register(out_raw))

                def _tp(f: float, s: str) -> None:
                    ctx.update_progress(0.30 + 0.50 * f, s)

                raw_project = transcriber.transcribe(
                    wav, out_raw, params, _tp, ctx.is_cancelled
                )

                # 3) 后处理
                ctx.set_stage("后处理")
                ctx.update_progress(0.82, "清理与力度归一")
                project = raw_project
                if self._state.settings.use_postprocess:
                    project = process_project(raw_project, self._state.settings.postprocess)

                # 4) 导出
                ctx.set_stage("导出 MIDI")
                ctx.update_progress(0.85, "写出 MIDI 文件")
                final_midi = stem / f"{item.display_name}_{engine}_{task_id}.mid"
                protected.append(register(final_midi))
                export_midi(project, final_midi)

                # 5) 渲染试听（后处理结果 + 原始模型输出，便于对比）
                #    全部走 QProcess 子进程：主线程不再被合成 / 归一化抢 GIL。
                ctx.set_stage("渲染试听音频")
                wav_out = (
                    stem / f"{item.display_name}_{engine}_{task_id}"
                    f"_preview_{MIDI_RENDER_VERSION}.wav"
                )
                protected.append(register(wav_out))
                self._render_preview(
                    final_midi, wav_out, ctx, 0.86, 0.04, target_peak=0.95
                )

                # 6) 分轨渲染：供左侧 MIDI 乐器面板做独立音量 / 静音 / 独奏
                track_paths: list[str] = []
                if len(project.tracks) > 1:
                    track_dir = (
                        stem / f"{item.display_name}_{engine}_{task_id}"
                        f"_tracks_{MIDI_RENDER_VERSION}"
                    )
                    ctx.set_stage("渲染分轨音频")
                    rendered = self._render_tracks(
                        project, track_dir, ctx, 0.90, 0.05
                    )
                    track_paths = [str(p) for p in rendered]
                    protected.extend(register(p) for p in rendered)

                raw_wav = (
                    stem / f"{item.display_name}_{engine}_{task_id}"
                    f"_raw_preview_{MIDI_RENDER_VERSION}.wav"
                )
                protected.append(register(raw_wav))
                self._render_preview(
                    out_raw, raw_wav, ctx, 0.95, 0.05, target_peak=0.95
                )

                item.projects.append(project)
                item.midi_paths.append(final_midi)
                item.render_paths.append(wav_out)
                return {
                    "project": project,
                    "raw_project": raw_project,
                    "midi": str(final_midi),
                    "wav": str(wav_out),
                    "raw_midi": str(out_raw),
                    "raw_wav": str(raw_wav),
                    "track_paths": track_paths,
                    "engine": engine,
                    "source": source,
                    "task_id": task_id,
                    "raw_note_count": raw_project.note_count,
                    "final_note_count": project.note_count,
                    "removed_count": raw_project.note_count - project.note_count,
                }
            finally:
                finished_at = time.time()
                for key in protected:
                    unregister(key)
                shutil.rmtree(work, ignore_errors=True)
                ctx.log(
                    f"[任务 {task_id}] 任务工作目录已清理：{work} "
                    f"（removed_at={finished_at:.3f}）"
                )

        return _task

    # ------------------------------------------------------------------
    # 任务结果
    # ------------------------------------------------------------------
    def _resolve_task(self, task_id: str) -> tuple[ImportedFile | None, int]:
        """把 task_id 解析成 ``(item, index)``。"""
        item = self._task_items.get(task_id)
        if item is not None:
            if item not in self._state.files:
                return None, -1
            return item, self._state.files.index(item)
        index = self._task_index.get(task_id)
        if index is None or not (0 <= index < len(self._state.files)):
            return None, -1
        return self._state.files[index], index

    def _on_task_added(self, task_id: str) -> None:
        _item, index = self._resolve_task(task_id)
        if index >= 0:
            self._update_status()

    def _on_task_updated(self, task_id: str) -> None:
        item, index = self._resolve_task(task_id)
        if item is None or index < 0:
            return
        task = self._tm.get(task_id)
        if task is None:
            return
        if task.kind == "transcribe":
            running_key = (index, frozenset(self._active_transcribe_sources(index)))
            if running_key != self._last_running_stems:
                self._last_running_stems = running_key
                self._update_stem_statuses(index)
            if index == self._active_index:
                self._sync_transcribe_ui()
        if index != self._active_index:
            # 后台歌曲的进度只进任务页 / 状态栏，不能把「分离中 12/40 段」
            # 写到当前选中歌曲的面板里，否则看起来像当前歌在分离。
            self._update_task_status_labels()
            return
        if task.kind == "separate":
            self._sync_separation_ui()
        if task.state == TaskState.RUNNING:
            text = task.stage or "运行中"
            if task.progress >= 0:
                text = f"{text} {int(task.progress * 100)}%"
            self._panel.set_status(text, "muted")
        elif task.state == TaskState.FAILED:
            self._panel.set_status(task.error, "danger")
        self._update_task_status_labels()

    def _on_task_finished(self, task_id: str) -> None:
        task = self._tm.get(task_id)
        if task is None:
            self._task_index.pop(task_id, None)
            self._task_items.pop(task_id, None)
            return
        item, index = self._resolve_task(task_id)
        if item is None or index < 0:
            # 歌曲已被移除：清理索引并同步刷新当前可见面板状态
            self._task_index.pop(task_id, None)
            self._task_items.pop(task_id, None)
            self._sync_separation_ui()
            self._sync_transcribe_ui()
            self._update_status()
            return
        if task.kind == "transcribe" and task.state == TaskState.DONE:
            result = task.result or {}
            project = result.get("project")
            if project is not None:
                raw_project = result.get("raw_project")
                raw_note_count = int(result.get("raw_note_count", project.note_count))
                final_note_count = int(result.get("final_note_count", project.note_count))
                removed_count = int(result.get("removed_count", raw_note_count - final_note_count))
                created_at = time.time()
                track_paths = [
                    pathlib.Path(p) for p in (result.get("track_paths") or [])
                ]

                # 原始模型输出结果（P0-10：保留 raw，便于与后处理结果对比）
                if raw_project is not None and result.get("raw_midi") and result.get("raw_wav"):
                    item.results.append(TranscriptionResult(
                        task_id=task.id,
                        engine=result.get("engine", item.selected_engine),
                        source=result.get("source", item.selected_source),
                        project=raw_project,
                        midi_path=pathlib.Path(result["raw_midi"]),
                        render_path=pathlib.Path(result["raw_wav"]),
                        variant="raw",
                        raw_note_count=raw_note_count,
                        final_note_count=raw_note_count,
                        removed_count=removed_count,
                        created_at=created_at,
                    ))

                trans_result = TranscriptionResult(
                    task_id=task.id,
                    engine=result.get("engine", item.selected_engine),
                    source=result.get("source", item.selected_source),
                    project=project,
                    midi_path=pathlib.Path(result["midi"]),
                    render_path=pathlib.Path(result["wav"]),
                    variant="final",
                    raw_note_count=raw_note_count,
                    final_note_count=final_note_count,
                    removed_count=removed_count,
                    created_at=created_at,
                    track_render_paths=track_paths,
                )
                item.results.append(trans_result)
                # 结果归属于这首歌（ImportedFile），不是「全局最后一次结果」
                if not item.selected_result_id:
                    item.selected_result_id = trans_result.result_id
                # 只有这首歌正是当前歌曲时才刷新界面：否则后台完成的任务
                # 会把别的歌的音符画到当前卷帘上（串台根因之一）。
                if index == self._active_index:
                    # P0-8：只有当前没有任何预览内容时才自动展示，
                    # 绝不覆盖用户正在试听的其它任务结果。
                    if self._roll._canvas._project is None:
                        self._apply_result(item, trans_result)
                    self._update_file_bar()
                    self._panel.set_result(self._selected_result(index))
                    self._update_status()
            self._state.file_changed.emit(index)
        elif task.kind == "separate" and task.state == TaskState.DONE:
            # 重新分离会覆盖同名音轨 WAV：先让波形缓存失效，
            # 再清掉旧波形，避免残留上一次的波形。
            valid_keys = {stem_obj.key for stem_obj in item.stems}
            item.selected_stems = [k for k in item.selected_stems if k in valid_keys]
            # 分离完成后自动选好最适合扒钢琴的音源：
            # 6 轨纯钢琴或钢琴轨几乎无声 →「钢琴+其他（防漏音）」；
            # 6 轨常规带伴奏曲目 →「钢琴」；4 轨 →「其他」。
            item.selected_source = recommended_transcribe_source(item.stems)
            for stem_obj in item.stems:
                self._wave_loader.forget(stem_obj.path)
            self._last_wave_peaks_sig = None
            if index == self._active_index:
                sep_model = str(
                    (task.meta or {}).get("sep_model") or self._separation_model_key()
                )
                self._panel.set_separation_model(sep_model)
                self._panel.set_stems(list(item.stems))
                self._panel._rebuild_source_box()
                self._apply_cached_waveforms(index)
                # 完整说明已自动换行展示在底部提示区（_stem_note），上方不再放截断的黄色重复提示。
                self._panel.set_status("分离完成", "muted")
            self._state.file_changed.emit(index)
        elif task.state == TaskState.FAILED:
            item.last_error = task.error
        self._release_task(task, item)
        self._update_status()

    def _release_task(self, task, item: ImportedFile) -> None:
        """任务进入终态：恢复按钮与状态，并清理索引（允许重试）。

        关键点：状态写在**任务所属的 item** 上，不是当前选中的歌曲，
        否则切换歌曲后会把「分离中」串到别的歌上（A04 的根因）。
        """
        state = task.state
        source = ""
        if task.kind == "separate":
            item.separation_state = {
                TaskState.DONE: SEP_DONE,
                TaskState.FAILED: SEP_FAILED,
                TaskState.CANCELLED: SEP_CANCELLED,
            }.get(state, SEP_IDLE)
            if item.separation_task_id == task.id:
                item.separation_task_id = None
            if state == TaskState.DONE:
                item.separation_revision += 1
        elif task.kind == "transcribe":
            source = str(task.meta.get("source") or item.selected_source or "original")
            item.transcription_states[source] = {
                TaskState.DONE: SEP_DONE,
                TaskState.FAILED: SEP_FAILED,
                TaskState.CANCELLED: SEP_CANCELLED,
            }.get(state, SEP_IDLE)
            if item.transcription_task_ids.get(source) == task.id:
                item.transcription_task_ids.pop(source, None)
        self._task_index.pop(task.id, None)
        self._task_items.pop(task.id, None)
        self._last_running_stems = None
        index = self._state.index_of(item)
        if index == self._active_index:
            self._sync_separation_ui()
            if task.kind == "transcribe":
                self._update_stem_statuses(index)
                # 终态必须立刻恢复按钮：状态由任务状态机决定，不看按钮文字
                self._sync_transcribe_ui()
            if state == TaskState.FAILED:
                self._panel.set_status(task.error or "任务失败", "danger")
            elif state == TaskState.CANCELLED:
                self._panel.set_status("任务已取消", "warning")

    # ------------------------------------------------------------------
    # 结果与预览
    # ------------------------------------------------------------------
    def _result_labels(self, index: int) -> list[dict]:
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return []
        return [
            {"id": result.result_id, "label": self._result_label(item, result)}
            for result in item.results
        ]

    def _result_label(self, item: ImportedFile, result: TranscriptionResult) -> str:
        """下拉框短文案：隐藏 ``t0006`` 这类内部任务编号，用户只看版本差异。"""
        variant = "原始输出" if result.is_raw else "后处理版"
        note_cnt = result.raw_note_count if result.is_raw else result.final_note_count
        counts = f"{note_cnt} 音符"
        prefix = self._result_prefix(item, result)
        return f"{prefix}{variant}（{counts}）"

    def _result_prefix(
        self, item: ImportedFile, result: TranscriptionResult
    ) -> str:
        """多个模型 / 多个音轨结果时补简短前缀，否则为空。"""
        engines: list[str] = []
        sources: list[str] = []
        for other in item.results:
            engine = engine_label(other.engine)
            if engine not in engines:
                engines.append(engine)
            source = (
                "原曲"
                if other.source == "original"
                else f"分离·{STEM_DISPLAY.get(other.source, other.source)}"
            )
            if source not in sources:
                sources.append(source)
        parts: list[str] = []
        if len(engines) > 1:
            parts.append(engine_label(result.engine))
        if len(sources) > 1:
            parts.append(
                "原曲"
                if result.source == "original"
                else f"分离·{STEM_DISPLAY.get(result.source, result.source)}"
            )
        return f"{' · '.join(parts)} · " if parts else ""

    def _result_tooltip(self, item: ImportedFile, result: TranscriptionResult) -> str:
        """完整任务信息（含内部编号），放 tooltip，不再挤在下拉框里。"""
        source = (
            "原曲"
            if result.source == "original"
            else f"分离：{STEM_DISPLAY.get(result.source, result.source)}"
        )
        variant = "原始模型输出" if result.is_raw else "后处理"
        removed = f"，移除 {result.removed_count}" if result.removed_count else ""
        return (
            f"任务 {result.task_id} · {engine_label(result.engine)} · "
            f"{source} · {variant}\n"
            f"{result.final_note_count} 音符"
            f"（原始 {result.raw_note_count}{removed}）\n"
            f"点击可切换预览 / 对比此版本"
        )

    def _fit_result_box_width(self) -> None:
        """展开后按内容自适应最小宽度，保证条目不被截断。"""
        view = self._result_box.view()
        fm = self._result_box.fontMetrics()
        content_width = 0
        for i in range(self._result_box.count()):
            content_width = max(
                content_width,
                fm.horizontalAdvance(self._result_box.itemText(i)),
            )
        if content_width:
            view.setMinimumWidth(max(self._result_box.width(), content_width + 28))

    def _find_result(self, index: int, result_id: str) -> TranscriptionResult | None:
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return None
        for result in item.results:
            if result.result_id == result_id:
                return result
        return None

    def _selected_result(self, index: int) -> TranscriptionResult | None:
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return None
        if item.selected_result_id:
            return self._find_result(index, item.selected_result_id)
        return item.results[-1] if item.results else None

    def _build_track_paths(self, result: TranscriptionResult) -> dict[str, str]:
        """轨道名 → 渲染音频路径（无分轨音频时回落到整首渲染）。"""
        paths: dict[str, str] = {}
        tracks = result.project.tracks
        for i, track in enumerate(tracks):
            key = track.name or f"track{i}"
            if i < len(result.track_render_paths):
                paths[key] = str(result.track_render_paths[i])
            else:
                paths[key] = str(result.render_path)
        return paths

    def _apply_result(self, item: ImportedFile, result: TranscriptionResult) -> None:
        self._roll_index = self._state.files.index(item) if item in self._state.files else None
        self._roll_result_id = result.result_id
        self._roll.set_project(result.project)
        # 工程 BPM：用户在界面上改过的优先，否则用 MIDI 文件自带 tempo。
        # 只影响网格 / 节拍映射，绝不改动音符的真实时间位置。
        self._roll.set_bpm(
            float(item.tempo_override)
            if item.tempo_override is not None
            else float(result.project.tempo or 120.0)
        )
        self._roll_total = float(result.project.duration or 0.0)
        self._roll.set_position(0.0)
        # 切换试听结果时把**真实播放时钟**也带回起点：否则播放中的
        # positionChanged 会立刻把卷帘指针推回旧位置，界面与声音不同步。
        self._wave.set_playhead_seconds(0.0)
        if (
            self._player.has_media
            and (self._playing_index is None or self._playing_index == self._roll_index)
            and self._play_mode in ("midi", "mix", "none")
        ):
            self.seekAudioRequested.emit(0.0)
        self._track_paths = self._build_track_paths(result)
        source = (
            "原曲"
            if result.source == "original"
            else f"分离：{STEM_DISPLAY.get(result.source, result.source)}"
        )
        variant = "原始" if result.is_raw else "后处理"
        self._roll_label.set_full_text(
            f"MIDI 预览 · {item.name} · {engine_label(result.engine)} · {source} · "
            f"{variant} · {result.project.note_count} 音符 · "
            f"{result.project.duration:.2f}s"
        )
        self._panel.set_result(result)
        self._update_file_bar()
        self._update_timeline_total()
        self._update_status()
        self._sync_wave_view()

    # ------------------------------------------------------------------
    # 操作
    # ------------------------------------------------------------------
    def _export_midi(self, index: int) -> None:
        result = self._selected_result(index)
        if result is None:
            self._toast("没有可导出的 MIDI", "请先完成转写。")
            return
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is not None and item.tempo_override is not None:
            tempo = float(item.tempo_override)
        elif index == self._active_index and self._bpm.spin_box().isEnabled():
            tempo = float(self._bpm.value())
        else:
            tempo = float(result.project.tempo or 120.0)
        default = str(self._output_dir() / result.midi_path.name)
        path, _ = QFileDialog.getSaveFileName(self, "导出 MIDI", default, "MIDI 文件 (*.mid)")
        if not path:
            return
        target = pathlib.Path(path)
        if target.suffix.lower() not in (".mid", ".midi"):
            target = target.with_suffix(".mid")
        try:
            if abs(tempo - float(result.project.tempo or 120.0)) > 1e-6:
                project = dataclasses.replace(result.project, tempo=tempo)
            else:
                project = result.project
            export_midi(project, target)
        except Exception as exc:
            self._toast("导出失败", str(exc))
            return
        self._toast("导出完成", str(target))

    def _download_stem(self, index: int, key: str) -> None:
        if not (0 <= index < len(self._state.files)):
            return
        item = self._state.files[index]
        stem = next((s for s in item.stems if s.key == key), None)
        display = STEM_DISPLAY.get(key, key)
        if stem is None or not pathlib.Path(stem.path).is_file():
            self._toast(
                "音轨文件不可用",
                f"「{display}」音轨文件不存在，请重新分离音轨。",
            )
            return
        base_dir = (
            self._last_stem_export_dir
            if self._last_stem_export_dir is not None
            and self._last_stem_export_dir.is_dir()
            else self._output_dir()
        )
        default_name = default_stem_export_name(item.display_name, stem.key, ".wav")
        default_path = str(base_dir / default_name)
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            f"下载音轨 - {display}",
            default_path,
            STEM_EXPORT_FILTERS,
        )
        if not path:
            return
        target = pathlib.Path(path)
        if not target.suffix:
            target = target.with_suffix(infer_stem_export_ext(selected_filter))
        try:
            saved = export_stem(stem.path, target)
        except Exception as exc:
            log.exception("下载单条音轨失败：%s -> %s", stem.path, target)
            self._toast("音轨下载失败", str(exc))
            return
        self._last_stem_export_dir = saved.parent
        self._panel.set_status(f"已下载「{display}」音轨：{saved.name}", "success")
        self._toast("音轨下载完成", str(saved))

    # ------------------------------------------------------------------
    # 试听入口（语义明确，不复用）
    # ------------------------------------------------------------------
    def _on_play_requested(self) -> None:
        """顶部主播放键：**永远只负责「原曲 + MIDI」混合**。

        - 正在播放「原曲 + MIDI」（顶部键自己启动的）→ 原地暂停 / 继续；
        - 其它任何通道（原曲单播 / 单条音轨 / 多轨混音）→ 先全部停掉并清除
          音轨卡片的播放态与波形推进，再按顶部 ORIG↔MIDI 滑块与总音量启动
          「原曲 + MIDI」混音。顶部键绝不把音轨播放劫持成自己的播放目标。
        """
        if self._player.has_media and self._transport_owns:
            if self._play_mode == "mix":
                # 顶部键自己启动的「原曲 + MIDI」→ 原地暂停 / 继续。
                self._player.toggle()
                return
            if self._play_mode == "stem" and self._player.play_intent:
                # 多轨混音播放中：顶部此刻显示的是「暂停」，点击即正常暂停
                # （音轨卡片随之复位为 ▶）。暂停后再点顶部键才切回原曲+MIDI。
                self._player.pause()
                return
        # 让位给「原曲 + MIDI」：清掉音轨播放态、波形进度与旧媒体源。
        self._stop_playback()
        if not (0 <= self._active_index < len(self._state.files)):
            return
        if self._selected_result(self._active_index) is None:
            self._toast(
                "没有可试听的 MIDI",
                "顶部播放键用于「原曲 + MIDI」混合试听。\n"
                "当前歌曲还没有转写结果，请先点击「开始转写」。",
            )
            return
        self._play(self._active_index, "both")

    def _on_stop_requested(self) -> None:
        """顶部停止：停止播放并把播放头归零，保留播放目标。"""
        self._stop_playback()
        # 停止试听后原曲 / MIDI 的解码器不再使用，立即释放避免常驻内存。
        self._release_active_media()
        self._roll.set_position_manual(0.0)
        self._wave.set_playhead_seconds(0.0)

    def _on_transport_seek(self, fraction: float) -> None:
        """顶部全局进度条定位：卷帘 / 原曲波形 / 播放器共用同一时间。"""
        total = self._tl_total or self._roll._canvas.total_seconds()
        if total <= 0:
            return
        seconds = max(0.0, min(1.0, float(fraction))) * total
        self._roll.set_position_manual(seconds)
        self._wave.set_playhead_seconds(seconds)
        self._sync_wave_view()

    def _play(self, index: int, kind: str) -> None:
        """``kind``: original=只播原曲 / midi=只播 MIDI / both=原曲+MIDI 混合。"""
        if not (0 <= index < len(self._state.files)):
            return
        item = self._state.files[index]
        result = self._selected_result(index)
        if kind in ("midi", "both") and result is None:
            self._toast("没有可试听的 MIDI", "请先完成转写。")
            return
        sources: list[AudioSource] = []
        if kind in ("original", "both"):
            sources.append(AudioSource(str(item.path), "original", label=item.name))
        if kind in ("midi", "both") and result is not None:
            sources.extend(self._build_midi_sources(index))
        if not sources:
            return
        mode = "mix" if kind == "both" else ("midi" if kind == "midi" else "original")
        # 只有「原曲 + MIDI」双轨混合才交给顶部主键接管；单原曲 / 单 MIDI
        # 属于试听通道，顶部键保持未激活（否则点顶部会误停单轨）。
        self._emit_play(sources, index, mode, transport_owns=(kind == "both"))

    def _play_original(self, index: int) -> None:
        """只播放原曲（MIDI 不出声）：左侧文件行的 ▶ 入口，再点原地暂停。

        顶部主播放键不参与此通道，始终保持未激活的「▶ 播放」。
        """
        if not (0 <= index < len(self._state.files)):
            return
        if self._play_mode == "original" and self._playing_index == index:
            if self._player.play_intent:
                self._player.pause()
                return
            if self._player.has_media:
                self._player.play()
                return
        item = self._state.files[index]
        sources = [AudioSource(str(item.path), "original", label=item.name)]
        self._emit_play(sources, index, "original", transport_owns=False)

    def _build_midi_sources(self, index: int) -> list[AudioSource]:
        """当前结果的分轨 MIDI 源（无分轨音频时回落为单路）。"""
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        result = self._selected_result(index)
        if item is None or result is None:
            return []
        sources: list[AudioSource] = []
        tracks = result.project.tracks
        for i, track in enumerate(tracks):
            key = track.name or f"track{i}"
            path = (
                str(result.track_render_paths[i])
                if i < len(result.track_render_paths)
                else str(result.render_path)
            )
            if not pathlib.Path(path).exists():
                continue
            state = self._panel.track_state(key, index)
            sources.append(AudioSource(
                path,
                "midi",
                volume=state["volume"],
                muted=state["muted"],
                solo=state["solo"],
                label=f"{item.name} · {key}",
                key=key,
                extra={"track": i},
            ))
        if not sources:
            sources.append(AudioSource(
                str(result.render_path), "midi", label=f"{item.name} · MIDI"
            ))
        return sources

    def _begin_play(self, sources: list[AudioSource], index: int, mode: str,
                    transport_owns: bool = True) -> None:
        """同步工作台播放状态（不发出任何信号）。"""
        self._playing_index = index
        self._play_mode = mode
        res = self._selected_result(index) if mode in ("midi", "mix") else None
        self._playing_result_id = res.result_id if res is not None else ""
        # 顶部主播放键接管本次播放：只有「原曲 + MIDI」混音为 True（顶部键
        # 原地暂停 / 继续）；原曲单播 / 单条音轨独播为 False；「全部已勾选音轨
        # 混音」也为 True（顶部显示 ⏸，但点击顶部键会让位给原曲 + MIDI）。
        self._transport_owns = bool(transport_owns)
        self._transport.set_preview_mode(not self._transport_owns)
        # 只有「单条音轨独播」时顶部进度条才不作为控制器；顶部键接管的多轨
        # 混音与原曲 / MIDI 单播一样，进度条可正常定位。
        self._transport.set_stem_preview(mode == "stem" and not self._transport_owns)
        # 播放状态按歌曲归属：写在 ImportedFile 上，切歌 / 后台任务回调
        # 都能知道「这首歌上次播的是什么」，不依赖界面临时变量。
        if 0 <= index < len(self._state.files):
            item = self._state.files[index]
            item.play_mode = mode
            stems = [s.key for s in sources if s.role == "stem"]
            item.active_stem = stems[0] if len(stems) == 1 and stems[0] else ""
        # 左侧音轨选中态跟随真实播放目标（单轨播放时高亮该轨）
        self._panel.set_active_stem(
            self._state.files[index].active_stem
            if 0 <= index < len(self._state.files) else ""
        )
        # 先同步本地播放源记录：大波形必须立刻按「新的播放目标」取峰值，
        # 否则会读到上一次播放留下的旧源，标签显示成原曲。
        self._playing_sources = list(sources)
        self._panel.set_active_index(index)
        self._apply_cached_waveforms(index)
        self._sync_row_play_buttons()

    def _sync_row_play_buttons(self) -> None:
        """按当前播放模式刷新左侧「原曲 / 分离音轨」按钮的 ▶ / ⏸ 文案。

        只依据 ``_play_mode`` + ``_playing_index`` + ``_playing_sources`` 与播放器的
        ``play_intent``，因此暂停 / 自然结束 / 被其他模式打断时都会自动复位。
        """
        playing = self._player.play_intent
        for index in self._panel.file_play_indices():
            active = (
                playing
                and self._play_mode == "original"
                and self._playing_index == index
            )
            self._panel.set_file_play_state(index, active)
        stem_keys = (
            {s.key for s in self._playing_sources if s.role == "stem"}
            if self._play_mode == "stem"
            else set()
        )
        for key in self._panel.stem_rows():
            self._panel.set_stem_play_state(key, playing and key in stem_keys)

    def _on_player_state(self, state: str) -> None:
        """播放器状态变化：自然结束 / 暂停时复位左侧按钮与工作台播放态。"""
        if state == "stopped":
            # 启动链路的瞬态 "stopped"（set_sources 内部停旧媒体，或 ffmpeg
            # 后端尚未进入 PlayingState）不算自然结束：此时 _begin_play 刚写好
            # 新的播放态，且播放意图仍在，忽略并保留状态。
            if self._starting_playback or self._player.play_intent:
                self._sync_row_play_buttons()
                return
            self._play_mode = "none"
            self._playing_index = None
            self._playing_result_id = ""
            self._playing_sources = []
            self._playing_targets = []
            self._transport_owns = False
            self._transport.set_preview_mode(False)
            self._transport.set_stem_preview(False)
            self._panel.set_active_stem("")
            self._wave.set_progress_seconds(-1.0)
            if 0 <= self._active_index < len(self._state.files):
                self._apply_cached_waveforms(self._active_index)
        self._starting_playback = False
        self._sync_row_play_buttons()

    def _emit_play(self, sources: list[AudioSource], index: int, mode: str,
                   transport_owns: bool = True) -> None:
        self._begin_play(sources, index, mode, transport_owns)
        self._starting_playback = True
        try:
            self.playAudioRequested.emit(sources, index)
        finally:
            if not self._player.play_intent:
                self._starting_playback = False

    def _emit_play_from(self, sources: list[AudioSource], index: int,
                        mode: str, seconds: float,
                        transport_owns: bool = False) -> None:
        self._begin_play(sources, index, mode, transport_owns)
        self._starting_playback = True
        try:
            self.playFromRequested.emit(sources, index, seconds)
        finally:
            if not self._player.play_intent:
                self._starting_playback = False

    def _build_stem_sources(self, index: int) -> list[AudioSource]:
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return []
        sources = []
        for stem in item.stems:
            if stem.key not in item.selected_stems:
                continue
            state = self._panel.stem_state(stem.key, index)
            sources.append(
                AudioSource(
                    str(stem.path),
                    "stem",
                    volume=state["volume"],
                    muted=state["muted"],
                    solo=state["solo"],
                    label=f"{item.name} · {stem.name}",
                    key=stem.key,
                    extra={"key": stem.key},
                )
            )
        return sources

    def _play_stem(self, index: int, key: str) -> None:
        """音轨行 ▶ 的三条交互规则（严格按复选框状态分流）。

        1. 点击**未勾选**音轨的 ▶：只独播这一条，不勾任何复选框；正在独播
           别的轨时点击 = 干净地切换为独播这一条。
        2. 点击**已勾选**音轨的 ▶：把所有已勾选音轨一起同步混音播放；正在
           播放的正是「全部已勾选轨」时再点任意一条 = 一起暂停。
        3. 独播过程中勾选复选框不中途切轨：``_transport_owns=False`` 使
           ``_sync_playing_stems`` 不介入，勾选只在下次点击 ▶ 时生效。
        """
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return
        stem = next((s for s in item.stems if s.key == key), None)
        if stem is None:
            return

        checked_keys = [s.key for s in item.stems if s.key in item.selected_stems]
        playing_keys = [
            s.key for s in self._playing_sources if s.role == "stem"
        ]
        same_target = (
            self._play_mode == "stem"
            and self._playing_index == index
        )

        if key in item.selected_stems:
            # 规则 2：已勾选 → 全部已勾选轨同步混音。
            if same_target and playing_keys == checked_keys:
                if self._player.play_intent:
                    self._player.pause()
                    return
                if self._player.has_media:
                    self._player.play()
                    return
            self._play_stems(index, transport_owns=True)
            return

        # 规则 1：未勾选 → 只独播该轨，不动复选框。
        if same_target and playing_keys == [key]:
            if self._player.play_intent:
                self._player.pause()
                return
            if self._player.has_media:
                self._player.play()
                return
        state = self._panel.stem_state(key, index)
        sources = [
            AudioSource(
                str(stem.path),
                "stem",
                volume=state["volume"],
                muted=state["muted"],
                label=f"{item.name} · {key}",
                key=key,
            )
        ]
        self._emit_play(sources, index, "stem", transport_owns=False)

    def _play_stems(self, index: int, transport_owns: bool = False) -> None:
        """播放当前勾选的全部分离音轨（多轨同时混音）。

        由「点击已勾选音轨的 ▶」触发，``transport_owns=True``：顶部主键显示
        ⏸ 可整体暂停，但顶部键本身只负责「原曲 + MIDI」，不会接管此通道。
        勾选变化通过 ``_sync_playing_stems`` 实时增删参与混音的音轨。
        """
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return
        sources = self._build_stem_sources(index)
        if not sources:
            self._toast("未选择音轨", "请先勾选要同时播放的分离音轨。")
            return
        self._emit_play(sources, index, "stem", transport_owns=transport_owns)

    def _sync_playing_stems(self, index: int) -> None:
        """「全部已勾选音轨」混音期间，让播放源与勾选状态保持同步。

        只在 ``_transport_owns``（已勾选音轨同步混音）下生效；单条音轨独播时
        勾选变化不得影响正在进行的播放（规则 3）。
        关键：增删音轨走 ``updateAudioRequested``（增量更新），
        不重建播放任务、不重置全局时间。
        """
        if (
            self._play_mode != "stem"
            or self._playing_index != index
            or not self._transport_owns
        ):
            return
        sources = self._build_stem_sources(index)
        if not sources:
            self._play_mode = "none"
            self._playing_index = None
            self._playing_sources = []
            self._playing_targets = []
            self._transport_owns = False
            self._transport.set_preview_mode(False)
            self._transport.set_stem_preview(False)
            if 0 <= index < len(self._state.files):
                self._state.files[index].play_mode = "none"
                self._state.files[index].active_stem = ""
            self._panel.set_active_stem("")
            self._apply_cached_waveforms(index)
            self._sync_row_play_buttons()
            self.stopAudioRequested.emit()
            return
        self.updateAudioRequested.emit(sources, index)
        # 增删音轨不重启播放：只更新参与混音的源与波形
        if 0 <= index < len(self._state.files):
            item = self._state.files[index]
            keys = [s.key for s in sources if s.role == "stem"]
            item.active_stem = keys[0] if len(keys) == 1 else ""
            item.play_mode = "stem"
        self._panel.set_active_stem(
            self._state.files[index].active_stem
            if 0 <= index < len(self._state.files) else ""
        )
        self._playing_sources = list(sources)
        self._rebuild_playing_targets()
        self._apply_cached_waveforms(index)
        self._sync_row_play_buttons()

    def _stop_playback(self) -> None:
        previous = self._playing_index
        self._play_mode = "none"
        self._playing_index = None
        self._playing_result_id = ""
        self._playing_sources = []
        self._playing_targets = []
        self._transport_owns = False
        self._transport.set_preview_mode(False)
        self._transport.set_stem_preview(False)
        if previous is not None and 0 <= previous < len(self._state.files):
            self._state.files[previous].play_mode = "none"
            self._state.files[previous].active_stem = ""
        self._panel.set_active_stem("")
        self._wave.set_progress_seconds(-1.0)
        self._panel.reset_playheads()
        self._sync_row_play_buttons()
        self.stopAudioRequested.emit()
        # 停止后大波形回到「当前选择」的波形（原曲 / 勾选音轨），
        # 而不是继续显示上一首歌播放过的音轨。
        if 0 <= self._active_index < len(self._state.files):
            self._apply_cached_waveforms(self._active_index)

    def _release_media_resources(self) -> None:
        """重新导入 / 清空工程：释放上一首的峰值缓存、Pixmap 与媒体源。

        长时间连续导入会让 ``WaveformLoader`` 的 numpy 峰值、卷帘 / 波形的
        QPixmap 缓存和 QMediaPlayer 解码器一直留在内存里，表现为「用着用着卡」。
        这里在删文件之前主动清空并强制 GC。
        """
        self._import_generation += 1
        self._cleared_generation = self._import_generation
        self._import_gen_by_path.clear()
        self._pending_imports = 0
        try:
            self._wave_loader.forget_all()
        except Exception:  # noqa: BLE001 - 清理失败不能阻断导入
            pass
        clear_wave = getattr(self._wave, "clear", None)
        if callable(clear_wave):
            clear_wave()
        clear_wave_cache = getattr(self._wave, "clear_cache", None)
        if callable(clear_wave_cache):
            clear_wave_cache()
        clear_roll = getattr(self._roll, "clear_cache", None)
        if callable(clear_roll):
            clear_roll()
        for row in self._panel.stem_rows().values():
            stem_clear = getattr(row.get("wave"), "clear_cache", None)
            if callable(stem_clear):
                stem_clear()
        self._wave_target = ("empty",)
        self._last_wave_peaks_sig = None
        self._summary_cache = None
        self._last_running_stems = None
        self._panel.reset_playheads()
        self._wave.set_progress_seconds(-1.0)
        self._playing_sources = []
        self._playing_targets = []
        self._play_mode = "none"
        self._playing_index = None
        self._playing_result_id = ""
        self._transport_owns = False
        self._transport.set_preview_mode(False)
        self._transport.set_stem_preview(False)
        self._sync_row_play_buttons()
        self.mediaReleaseRequested.emit()

    def _release_active_media(self) -> None:
        """切歌 / 停止试听：把不再使用的媒体源交回主窗口释放。"""
        if self._player is not None and self._player.has_media:
            self.mediaReleaseRequested.emit()

    # ------------------------------------------------------------------
    # 单路音量 / 静音 / 独奏（纯内存增益热更新，绝不触发重绘或重建播放流）
    # ------------------------------------------------------------------
    def _sync_playing_stem_meta(self, index: int, key: str) -> None:
        """同步本地 ``_playing_sources`` 元数据（不发 updateAudioRequested、不重算波形）。"""
        if self._play_mode != "stem" or self._playing_index != index:
            return
        state = self._panel.stem_state(key, index)
        for src in self._playing_sources:
            if src.role == "stem" and src.key == key:
                src.volume = state["volume"]
                src.muted = state["muted"]
                src.solo = state["solo"]

    def _on_stem_volume_changed(self, index: int, key: str, value: float) -> None:
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return
        self._panel.set_stem_state(key, volume=value, index=index)
        for stem in item.stems:
            if stem.key == key:
                self.sourceVolumeRequested.emit(str(stem.path), value)
                self._sync_playing_stem_meta(index, key)
                return

    def _on_stem_mute_changed(self, index: int, key: str, muted: bool) -> None:
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return
        prev = self._panel.stem_state(key, index)
        # 同轨互斥：点亮 M 时本轨 S 必然关闭（面板状态 + 按钮视觉同步）。
        self._panel.set_stem_state(
            key, muted=bool(muted), solo=(False if muted else None), index=index
        )
        state = self._panel.stem_state(key, index)
        for stem in item.stems:
            if stem.key == key:
                self.sourceMuteRequested.emit(str(stem.path), state["muted"])
                if prev["solo"] and not state["solo"]:
                    self.sourceSoloRequested.emit(str(stem.path), False)
                self._sync_playing_stem_meta(index, key)
                return

    def _on_stem_solo_changed(self, index: int, key: str, solo: bool) -> None:
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return
        prev = self._panel.stem_state(key, index)
        # 同轨互斥：点亮 S 时本轨 M 必然关闭（不同音轨之间仍可多 M / 多 S）。
        self._panel.set_stem_state(
            key, solo=bool(solo), muted=(False if solo else None), index=index
        )
        state = self._panel.stem_state(key, index)
        for stem in item.stems:
            if stem.key == key:
                self.sourceSoloRequested.emit(str(stem.path), state["solo"])
                if prev["muted"] and not state["muted"]:
                    self.sourceMuteRequested.emit(str(stem.path), False)
                self._sync_playing_stem_meta(index, key)
                return

    def _on_stem_selection_changed(self, index: int, key: str, checked: bool) -> None:
        """勾选变化只改选择集合；多轨混音播放中则增量更新混音源。

        单轨独播期间勾选变化**不影响**正在进行的播放（复选框与播放解耦）。
        """
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return
        current = set(item.selected_stems)
        if checked:
            current.add(key)
        else:
            current.discard(key)
        new_selection = sorted(current)
        changed = new_selection != list(item.selected_stems)
        item.selected_stems = new_selection
        if changed and not (self._play_mode == "stem" and self._playing_index == index):
            # 分轨播放期间大波形固定显示原曲，无需重算 6 轨峰值叠加。
            self._apply_cached_waveforms(index)
        if (
            self._play_mode == "stem"
            and self._playing_index == index
            and self._transport_owns
        ):
            self._sync_playing_stems(index)

    def _on_stem_select_all_requested(self, index: int, keys: list[str]) -> None:
        """分轨「全选 / 取消全选」：改勾选集合；多轨混音播放中立即同步参与混音的音轨。

        单轨独播期间（``_transport_owns=False``）维持当前独播音轨不中途切轨。
        """
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return
        target = sorted(keys)
        if target != list(item.selected_stems):
            item.selected_stems = target
        if not (self._play_mode == "stem" and self._playing_index == index):
            self._apply_cached_waveforms(index)
        if (
            self._play_mode == "stem"
            and self._playing_index == index
            and self._transport_owns
        ):
            self._sync_playing_stems(index)

    # ------------------------------------------------------------------
    # 播放位置同步
    # ------------------------------------------------------------------
    def _rebuild_playing_targets(self) -> None:
        """把 ``_playing_sources`` 解析成 set_playhead 的刷新目标列表。

        路径归一化 + 遍历歌曲 / 音轨只在这里做一次；``set_playhead`` 由播放时钟
        以 30 FPS 调用，热路径必须是 O(目标数)。
        """
        targets: list[tuple] = []
        for source in self._playing_sources:
            norm = self._norm_path(source.path)
            if source.role == "stem":
                key = ""
                duration = 0.0
                for item in self._state.files:
                    for stem in item.stems:
                        if (
                            stem.duration > 0
                            and self._norm_path(stem.path) == norm
                        ):
                            key = stem.key
                            duration = float(stem.duration)
                            break
                    if key:
                        break
                if key:
                    targets.append(("stem", key, duration))
            else:
                for item in self._state.files:
                    if item.info is not None and self._norm_path(item.path) == norm:
                        targets.append(("wave",))
                        break
        self._playing_targets = targets

    def set_playing_sources(self, sources: list) -> None:
        """记录当前播放源，用于把播放位置映射到对应波形。"""
        self._playing_sources = list(sources or [])
        self._rebuild_playing_targets()
        self._wave.set_playhead_seconds(-1.0)
        self._panel.reset_playheads()
        self._sync_row_play_buttons()

    def set_playhead(self, seconds: float) -> None:
        """把真实播放时钟映射到钢琴卷帘、原曲时间轴与各路波形。

        只有「MIDI 参与」的通道（单独 MIDI / 原曲 + MIDI 混合）才驱动右下角
        卷帘播放头与 MIDI 底部进度条；单独播原曲（original）时它们保持静止，
        只有原曲时间轴的播放头跟随；分轨试听（stem）时两者都静止，进度线只在
        分轨迷你波形上移动。未播放（none）时卷帘仍跟随，保证点击波形 / 进度条
        seek 后播放头一致。
        """
        if self._play_mode in ("midi", "mix", "none"):
            total = self._roll._canvas.total_seconds()
            if total > 0:
                self._roll.set_position(min(max(0.0, seconds), total))
            else:
                self._roll.set_position(0.0)
        if self._play_mode != "stem":
            self._wave.set_playhead_seconds(seconds)
        if not self._playing_sources:
            return
        # 目标列表在 set_playing_sources 里已解析好，这里只做 O(目标数) 的刷新。
        for target in self._playing_targets:
            if target[0] == "wave":
                self._wave.set_progress_seconds(seconds)
            elif target[0] == "stem" and target[2] > 0:
                self._panel.set_stem_playhead(
                    target[1], min(1.0, seconds / target[2])
                )
        self._sync_wave_view()

    def _on_roll_seek(self, frac: float) -> None:
        """拖动卷帘进度条 / 点击卷帘定位。

        需求 4：停止 / 暂停状态下只移动播放头，绝不自动开始播放；
        原本就在播放或已暂停持媒时定位后保留播放态。
        """
        frac = max(0.0, min(1.0, frac))
        total = self._tl_total or self._roll._canvas.total_seconds()
        if total <= 0:
            return
        seconds = frac * total
        if self._player.play_intent and self._playing_index is not None:
            self.seekAudioRequested.emit(seconds)
        self._roll.set_position_manual(seconds)
        self._wave.set_playhead_seconds(seconds)
        self._sync_wave_view()

    def _is_playing_path(self, path: str | pathlib.Path) -> bool:
        target = self._norm_path(path)
        return any(self._norm_path(s.path) == target for s in self._playing_sources)

    def _on_wave_seek(self, seconds: float) -> None:
        """点击大波形任意位置：定位到该时间。"""
        item = self._active_item()
        if item is None:
            return
        total = self._tl_total or self._roll._canvas.total_seconds() or (
            item.info.duration if item.info else 0.0
        )
        seconds = max(0.0, min(seconds, total if total > 0 else seconds))

        if self._player.play_intent and self._playing_sources:
            self.seekAudioRequested.emit(seconds)
        self._roll.set_position_manual(seconds)
        self._wave.set_playhead_seconds(seconds)
        self._sync_wave_view()

    def _target_mode(self, sources: list[AudioSource]) -> str:
        """按源角色推断播放模式（与 ``_current_target_sources`` 对应）。"""
        roles = {s.role for s in sources}
        if "midi" in roles and "original" in roles:
            return "mix"
        if "midi" in roles:
            return "midi"
        if roles == {"stem"}:
            return "stem"
        return "original"

    def _current_target_sources(self) -> list[AudioSource]:
        """当前播放目标对应的源（原曲 / 勾选音轨 / MIDI 混音）。"""
        index = self._active_index
        if not (0 <= index < len(self._state.files)):
            return []
        item = self._state.files[index]
        if self._play_mode == "stem":
            sources = self._build_stem_sources(index)
            if sources:
                return sources
        if self._play_mode == "midi":
            sources = self._build_midi_sources(index)
            if sources:
                return sources
        if self._play_mode == "mix":
            sources = self._build_midi_sources(index)
            if sources:
                return [AudioSource(str(item.path), "original", label=item.name)] + sources
        # 默认按「当前选择」推断：勾了分离音轨就播音轨，否则原曲
        sources = self._build_stem_sources(index)
        if sources:
            return sources
        return [AudioSource(str(item.path), "original", label=item.name)]

    def _on_stem_wave_seek(self, index: int, key: str, frac: float) -> None:
        """点击音轨波形：正在播放该轨则定位，否则只移动迷你播放头。

        需求 4：停止 / 暂停状态下只定位，绝不自动开始播放。
        """
        item = self._state.files[index] if 0 <= index < len(self._state.files) else None
        if item is None:
            return
        stem = next((s for s in item.stems if s.key == key), None)
        if stem is None or stem.duration <= 0:
            return
        frac = max(0.0, min(1.0, frac))
        seconds = frac * stem.duration
        if self._player.play_intent and self._is_playing_path(stem.path):
            self.seekAudioRequested.emit(seconds)
        self._panel.set_stem_playhead(key, frac)

    def set_card_play_state(self, index: int, playing: bool) -> None:
        self._panel.set_play_state(index, playing)
        self._sync_row_play_buttons()

    def load_project(self, project: MidiProject | None, label: str = "MIDI 预览") -> None:
        self._roll.set_project(project)
        self._roll_total = float(project.duration or 0.0) if project is not None else 0.0
        self._roll.set_total_seconds(self._roll_total)
        self._roll_label.set_full_text(label)
        self._update_timeline_total()

    # ------------------------------------------------------------------
    def _resolve_device(self) -> str:
        dev = self._state.settings.device
        # auto / 旧驱动 cuda 都走真实探针；失败返回 cpu，绝不让任务崩在 CUDA。
        return resolve_device(dev)[0]

    def _output_dir(self) -> pathlib.Path:
        out = pathlib.Path(self._state.settings.output_dir or OUTPUT_DIR)
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _stem_dir(self, item: ImportedFile) -> pathlib.Path:
        d = self._output_dir() / "stems" / item.display_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _soundfont(self) -> pathlib.Path:
        """解析实际使用的 SoundFont：配置路径优先，缺失时回落到随包默认。"""
        configured = (self._state.settings.soundfont or "").strip()
        resolved = resolve_soundfont(configured or None)
        return resolved or DEFAULT_SOUNDFONT

    def _toast(self, title: str, text: str) -> None:
        """非阻塞提示框。

        不用 ``QMessageBox.information``：那是 ``exec()`` 模态调用，在
        offscreen / 自动化环境下会永久挂住，且会阻塞后续交互。
        """
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(title)
        box.setText(text)
        yes = box.addButton("确定", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(yes)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()


def engine_label(key: str | None) -> str:
    return dict(available_transcribers()).get(key or "", key or "未知")
