"""主窗口：侧边导航 + 页面堆叠 + 底部播放条 + 状态栏。"""

from __future__ import annotations

import sys

from PySide6.QtCore import (
    QObject,
    QPointF,
    QRectF,
    QRunnable,
    QSize,
    QThreadPool,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, APP_EN_NAME, APP_NAME
from ..config import RESOURCES_DIR
from ..core.model_manager import ModelManager
from ..core.tasks import TaskManager, TaskState
from ..core.gpu import current_device_label, is_cuda_probe_cached
from ..core.in_use import snapshot as _in_use_snapshot
from ..logging_setup import get_logger
from .exceptions import install_uncaught_guard
from .pages import ModelsPage, SettingsPage, TasksPage, WorkspacePage
from .player import AudioPlayer
from .state import AppState
from .style import COLORS, STYLESHEET
from .widgets.elided_label import ElidedLabel

log = get_logger("main_window")

# DWM 暗色标题栏 / 边框属性号（Win11 21H2+）
_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_BORDER_COLOR = 34
_DWMWA_CAPTION_COLOR = 35
# COLORREF 0x00BBGGRR：#0b0e14 → 0x00140e0b
_DWM_COLOR = 0x00140E0B


def _nav_icon(kind: str, color: str) -> QIcon:
    """绘制 15×15 极简细线单色导航图标（2x 抗锯齿，克制桌面软件风格）。"""
    size = 15
    dpr = 2.0
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(color), 1.35)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if kind == "workspace":
            # 极简音轨/卷帘 3 格线条
            p.drawLine(2, 4, 7, 4)
            p.drawLine(5, 7.5, 13, 7.5)
            p.drawLine(2, 11, 10, 11)
        elif kind == "tasks":
            # 队列列表
            for y in (4.0, 7.5, 11.0):
                p.drawPoint(3, int(round(y)))
                p.drawLine(6, y, 13, y)
        elif kind == "models":
            # 模块方格（2×2）
            p.drawRoundedRect(QRectF(2.2, 2.2, 4.4, 4.4), 1.0, 1.0)
            p.drawRoundedRect(QRectF(8.4, 2.2, 4.4, 4.4), 1.0, 1.0)
            p.drawRoundedRect(QRectF(2.2, 8.4, 4.4, 4.4), 1.0, 1.0)
            p.drawRoundedRect(QRectF(8.4, 8.4, 4.4, 4.4), 1.0, 1.0)
        elif kind == "settings":
            # 三道微调推子（音频软件风格）
            p.drawLine(2, 4, 13, 4)
            p.drawLine(2, 7.5, 13, 7.5)
            p.drawLine(2, 11, 13, 11)
            p.setBrush(QColor(COLORS["surface"]))
            p.drawEllipse(QRectF(4.2, 2.5, 3.0, 3.0))
            p.drawEllipse(QRectF(8.5, 6.0, 3.0, 3.0))
            p.drawEllipse(QRectF(5.2, 9.5, 3.0, 3.0))
    finally:
        p.end()
    return QIcon(pm)


class _BrandWordmark(QWidget):
    """侧栏左上角纯矢量几何字标（方案 A：定制宽圆小写 omip + 主题蓝点 + 宽字距微副标）。

    采用原生 ``QPainterPath`` 矢量绘制而非系统默认中文字体，保证任意 Windows DPI
    下字形比例、圆润字腔与左对齐基线都清晰锐利，且不添加额外图形图标。
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("brandTitle")
        self.setAccessibleName(APP_NAME)
        self.setToolTip(f"{APP_NAME} — 音频分轨与钢琴扒谱 MIDI")
        self.setFixedHeight(48)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:  # noqa: D401
        return QSize(136, 48)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

            # 与下方侧栏按钮图标左缘（border-left 3px + padding-left 14px）视觉对齐
            p.translate(14.0, 4.0)

            stroke = QPen(
                QColor("#eef2fa"),
                3.05,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            p.setPen(stroke)
            p.setBrush(Qt.BrushStyle.NoBrush)

            # o
            p.drawEllipse(QPointF(10.5, 15.5), 7.4, 7.4)

            # m（左侧立柱 + 双均称几何拱）
            m_path = QPainterPath()
            m_path.moveTo(24.2, 22.8)
            m_path.lineTo(24.2, 8.4)
            m_path.moveTo(24.2, 13.0)
            m_path.cubicTo(25.1, 10.0, 27.4, 8.3, 30.2, 8.3)
            m_path.cubicTo(33.2, 8.3, 35.1, 10.2, 35.1, 13.4)
            m_path.lineTo(35.1, 22.8)
            m_path.moveTo(35.1, 13.0)
            m_path.cubicTo(36.0, 10.0, 38.4, 8.3, 41.2, 8.3)
            m_path.cubicTo(44.2, 8.3, 46.1, 10.2, 46.1, 13.4)
            m_path.lineTo(46.1, 22.8)
            p.drawPath(m_path)

            # i 竖干
            p.drawLine(QPointF(54.2, 9.1), QPointF(54.2, 22.8))

            # p（下伸立柱 + 几何圆腔）
            p.drawLine(QPointF(62.5, 8.4), QPointF(62.5, 28.4))
            p.drawEllipse(QPointF(70.0, 15.5), 7.4, 7.4)

            # i 顶部标志性主题蓝点（纯字标点睛，不加图标）
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(COLORS["accent"]))
            p.drawEllipse(QPointF(54.2, 3.5), 2.25, 2.25)
            p.setBrush(QColor(168, 204, 255, 230))
            p.drawEllipse(QPointF(53.65, 2.95), 0.72, 0.72)

            # 宽字距极简副标（与字标左缘齐平）
            sub_font = QFont("Segoe UI")
            sub_font.setPixelSize(9)
            sub_font.setWeight(QFont.Weight.DemiBold)
            sub_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2.2)
            p.setFont(sub_font)
            p.setPen(QColor(COLORS["text_muted"]))
            p.drawText(QPointF(2.5, 41.0), "AUDIO · MIDI")
        finally:
            p.end()


def apply_dark_title_bar(window: QMainWindow) -> None:
    """为窗口开启 Windows 暗色标题栏与深黑边框，与软件主题一致。

    仅 Windows 有效；非 Win11（属性不被识别）或调用失败时静默降级，
    不影响窗口正常显示。
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415

        hwnd = int(window.winId())
        if not hwnd:
            return
        dwm = ctypes.windll.dwmapi
        dark = ctypes.c_int(1)
        dwm.DwmSetWindowAttribute(
            wintypes.HWND(hwnd), _DWMWA_USE_IMMERSIVE_DARK_MODE,
            ctypes.byref(dark), ctypes.sizeof(dark),
        )
        color = ctypes.c_int(_DWM_COLOR)
        for attr in (_DWMWA_CAPTION_COLOR, _DWMWA_BORDER_COLOR):
            dwm.DwmSetWindowAttribute(
                wintypes.HWND(hwnd), attr,
                ctypes.byref(color), ctypes.sizeof(color),
            )
    except Exception:  # noqa: BLE001 - 主题适配失败不能影响主窗口
        log.debug("DWM 暗色标题栏设置失败（降级为系统默认）", exc_info=True)


class _GpuProbeSignals(QObject):
    ready = Signal(str, str)  # (device_req, label)


class _GpuProbeWorker(QRunnable):
    """后台探测设备与 CUDA 算子可用性，避免启动与刷新阻塞主界面。"""

    def __init__(self, device_req: str, signals: _GpuProbeSignals) -> None:
        super().__init__()
        self._device_req = device_req
        self._signals = signals

    def run(self) -> None:
        try:
            label = current_device_label(self._device_req)
        except Exception:  # noqa: BLE001
            label = ""
        try:
            self._signals.ready.emit(self._device_req, label)
        except RuntimeError:
            pass


class MainWindow(QMainWindow):
    def __init__(
        self,
        state: AppState,
        task_manager: TaskManager,
        model_manager: ModelManager,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._state = state
        self._tm = task_manager
        self._mm = model_manager
        self.setWindowTitle(f"{APP_NAME} v{__version__}")
        self.resize(1320, 860)
        self.setStyleSheet(STYLESHEET)

        self._player = AudioPlayer(self)
        # 当前播放的歌曲标识与索引：优先按 song_id 追踪，防止删歌/增歌后错位
        self._playing_index: int = -1
        self._playing_song_id: str = ""
        self._workspace = WorkspacePage(state, task_manager, self._player, self)
        self._tasks_page = TasksPage(task_manager, state, self)
        self._models_page = ModelsPage(model_manager, task_manager, self, state=state)
        self._settings_page = SettingsPage(state, self)

        self._stack = QStackedWidget(self)
        self._stack.addWidget(self._workspace)
        self._stack.addWidget(self._tasks_page)
        self._stack.addWidget(self._models_page)
        self._stack.addWidget(self._settings_page)
        # 侧栏顺序与堆叠顺序一致：0 工作台 / 1 任务 / 2 模型 / 3 设置
        self._models_index = 2

        sidebar = self._build_sidebar()

        center = QWidget(self)
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self._stack, 1)

        body = QWidget(self)
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        body_layout.addWidget(sidebar)
        body_layout.addWidget(center, 1)
        self.setCentralWidget(body)

        self._status = QStatusBar(self)
        self.setStatusBar(self._status)
        # 状态栏主文本用 Ignored + ElideRight：再长的报错 / URL 也只截断显示，
        # 完整内容进 tooltip，绝不把 QMainWindow 的最小宽度撑大。
        self._status_label = ElidedLabel("就绪")
        self._gpu_label = ElidedLabel("")
        self._gpu_label.setObjectName("muted")
        # ElidedLabel 默认水平策略是 Ignored（填满剩余空间），但 QStatusBar 的
        # 永久控件按 sizeHint 分配槽位，Ignored 会被布局算成 0 宽 → 标签塌成
        # 「||」。改成 Preferred，并在 refresh_gpu 里按当前文本实测最小宽
        # （不再写死 360/620：620 的上限会把「显存 …/8124 MiB」截成「812…」）。
        self._gpu_label.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )
        self._status.addWidget(self._status_label, 1)
        self._status.addPermanentWidget(self._gpu_label)
        self._gpu_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        self._workspace.playAudioRequested.connect(self._on_play_requested)
        self._workspace.updateAudioRequested.connect(self._on_update_audio_requested)
        self._workspace.stopAudioRequested.connect(self._on_stop_requested)
        self._workspace.seekAudioRequested.connect(self._on_seek_requested)
        self._workspace.playFromRequested.connect(self._on_play_from_requested)
        self._workspace.sourceVolumeRequested.connect(self._on_source_volume_requested)
        self._workspace.sourceMuteRequested.connect(self._on_source_mute_requested)
        self._workspace.sourceSoloRequested.connect(self._on_source_solo_requested)
        # 切歌 / 停止 / 重新导入：释放不再使用的媒体源与解码器
        self._workspace.mediaReleaseRequested.connect(self._on_media_released)
        # 工作台缺失模型点「确定」下载 → 自动切到「模型」页并启动该模型下载
        self._workspace.modelDownloadRequested.connect(self._on_model_download_requested)
        self._player.sourcesChanged.connect(self._workspace.set_playing_sources)
        self._player.positionChanged.connect(self._workspace.set_playhead)
        self._player.stateChanged.connect(self._on_player_state)
        self._player.errorOccurred.connect(self._on_player_error)
        self._tm.signals.log_message.connect(self._on_log_message)
        self._tm.signals.task_updated.connect(self._on_task_updated)
        self._tm.signals.task_finished.connect(self._on_task_finished)
        self._state.files_changed.connect(self._on_files_changed)
        self._state.settings_changed.connect(self._on_settings_changed)

        self._closed = False
        self._alive = [True]
        self._gpu_probe_inflight = False
        self._gpu_label_ready = False
        self._last_gpu_device_req = ""
        self._gpu_probe_signals = _GpuProbeSignals(self)
        self._gpu_probe_signals.ready.connect(self._on_gpu_label_ready)

        self._gpu_timer = QTimer(self)
        self._gpu_timer.setInterval(4000)
        self._gpu_timer.timeout.connect(self._refresh_gpu)
        self._gpu_timer.start()
        alive = self._alive
        timer_ref = self._gpu_timer

        def _mark_dead(*_args) -> None:
            alive[0] = False
            try:
                timer_ref.stop()
            except RuntimeError:
                pass

        self.destroyed.connect(_mark_dead)

        self._tasks_page.set_protected_paths_provider(self._protected_cache_paths)
        # 漏网异常统一兜底：任何槽 / 线程未捕获异常只记日志，不终止进程。
        install_uncaught_guard()

        self._switch(0)
        self._refresh_gpu(force=True)

    # ------------------------------------------------------------------
    def _build_sidebar(self) -> QWidget:
        widget = QWidget()
        widget.setObjectName("sidebar")
        widget.setFixedWidth(168)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 12, 8, 12)
        layout.setSpacing(4)

        # 顶部品牌区：方案 A 纯矢量几何字标（无图标、高 DPI 锐利，底部分隔线与顶部栏齐平）
        brand_wrap = QVBoxLayout()
        brand_wrap.setContentsMargins(0, 6, 0, 12)
        brand_wrap.setSpacing(0)
        self._brand_wordmark = _BrandWordmark(widget)
        brand_wrap.addWidget(self._brand_wordmark)
        layout.addLayout(brand_wrap)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background-color: {COLORS['border']}; border: none;")
        layout.addWidget(sep)
        layout.addSpacing(6)

        group = QButtonGroup(self)
        group.setExclusive(True)
        self._nav_buttons: list[QPushButton] = []
        self._nav_kinds: list[str] = []
        for idx, (kind, title) in enumerate(
            [
                ("workspace", "工作台"),
                ("tasks", "任务"),
                ("models", "模型"),
                ("settings", "设置"),
            ]
        ):
            btn = QPushButton(f"  {title}")
            btn.setObjectName("sidebarButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setIcon(_nav_icon(kind, COLORS["text_dim"]))
            btn.setIconSize(QSize(15, 15))
            btn.setMinimumWidth(btn.fontMetrics().horizontalAdvance(btn.text()) + 44)
            group.addButton(btn)
            layout.addWidget(btn)
            btn.clicked.connect(lambda _checked, i=idx: self._switch(i))
            self._nav_buttons.append(btn)
            self._nav_kinds.append(kind)

        layout.addStretch(1)
        ver = QLabel(f"v{__version__}")
        ver.setObjectName("brandVer")
        ver.setContentsMargins(10, 0, 10, 2)
        layout.addWidget(ver)
        return widget

    def _switch(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            active = i == index
            btn.setChecked(active)
            if i < len(self._nav_kinds):
                btn.setIcon(
                    _nav_icon(
                        self._nav_kinds[i],
                        COLORS["accent"] if active else COLORS["text_dim"],
                    )
                )

    def _on_model_download_requested(self, key: str) -> None:
        """工作台检测到模型未下载且用户确认下载 → 切到模型页并立即开始下载。"""
        self._switch(self._models_index)
        self._models_page.start_download_and_focus(key)

    def _gpu_refresh_needed(self) -> bool:
        """显卡文案只在「模型页可见」或「后台有任务在跑」时才需要刷新。"""
        if self._tm is not None and self._tm.active_tasks():
            return True
        try:
            return self._stack.currentIndex() == self._models_index
        except AttributeError:
            return False

    # ------------------------------------------------------------------
    def _resolve_playing_index(self) -> int:
        if self._playing_song_id:
            _it, idx = self._state.find_by_song_id(self._playing_song_id)
            self._playing_index = idx
            return idx
        idx = getattr(self, "_playing_index", -1)
        return idx if 0 <= idx < len(self._state.files) else -1

    def _on_media_released(self) -> None:
        self._playing_index = -1
        self._playing_song_id = ""
        self._player.clear()

    def _on_play_requested(self, sources: list, index: int) -> None:
        self._player.set_sources(sources)
        self._player.play()
        self._playing_index = index if self._player.is_playing else -1
        self._playing_song_id = (
            self._state.files[index].song_id
            if (self._player.is_playing and 0 <= index < len(self._state.files))
            else ""
        )
        self._workspace.set_card_play_state(index, self._player.is_playing)
        self._switch(0)
        if self._player.is_playing:
            label = sources[0].label if sources else ""
            self._set_status(f"播放中：{label}")

    def _on_update_audio_requested(self, sources: list, index: int) -> None:
        """播放中增删音轨：保留位置与播放状态，不重启。"""
        self._player.update_sources(sources)
        self._playing_index = index if self._player.is_playing else -1
        self._playing_song_id = (
            self._state.files[index].song_id
            if (self._player.is_playing and 0 <= index < len(self._state.files))
            else ""
        )
        self._workspace.set_card_play_state(index, self._player.is_playing)

    def _on_source_volume_requested(self, path: str, value: float) -> None:
        self._player.set_source_volume(path, value)

    def _on_source_mute_requested(self, path: str, muted: bool) -> None:
        self._player.set_source_muted(path, muted)

    def _on_source_solo_requested(self, path: str, solo: bool) -> None:
        self._player.set_source_solo(path, solo)

    def _on_stop_requested(self) -> None:
        self._player.stop()
        # 停止后清除卡片播放态，避免「● 播放中」残留在已停止的歌曲上
        index = self._resolve_playing_index()
        if 0 <= index < len(self._state.files):
            self._workspace.set_card_play_state(index, False)

    def _on_seek_requested(self, seconds: float) -> None:
        """波形点击定位：当前没有可用媒体时忽略，避免无意义报错。"""
        if not self._player.has_media:
            return
        self._player.seek(seconds)
        self._set_status(f"定位到 {seconds:.1f}s")

    def _on_play_from_requested(self, sources: list, index: int, seconds: float) -> None:
        """从波形上点击的位置开始播放该音轨/原曲。"""
        self._player.set_sources(sources)
        self._player.seek(seconds)
        self._player.play()
        self._playing_index = index if self._player.is_playing else -1
        self._playing_song_id = (
            self._state.files[index].song_id
            if (self._player.is_playing and 0 <= index < len(self._state.files))
            else ""
        )
        self._workspace.set_card_play_state(index, self._player.is_playing)
        self._switch(0)
        if self._player.is_playing:
            label = sources[0].label if sources else ""
            self._set_status(f"播放中：{label} @ {seconds:.1f}s")

    def _on_player_state(self, state: str) -> None:
        playing = state == "playing"
        index = self._resolve_playing_index()
        if 0 <= index < len(self._state.files):
            self._workspace.set_card_play_state(index, playing)
        if state == "stopped" and not self._player.has_media:
            self._playing_index = -1
            self._playing_song_id = ""

    def _on_player_error(self, message: str) -> None:
        self._set_status(f"播放错误：{message}", kind="danger")

    def _on_log_message(self, level: str, message: str) -> None:
        if level in ("error", "critical"):
            self._set_status(message, kind="danger")
        elif level == "warning":
            self._set_status(message, kind="warning")

    def _on_task_updated(self, task_id: str) -> None:
        task = self._tm.get(task_id)
        if task and task.state == TaskState.RUNNING:
            pct = "" if task.progress < 0 else f" {int(task.progress * 100)}%"
            self._set_status(f"{task.label}{pct}")

    def _on_task_finished(self, task_id: str) -> None:
        task = self._tm.get(task_id)
        if task is None:
            return
        if task.state == TaskState.DONE:
            self._set_status(f"完成：{task.label}", kind="success")
        elif task.state == TaskState.FAILED:
            self._set_status(f"失败：{task.label} — {task.error}", kind="danger")
        elif task.state == TaskState.CANCELLED:
            self._set_status(f"已取消：{task.label}", kind="warning")

    def _on_files_changed(self) -> None:
        if not self._state.files:
            self._playing_index = -1
            self._playing_song_id = ""
        else:
            self._resolve_playing_index()
        self._set_status(self._state.describe())

    def _protected_cache_paths(self) -> list[str]:
        """正在使用 / 用户原始文件的路径，缓存清理时必须跳过。

        包含：当前播放源、各文件的原始音频与全部分离音轨、所有保留结果（含 raw/final）的
        MIDI 与试听音频，以及 ``core.in_use`` 登记表中所有正在使用的路径。
        """
        paths = [source.path for source in self._player.sources]
        for item in self._state.files:
            paths.append(str(item.path))
            for stem in item.stems:
                paths.append(str(stem.path))
            for result in item.results:
                if result.midi_path:
                    paths.append(str(result.midi_path))
                if result.render_path:
                    paths.append(str(result.render_path))
                for track_path in result.track_render_paths:
                    paths.append(str(track_path))
        paths.extend(_in_use_snapshot())
        return paths

    def _on_settings_changed(self) -> None:
        self._settings_page.load_from_state()
        self._gpu_label_ready = False
        self._refresh_gpu(force=True)

    def _set_status(self, text: str, kind: str = "muted") -> None:
        if self._status_label.full_text() != text:
            self._status_label.set_full_text(text)
        obj_name = "" if kind == "muted" else kind
        if self._status_label.objectName() != obj_name:
            self._status_label.setObjectName(obj_name)
            self._status_label.style().unpolish(self._status_label)
            self._status_label.style().polish(self._status_label)

    def refresh_gpu(self, text: str) -> None:
        """写入显卡状态并按文本实测最小宽，保证完整显示、不出现省略号。"""
        if self._gpu_label.full_text() == text:
            return
        self._gpu_label.set_full_text(text)
        # 右侧留 8px 余量：状态栏永久控件与右边缘之间的间距
        need = self._gpu_label.fontMetrics().horizontalAdvance(text) + 8
        self._gpu_label.setMinimumWidth(need)
        self._gpu_label.setToolTip(text)

    def _on_gpu_label_ready(self, req: str, label: str) -> None:
        self._gpu_probe_inflight = False
        if self._closed or not self._alive[0]:
            return
        if req != (self._state.settings.device or "auto"):
            self._refresh_gpu(force=True)
            return
        self._last_gpu_device_req = req
        self._gpu_label_ready = True
        self.refresh_gpu(label or "当前设备：CPU")

    def _refresh_gpu(self, force: bool = False) -> None:
        """状态栏显卡文案：冷探针走后台线程，探明设备后不再周期性空转。"""
        req = self._state.settings.device or "auto"
        if not force:
            if self._gpu_label_ready and self._last_gpu_device_req == req:
                return
            if not self._gpu_refresh_needed():
                return
        # 若探针结果已在进程内缓存，直接同步更新，零阻塞
        if is_cuda_probe_cached() or req not in ("auto", "cuda"):
            try:
                self._last_gpu_device_req = req
                self._gpu_label_ready = True
                self.refresh_gpu(current_device_label(req))
            except Exception:
                pass
            return
        if not self._gpu_label.full_text():
            self.refresh_gpu("当前设备：检测中…")
        if self._gpu_probe_inflight:
            return
        self._gpu_probe_inflight = True
        QThreadPool.globalInstance().start(_GpuProbeWorker(req, self._gpu_probe_signals))

    def showEvent(self, event) -> None:  # noqa: N802
        """样式生效后重算侧栏按钮最小宽度（构造期字体与最终字体不同）。"""
        super().showEvent(event)
        for btn in getattr(self, "_nav_buttons", []):
            widest = max(btn.fontMetrics().horizontalAdvance(t) for t in btn.text().split("\n"))
            btn.setMinimumWidth(widest + 28)
        # 窗口句柄此时已创建，开启暗色标题栏（非 Win11 自动降级）
        apply_dark_title_bar(self)

    def raise_and_activate(self) -> None:
        """单实例唤起点：取消最小化 / 保持最大化，置前并激活窗口。

        第二个进程只发 ``ACTIVATE`` 后退出，主窗口借此回到前台；不做任何状态
        切换（不重读项目、不改播放），只是把既有窗口摆到用户面前。
        """
        if self.isMinimized():
            was_maximized = bool(self.windowState() & Qt.WindowMaximized)
            self.showNormal()
            if was_maximized:
                self.showMaximized()
        else:
            self.show()
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------------
    def closeEvent(self, event) -> None:  # noqa: N802
        self._closed = True
        self._alive[0] = False
        self._gpu_timer.stop()
        self._player.shutdown()
        try:
            self._models_page.shutdown()
        except Exception:  # noqa: BLE001
            log.debug("模型页停止下载失败", exc_info=True)
        # 先杀渲染子进程：避免关闭后子进程还在读合成中的 MIDI / 写 WAV。
        try:
            self._workspace.stop_render_jobs()
        except Exception:  # noqa: BLE001 - 关闭流程不应被清理异常打断
            log.debug("终止渲染子进程失败", exc_info=True)
        self._tm.shutdown()
        log.info("主窗口关闭，任务队列已停止")
        super().closeEvent(event)

    def _on_destroyed(self, *_args) -> None:
        self._closed = True
        self._alive[0] = False
        try:
            self._gpu_timer.stop()
        except RuntimeError:
            pass
