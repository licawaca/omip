"""顶部全局播放与混音控制栏（布局参考 NeuralNote 的顶部 transport）。

一栏集中：回到开头 / 播放暂停 / 停止 / 循环 / 当前时间 / 总时长 /
全局进度条 / 转写模型选择 / ORIG ↔ MIDI 混音 / 总音量 / 总静音。
（应用名只在左侧导航栏出现，顶部不再重复。）

设计要点（本次重构）：

- **只有一条混音滑块**：``ORIG ↔ MIDI`` 是原曲与 MIDI 的**相对比例**
  （0 = 只有原曲，1 = 只有 MIDI，中间等功率混合）。原先重复的「原曲音量 /
  MIDI 音量」两个滑块已删除，避免同一件事有两个入口。
- **总音量**（原名 MASTER）：所有播放源的最终输出增益，带悬停说明。
- **设置入口只保留左侧导航栏**，顶部重复的「设置」按钮已删除。
- 进度条点击任意位置立即跳转（``SeekSlider`` 内部实现），不要求按中小圆点；
  拖动时只更新预览，松开才正式跳转。
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from ..style import COLORS
from .piano_roll import format_time
from .seek_slider import SeekSlider

_POPUP_LABEL_ROLE = int(Qt.ItemDataRole.UserRole) + 10

_ENGINES = [
    (
        "transkun",
        "Transkun 2.0 · 钢琴主力",
        "Transkun 2.0 · 钢琴主力（显存约 1.5G / CPU 内存约 2G）",
        "钢琴主力：干净独奏与流行钢琴最准最快，内置免下载。\nGPU 显存约 1.5 GB；纯 CPU 约需 2.0 GB 运行内存。",
    ),
    (
        "aria_amt",
        "Aria-AMT · 复杂翻弹旗舰",
        "Aria-AMT · 复杂翻弹旗舰（显存约 2.5G / CPU 内存约 3G）",
        "复杂翻弹旗舰：百万真实录音训练，对网录翻弹、大混响与不同琴色更稳。\nGPU 显存约 2.0–2.5 GB；纯 CPU 约需 2.5–3.0 GB 运行内存（纯 CPU 较慢，建议独显）。",
    ),
]


class _EnginePopupDelegate(QStyledItemDelegate):
    """展开列表时展示带显存/CPU 内存的完整项，收起态保持紧凑不撑宽顶部栏。"""

    def initStyleOption(self, option, index) -> None:  # noqa: N802
        super().initStyleOption(option, index)
        popup_text = index.data(_POPUP_LABEL_ROLE)
        if popup_text:
            option.text = str(popup_text)

# 顶部播放控制栏统一使用自绘矢量图标：⏮ / 🔁 这类字符在 Windows 上会被
# 系统 Emoji 字体接管，渲染成蓝色渐变 Emoji，与整体深色 UI 完全不搭。
_ICON_SIZE = 16
_ICON_LINE = 1.5

# 矢量图标缓存：_on_state / _on_loop_toggled 每次都会调用 setIcon，
# 旧实现每帧重建 QPixmap+QPainterPath，是顶部栏高频重绘的来源之一。
_ICON_CACHE: dict[tuple[str, str, int], QIcon] = {}


def _arrow_head(painter: QPainter, tip, direction, length: float = 3.4) -> None:
    """在圆弧端点沿切线画一个箭头（两条短线）。"""
    ang = math.atan2(direction.y(), direction.x())
    for delta in (math.radians(150.0), math.radians(-150.0)):
        painter.drawLine(tip, tip + QPointF(
            length * math.cos(ang + delta),
            length * math.sin(ang + delta),
        ))


def _vector_icon(kind: str, color: str, size: int = _ICON_SIZE) -> QIcon:
    """绘制 1.5px 线宽的单色矢量图标（回到开头 / 播放 / 暂停 / 停止 / 循环）。"""
    cache_key = (kind, color, size)
    cached = _ICON_CACHE.get(cache_key)
    if cached is not None:
        return cached
    dpr = 2.0
    pixmap = QPixmap(int(size * dpr), int(size * dpr))
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(
            QColor(color), _ICON_LINE, Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin,
        ))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        c = size / 2.0
        if kind == "home":
            # 竖线 + 左指三角（回到开头）
            painter.drawLine(QPointF(3.5, 3.0), QPointF(3.5, size - 3.0))
            path = QPainterPath()
            path.moveTo(size - 4.5, 3.0)
            path.lineTo(6.5, c)
            path.lineTo(size - 4.5, size - 3.0)
            painter.drawPath(path)
        elif kind == "play":
            path = QPainterPath()
            path.moveTo(5.5, 3.0)
            path.lineTo(size - 4.5, c)
            path.lineTo(5.5, size - 3.0)
            path.closeSubpath()
            painter.drawPath(path)
        elif kind == "pause":
            painter.drawLine(QPointF(5.5, 3.0), QPointF(5.5, size - 3.0))
            painter.drawLine(
                QPointF(size - 5.5, 3.0), QPointF(size - 5.5, size - 3.0))
        elif kind == "stop":
            painter.drawRect(QRectF(4.0, 4.0, size - 8.0, size - 8.0))
        elif kind == "loop":
            # 两段圆弧各带一个箭头，形成循环
            r = 5.2
            rect = QRectF(c - r, c - r, 2.0 * r, 2.0 * r)
            for start, sweep in ((110.0, 200.0), (290.0, 200.0)):
                path = QPainterPath()
                path.arcMoveTo(rect, start)
                path.arcTo(rect, start, sweep)
                painter.drawPath(path)
                tip = path.currentPosition()
                _arrow_head(painter, tip, tip - path.pointAtPercent(0.94))
        else:  # pragma: no cover - 防御性分支
            raise ValueError(f"未知图标：{kind}")
    finally:
        painter.end()
    icon = QIcon(pixmap)
    _ICON_CACHE[cache_key] = icon
    return icon


class TransportBar(QWidget):
    """工作台顶部统一播放 / 混音控制栏。"""

    errorOccurred = Signal(str)
    engineChanged = Signal(str)
    # 播放 / 回到开头 / 停止：由工作台决定播放什么源
    playRequested = Signal()
    stopRequested = Signal()
    # 顶部进度条定位（0..1）：工作台用它同步卷帘与原曲波形的播放头
    seekFractionRequested = Signal(float)

    def __init__(self, player, parent: QWidget | None = None):
        super().__init__(parent)
        self._player = player
        self._updating = False
        self._duration = 0.0
        # 有活动文件即可点播放（不必先加载过音源）；音源缺失由播放器报错
        self._play_ready = False
        # 预览模式：顶部键不反映非混合播放状态（保持 ▶ 播放）。
        self._preview_mode = False
        # 分轨试听：顶部进度条不作为分轨控制器（原曲 / MIDI 单播仍可控）。
        self._stem_preview = False

        # 原先这里有「MIDI AI Studio」品牌标签，但 96px 槽位装不下整行文字
        # （被省略成「MIDI A…」），而且它只是重复左侧导航栏已有的应用名。
        # 用户明确要求删除（截图红圈标注），已移除。
        # 「回到开头 |<」也曾占一位，但它与「停止」同样是停止 + 归零，功能重复，
        # 一并移除；现在只保留 ▷ 播放 / □ 停止 / ↻ 循环 三个核心控制键。
        # 控制键全部改用自绘 1.5px 矢量图标（见 _vector_icon），
        # 不再使用 ⏮ 🔁 这类会被 Windows 渲染成蓝色 Emoji 的字符。

        self._btn_play = QPushButton("播放")
        self._btn_play.setIcon(_vector_icon("play", COLORS["text_muted"]))
        self._btn_play.setIconSize(QSize(_ICON_SIZE, _ICON_SIZE))
        self._btn_play.setObjectName("primary")
        self._btn_play.setFixedWidth(96)
        self._btn_stop = QPushButton()
        self._btn_stop.setIcon(_vector_icon("stop", COLORS["text_dim"]))
        self._btn_stop.setIconSize(QSize(_ICON_SIZE, _ICON_SIZE))
        self._btn_stop.setFixedWidth(40)
        self._btn_stop.setToolTip("停止播放并回到开头")
        self._btn_loop = QPushButton()
        self._btn_loop.setIcon(_vector_icon("loop", COLORS["text_dim"]))
        self._btn_loop.setIconSize(QSize(_ICON_SIZE, _ICON_SIZE))
        self._btn_loop.setObjectName("loopBtn")
        self._btn_loop.setCheckable(True)
        self._btn_loop.setFixedWidth(40)
        self._btn_loop.setToolTip("循环播放")

        self._time_label = QLabel("00:00.000 / 00:00.000")
        self._time_label.setObjectName("mono")
        # 固定宽度（而非最小宽度）保证毫秒数字每帧变化时 sizeHint 不变、
        # 不会触发整条顶部栏重新布局。余量取 +24：真机上字体可能回退到比
        # Cascadia Mono 更宽的等宽字体（实测部分机器 advance 大 6% 以上），
        # +8 会让首尾各被裁掉半个字符；+24 覆盖回退字体差，同时把外边距从
        # 12 收到 8 补回窄窗口余量，满足 1024px 最小窗口回归（P3）。
        self._time_label.setFixedWidth(
            self._time_label.fontMetrics().horizontalAdvance("00:00.000 / 00:00.000") + 24
        )
        self._time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._slider = SeekSlider()
        self._slider.setFixedHeight(22)
        self._slider.setToolTip("点击轨道任意位置立即跳转，或按住滑块拖动定位")

        self._engine_box = QComboBox()
        # 按字符数封顶而非跟最长条目撑宽，避免带上中文用途提示后撑破 1024px 最小宽度；
        # 208px 在真实 13px 雅黑下可完整展示全部「英文名 · 用途」，展开列表则按实测撑足。
        self._engine_box.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._engine_box.setMinimumContentsLength(10)
        for key, label, popup_label, tip in _ENGINES:
            self._engine_box.addItem(label, key)
            idx = self._engine_box.count() - 1
            self._engine_box.setItemData(idx, popup_label, _POPUP_LABEL_ROLE)
            self._engine_box.setItemData(idx, tip, Qt.ItemDataRole.ToolTipRole)
        self._engine_box.view().setItemDelegate(_EnginePopupDelegate(self._engine_box))
        self._engine_box.setMinimumWidth(208)
        self._engine_box.setMaximumWidth(236)
        self._fit_engine_popup_width()
        self._refresh_engine_tooltip()

        # ── 第二行：混音与总音量 ──
        self._mix_slider = QSlider(Qt.Orientation.Horizontal)
        self._mix_slider.setRange(0, 1000)
        self._mix_slider.setValue(int(player.mix() * 1000))
        self._mix_slider.setMinimumWidth(110)
        self._mix_slider.setToolTip(
            "原曲 ↔ MIDI 相对比例：左端只听原曲，右端只听 MIDI，中间两者混合。"
            "拖动即时生效，不中断播放。"
        )
        self._label_orig = QLabel("ORIG")
        self._label_orig.setObjectName("muted")
        self._label_midi = QLabel("MIDI")
        self._label_midi.setObjectName("muted")
        self._mix_label = QLabel("50 : 50")
        self._mix_label.setObjectName("mono")
        # 固定宽度按最宽的「100 : 0」计算并留 +20 余量：+4 在字体回退到
        # 更宽的等宽字体时会让「100 : 0」首尾各裁掉半个字符（用户截图反馈）。
        # 同时把顶部栏外边距从 12 收到 8、行内 addSpacing 从 10 收到 6，
        # 补回窄窗口余量，保证 1024px 最小窗口回归（P3）仍然通过。
        self._mix_label.setFixedWidth(
            self._mix_label.fontMetrics().horizontalAdvance("100 : 0") + 20
        )
        self._mix_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._mix_label.setToolTip("当前混音比例（原曲 : MIDI）")

        self._label_master = QLabel("总音量 MASTER")
        self._label_master.setObjectName("muted")
        self._label_master.setToolTip(
            "最终总输出音量：同时作用于原曲、分离音轨与 MIDI 合成，"
            "只改变整体响度，不改变「原曲 ↔ MIDI」的相对比例。"
        )

        self._master_vol = QSlider(Qt.Orientation.Horizontal)
        self._master_vol.setRange(0, 100)
        self._master_vol.setValue(int(player.master_volume() * 100))
        self._master_vol.setFixedWidth(76)
        self._master_vol.setToolTip("总音量：同时作用于原曲、分离音轨与 MIDI 合成")
        self._master_value = QLabel(f"{self._master_vol.value()}%")
        self._master_value.setObjectName("mono")
        self._master_value.setFixedWidth(
            self._master_value.fontMetrics().horizontalAdvance("100%") + 4
        )

        self._mute_master = QPushButton("静音")
        self._mute_master.setCheckable(True)
        self._mute_master.setMinimumWidth(
            self._mute_master.fontMetrics().horizontalAdvance("静音") + 30
        )
        self._mute_master.setToolTip("总输出静音（不重启播放）")

        row_main = QHBoxLayout()
        # 间距从 6 收到 4：1024px 窄窗口下给时间标签留出它需要的 273px，
        # 否则标签会被挤到 264px（按钮自带内边距，视觉上仍然舒适）。
        row_main.setSpacing(4)
        row_main.addWidget(self._btn_play)
        row_main.addWidget(self._btn_stop)
        row_main.addWidget(self._btn_loop)
        row_main.addWidget(self._time_label)
        row_main.addWidget(self._slider, 1)
        row_main.addWidget(self._engine_box)

        row_mix = QHBoxLayout()
        row_mix.setSpacing(4)
        row_mix.addWidget(QLabel("原曲 ↔ MIDI", self))
        row_mix.addWidget(self._label_orig)
        row_mix.addWidget(self._mix_slider, 1)
        row_mix.addWidget(self._label_midi)
        row_mix.addWidget(self._mix_label)
        row_mix.addSpacing(6)
        row_mix.addWidget(self._label_master)
        row_mix.addWidget(self._master_vol)
        row_mix.addWidget(self._master_value)
        row_mix.addWidget(self._mute_master)

        outer = QVBoxLayout(self)
        # 左右外边距 12 → 8：给两个放宽后的标签补回窄窗口余量（P3 1024px）。
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(4)
        outer.addLayout(row_main)
        outer.addLayout(row_mix)
        self.setObjectName("transportBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._btn_play.clicked.connect(self._toggle)
        self._btn_stop.clicked.connect(self._stop)
        self._btn_loop.toggled.connect(self._player.set_loop_enabled)
        self._btn_loop.toggled.connect(self._on_loop_toggled)
        self._slider.seekRequested.connect(self._on_seek_requested)
        self._engine_box.currentIndexChanged.connect(self._on_engine_index)
        self._master_vol.valueChanged.connect(self._set_master_vol)
        self._mute_master.toggled.connect(self._player.set_master_muted)
        self._mix_slider.valueChanged.connect(self._set_mix)
        self._player.positionChanged.connect(self._on_position)
        self._player.durationChanged.connect(self._on_duration)
        self._player.stateChanged.connect(self._on_state)
        self._player.errorOccurred.connect(self.errorOccurred.emit)

        self._on_state("stopped")
        self._update_mix_label()

    # ------------------------------------------------------------------
    def set_engine(self, engine: str) -> None:
        for i in range(self._engine_box.count()):
            if self._engine_box.itemData(i) == engine:
                if self._engine_box.currentIndex() != i:
                    self._engine_box.blockSignals(True)
                    try:
                        self._engine_box.setCurrentIndex(i)
                    finally:
                        self._engine_box.blockSignals(False)
                self._refresh_engine_tooltip()
                return

    def set_mix(self, value: float) -> None:
        self._mix_slider.setValue(int(round(max(0.0, min(1.0, value)) * 1000)))

    def mix(self) -> float:
        return self._mix_slider.value() / 1000.0

    def total_duration(self) -> float:
        """当前可用总时长：优先真实播放器时长，其次最近一次上报的时长。"""
        dur = float(self._player.duration() or 0.0)
        return dur if dur > 0 else float(self._duration or 0.0)

    # ------------------------------------------------------------------
    def _toggle(self) -> None:
        self.playRequested.emit()

    def _stop(self) -> None:
        self.stopRequested.emit()

    def _fit_engine_popup_width(self) -> None:
        """展开列表按实测完整文本（含显存/CPU 内存标注）撑足，避免弹出菜单截断。"""
        fm = self._engine_box.fontMetrics()
        widest = max(
            (
                fm.horizontalAdvance(
                    str(
                        self._engine_box.itemData(i, _POPUP_LABEL_ROLE)
                        or self._engine_box.itemText(i)
                    )
                )
                for i in range(self._engine_box.count())
            ),
            default=0,
        )
        if widest > 0:
            self._engine_box.view().setMinimumWidth(max(208, widest + 36))

    def _refresh_engine_tooltip(self) -> None:
        idx = self._engine_box.currentIndex()
        label = self._engine_box.itemText(idx) if idx >= 0 else ""
        tip = self._engine_box.itemData(idx, Qt.ItemDataRole.ToolTipRole) if idx >= 0 else ""
        if label and tip:
            self._engine_box.setToolTip(f"当前钢琴转写模型：{label}\n{tip}")
        else:
            self._engine_box.setToolTip("钢琴转写模型（作用于当前文件）")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._fit_engine_popup_width()

    def _on_engine_index(self, idx: int) -> None:
        self._refresh_engine_tooltip()
        engine = self._engine_box.itemData(idx)
        if engine:
            self.engineChanged.emit(engine)

    def _on_seek_requested(self, fraction: float) -> None:
        """点击 / 拖动顶部进度条：立即定位，不依赖是否加载过媒体。

        时长优先取真实播放器时长（原曲与 MIDI 的较大者），因此即使尚未
        开始播放，也能按时间轴比例定位到正确位置。
        """
        fraction = max(0.0, min(1.0, float(fraction)))
        total = self.total_duration()
        self.seekFractionRequested.emit(fraction)
        if total <= 0:
            return
        if self._stem_preview:
            # 分轨试听：顶部进度条不作为分轨控制器，只发定位信号
            self._set_time_text(
                f"{format_time(fraction * total)} / {format_time(total)}")
            return
        if not self._player.has_media:
            # 还没加载音源：只把位置记下来，由工作台同步播放头
            self._duration = total
            self._set_time_text(
                f"{format_time(fraction * total)} / {format_time(total)}")
            return
        self._player.seek(fraction * total)
        self._set_time_text(
            f"{format_time(fraction * total)} / {format_time(total)}")

    def _set_time_text(self, text: str) -> None:
        """只有文本真的变化才 setText，避免每帧无谓地通知布局重算。"""
        if self._time_label.text() != text:
            self._time_label.setText(text)

    def _set_master_vol(self, value: int) -> None:
        self._player.set_master_volume(value / 100.0)
        self._master_value.setText(f"{value}%")

    def _set_mix(self, value: int) -> None:
        self._player.set_mix(value / 1000.0)
        self._update_mix_label()

    def _update_mix_label(self) -> None:
        value = self._mix_slider.value() / 1000.0
        self._mix_label.setText(f"{int(round((1.0 - value) * 100))} : {int(round(value * 100))}")

    def _on_position(self, seconds: float) -> None:
        if self._preview_mode:
            # 分轨试听：顶部进度条不跟随分轨播放
            return
        total = self.total_duration()
        if not self._slider.is_seeking():
            if total > 0:
                self._slider.set_position_quietly(int(seconds / total * 1000))
            else:
                self._slider.set_position_quietly(0)
            self._set_time_text(f"{format_time(seconds)} / {format_time(total)}")

    def _on_duration(self, seconds: float) -> None:
        if self._preview_mode:
            return
        self._duration = max(float(seconds or 0.0), 0.0)
        total = self.total_duration()
        self._set_time_text(
            f"{format_time(self._player.position())} / {format_time(total)}"
        )

    def _on_state(self, state: str) -> None:
        # 预览模式（分轨试听）：顶部键保持「▶ 播放」，不变成「⏸ 暂停」
        playing = state == "playing" and not self._preview_mode
        enabled = self._play_ready or self._player.has_media
        self._btn_play.setEnabled(enabled)
        icon_color = COLORS["primary_fg"] if enabled else COLORS["text_muted"]
        self._btn_play.setIcon(
            _vector_icon("pause" if playing else "play", icon_color))
        self._btn_play.setText("暂停" if playing else "播放")

    def _on_loop_toggled(self, checked: bool) -> None:
        """循环开启时图标线条切换为强调色（按钮边框由 QSS 同步高亮）。"""
        self._btn_loop.setIcon(
            _vector_icon("loop", COLORS["accent"] if checked else COLORS["text_dim"]))

    def set_play_ready(self, ready: bool) -> None:
        """是否存在可播放的当前文件（决定播放键是否可点）。"""
        self._play_ready = bool(ready)
        self._on_state("playing" if self._player.is_playing else "stopped")

    def set_preview_mode(self, preview: bool) -> None:
        """预览模式：顶部键不反映非混合播放状态（保持 ▶ 播放）。"""
        self._preview_mode = bool(preview)
        self._on_state("playing" if self._player.is_playing else "stopped")

    def set_stem_preview(self, preview: bool) -> None:
        """分轨试听：顶部进度条不作为分轨控制器（原曲 / MIDI 单播仍可控）。"""
        self._stem_preview = bool(preview)

    def refresh(self) -> None:
        self._on_state("playing" if self._player.is_playing else "stopped")
