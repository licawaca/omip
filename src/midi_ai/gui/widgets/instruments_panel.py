"""左侧乐器与音轨管理面板（参考 NeuralNote 的 Instruments 面板）。

上半部分是文件列表与当前文件的转写操作；下半部分是当前文件的
**分离音轨**（来自 Demucs 分离），每条轨道都有：颜色标识 / 名称 /
时长与状态 / 音量 / M / S / ▶ / 迷你波形。

MIDI 乐器的混音与试听统一由顶部主播放栏承担（原曲 ↔ MIDI 比例、总音量），
左侧不再重复放一条 MIDI 轨道行，避免同一件事两个入口、也减少高频重绘。

状态（音量、静音、独奏）保存在面板内，切换文件、切换结果、新任务完成都不会
重置；只有用户再次操作才改变。MIDI 分轨的音量 / 静音 / 独奏仍保留在
``track_state`` 中，供混音源构建时读取。
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ...config import SEPARATION_MODEL_SHORT_LABELS, SEPARATION_MODELS
from ...core.separation import (
    PIANO_STEM_NOTE,
    STEM_DISPLAY,
    Stem,
    allowed_transcribe_sources,
    recommended_transcribe_source,
    stem_model_note,
)
from ..state import SEP_FAILED, ImportedFile, TranscriptionResult
from ..style import APP_FONT_METRICS, COLORS, TRACK_PALETTE
from .elided_label import ElidedLabel
from .waveform_view import WaveformView

_TRACK_PALETTE = list(TRACK_PALETTE)

# DAW 风格行内件尺寸：M / S 固定方钮（点亮前后零变化，绝不挤压音量滑块），
# 音量滑块统一固定宽度，保证多轨纵向严格对齐成列。
_STEM_BTN_W = 24
_STEM_BTN_H = 22
_VOL_WIDTH = 68
_NAME_WIDTH = 48
_INFO_WIDTH = 72

# 播放 / 暂停统一使用自绘矢量图标：⏸ / ⏸️ / ▶ 这类字符在 Windows 上会被
# 系统 Emoji 字体接管，渲染成蓝色渐变方块，与深色 UI 不搭。这里用 QPainter
# 画「居中纯白三角形」与「两条等宽纯白竖杠」，播放中再用按钮底色 / 边框高亮。
_MEDIA_ICON_SIZE = 14
_MEDIA_ICON_CACHE: dict[str, QIcon] = {}


def _media_icon(kind: str) -> QIcon:
    """绘制纯白扁平播放 / 暂停 / 下载矢量图标（2x 离屏像素，抗锯齿）。"""
    cached = _MEDIA_ICON_CACHE.get(kind)
    if cached is not None:
        return cached
    size = _MEDIA_ICON_SIZE
    dpr = 2.0
    pixmap = QPixmap(int(size * dpr), int(size * dpr))
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#d4d4d8"))
        if kind == "play":
            path = QPainterPath()
            path.moveTo(size * 0.30, size * 0.20)
            path.lineTo(size * 0.78, size * 0.50)
            path.lineTo(size * 0.30, size * 0.80)
            path.closeSubpath()
            painter.drawPath(path)
        elif kind == "pause":
            bar_w = size * 0.22
            gap = size * 0.20
            top = size * 0.22
            height = size * 0.56
            painter.drawRect(QRectF(size * 0.5 - gap - bar_w, top, bar_w, height))
            painter.drawRect(QRectF(size * 0.5 + gap, top, bar_w, height))
        elif kind == "download":
            pen = QPen(QColor("#d4d4d8"), 1.55)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            cx = size * 0.50
            # 向下箭头
            arrow = QPainterPath()
            arrow.moveTo(cx, size * 0.16)
            arrow.lineTo(cx, size * 0.64)
            arrow.moveTo(size * 0.28, size * 0.45)
            arrow.lineTo(cx, size * 0.67)
            arrow.lineTo(size * 0.72, size * 0.45)
            painter.drawPath(arrow)
            # 底部托盘
            tray = QPainterPath()
            tray.moveTo(size * 0.18, size * 0.68)
            tray.lineTo(size * 0.18, size * 0.84)
            tray.lineTo(size * 0.82, size * 0.84)
            tray.lineTo(size * 0.82, size * 0.68)
            painter.drawPath(tray)
        else:  # pragma: no cover - 防御性分支
            raise ValueError(f"未知图标：{kind}")
    finally:
        painter.end()
    icon = QIcon(pixmap)
    _MEDIA_ICON_CACHE[kind] = icon
    return icon


def _apply_media_button(btn: QPushButton, playing: bool,
                        play_tip: str, pause_tip: str) -> None:
    """统一刷新行内播放键的图标 / 选中态 / 悬停说明。"""
    btn.setChecked(playing)
    btn.setIcon(_media_icon("pause" if playing else "play"))
    btn.setIconSize(QSize(_MEDIA_ICON_SIZE, _MEDIA_ICON_SIZE))
    btn.setToolTip(pause_tip if playing else play_tip)


def _fit_button(btn: QPushButton, *extra: str, pad: int = 46) -> None:
    metrics = btn.fontMetrics()
    need = max([metrics.horizontalAdvance(t) for t in (btn.text(), *extra)] or [0])
    # 样式表字体在构造后才生效，这里留足余量避免「按默认字体量出的宽度」偏小；
    # ``pad`` 允许次要按钮（如全选）自行收紧内边距。
    btn.setMinimumWidth(int(need) + int(pad))


def _section_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("muted")
    label.setFixedHeight(18)
    return label


class InstrumentsPanel(QWidget):
    """文件列表 + 转写操作 / 分离音轨管理（MIDI 混音归顶部主播放栏）。"""

    fileSelected = Signal(int)
    originalPlayRequested = Signal(int)
    transcribeRequested = Signal(int)
    separateRequested = Signal(int)
    separationModelChanged = Signal(str)
    sourceChanged = Signal(int, str)
    exportRequested = Signal(int)

    stemVolumeChanged = Signal(int, str, float)
    stemMuteChanged = Signal(int, str, bool)
    stemSoloChanged = Signal(int, str, bool)
    stemPlayRequested = Signal(int, str)
    stemDownloadRequested = Signal(int, str)
    stemTranscribeRequested = Signal(int, str)
    stemWaveSeekRequested = Signal(int, str, float)
    stemSelectionChanged = Signal(int, str, bool)
    #: 批量勾选：index + 目标 key 列表（空列表 = 全部取消）
    stemSelectAllRequested = Signal(int, list)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._files: list[ImportedFile] = []
        self._active = -1
        # 与 _active 配对的文件路径：删除文件后同一个 index 会换歌
        self._active_path: object = None
        self._result: TranscriptionResult | None = None
        self._stems: list[Stem] = []
        # 状态按 (文件路径, 轨道 key) 保存：切换文件 / 结果 / 新任务完成都不重置
        self._track_state: dict[tuple[str, str], dict] = {}
        self._stem_state: dict[tuple[str, str], dict] = {}
        self._stem_rows: dict[str, dict[str, QWidget]] = {}
        self._file_rows: dict[int, QLabel] = {}
        # 文件行的播放键单独登记：播放中要原地切换成「⏸ 暂停」
        self._file_play_btns: dict[int, QPushButton] = {}
        self._stems_expanded = False
        # 当前正在播放的分离音轨 key（空 = 没有单轨在播）
        self._active_stem = ""
        # 当前设置使用的分离模型（用于展示准确的音轨说明）
        self._sep_model = "demucs_6s"

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        # ── 文件列表 ──
        root.addWidget(_section_label("文件"))
        self._file_list = QWidget(self)
        self._file_list_layout = QVBoxLayout(self._file_list)
        self._file_list_layout.setContentsMargins(0, 0, 0, 0)
        self._file_list_layout.setSpacing(2)
        root.addWidget(self._file_list)

        # ── 当前文件操作 ──
        action = QHBoxLayout()
        action.setSpacing(4)
        self._source_box = QComboBox(self)
        self._source_box.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._source_box.setMinimumContentsLength(6)
        self._source_box.setMinimumWidth(116)
        self._source_box.view().setMinimumWidth(216)
        self._source_box.setToolTip(
            "钢琴转写来源（需先分离音轨：6 轨支持「钢琴 / 钢琴+其他」，4 轨支持「其他」）"
        )
        self._source_box.currentIndexChanged.connect(self._on_source_index)
        action.addWidget(self._source_box, 1)
        self._btn_transcribe = QPushButton("开始转写", self)
        self._btn_transcribe.setObjectName("primary")
        _fit_button(self._btn_transcribe, "转写中…", pad=34)
        self._btn_transcribe.clicked.connect(self._on_transcribe)
        action.addWidget(self._btn_transcribe)
        root.addLayout(action)

        action2 = QHBoxLayout()
        action2.setSpacing(4)
        self._btn_separate = QPushButton("分离音轨", self)
        _fit_button(self._btn_separate, "重新分离", "分离中…", pad=30)
        self._btn_separate.clicked.connect(self._on_separate)
        action2.addWidget(self._btn_separate)

        # 分离模型下拉框：紧邻「分离音轨」，取代原先「导出 MIDI」的位置；
        # 切换后自动持久化到 settings.json，并与「模型」页保持同步。
        self._sep_model_box = QComboBox(self)
        self._sep_model_box.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._sep_model_box.setMinimumContentsLength(5)
        self._sep_model_box.setMinimumWidth(100)
        self._sep_model_box.view().setMinimumWidth(156)
        for key, full_label, _model_name, _tier in SEPARATION_MODELS:
            short_label = SEPARATION_MODEL_SHORT_LABELS.get(key, full_label)
            self._sep_model_box.addItem(short_label, key)
            idx = self._sep_model_box.count() - 1
            self._sep_model_box.setItemData(idx, full_label, Qt.ItemDataRole.ToolTipRole)
        self._sep_model_box.setToolTip(
            "选择音轨分离模型（修改后自动保存，下次打开保持不变）"
        )
        self._sep_model_box.currentIndexChanged.connect(self._on_sep_model_index)
        action2.addWidget(self._sep_model_box, 1)

        # 「导出 MIDI」移到最右侧，与上方「开始转写」等宽右对齐。
        self._btn_export = QPushButton("导出 MIDI", self)
        _fit_button(self._btn_export, pad=34)
        right_btn_w = max(
            self._btn_transcribe.minimumWidth(), self._btn_export.minimumWidth()
        )
        self._btn_transcribe.setMinimumWidth(right_btn_w)
        self._btn_export.setMinimumWidth(right_btn_w)
        self._btn_export.clicked.connect(self._on_export)
        action2.addWidget(self._btn_export)
        root.addLayout(action2)

        # 红字报错 / 状态提示：Ignored + ElideRight，完整内容进 tooltip。
        # 长异常栈 / URL 不再把左面板撑宽或把文字挤成窄竖条。
        self._status = ElidedLabel("")
        self._status.setObjectName("muted")
        root.addWidget(self._status)

        # ── 轨道区（滚动） ──
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._container = QWidget(self._scroll)
        self._container_layout = QVBoxLayout(self._container)
        self._container_layout.setContentsMargins(0, 0, 0, 0)
        self._container_layout.setSpacing(4)
        self._scroll.setWidget(self._container)
        root.addWidget(self._scroll, 1)

        self._btn_stems = QPushButton(self._stems_button_text(), self._container)
        _fit_button(self._btn_stems, "▸ 分离结果（4 条音轨）")
        self._btn_stems.setCheckable(True)
        self._btn_stems.setChecked(False)
        self._btn_stems.setToolTip("展开 / 收起分离音轨列表（点击后勾选要试听的音轨）")
        self._btn_stems.toggled.connect(self._on_toggle_stems)

        # 「全选 / 取消全选」扁平文字按钮：与「分离结果」同一行右侧对齐，
        # 点击只就地改勾选态（绝不重建音轨行）。
        self._btn_select_all = QPushButton("全选", self._container)
        self._btn_select_all.setObjectName("selectAllBtn")
        # 标题栏右侧的次要按钮：横向 Maximum，避免布局把多余宽度分给它，
        # 从而撑掉「分离结果」标题的空间。
        self._btn_select_all.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        _fit_button(self._btn_select_all, "取消全选", pad=18)
        self._btn_select_all.setEnabled(False)
        self._btn_select_all.setToolTip("一次性勾选 / 清空全部分离音轨")
        self._btn_select_all.clicked.connect(self._on_select_all_clicked)
        # 逐条勾选变化时同步「全选 / 取消全选」文案（只刷文字，不重建行）
        self.stemSelectionChanged.connect(
            lambda *_args: self._refresh_select_all_button()
        )

        stems_header = QHBoxLayout()
        stems_header.setContentsMargins(0, 0, 0, 0)
        stems_header.setSpacing(6)
        stems_header.addWidget(self._btn_stems, 1)
        stems_header.addWidget(self._btn_select_all)
        self._container_layout.addLayout(stems_header)

        self._stem_list = QWidget(self._container)
        self._stem_list_layout = QVBoxLayout(self._stem_list)
        self._stem_list_layout.setContentsMargins(0, 0, 0, 0)
        self._stem_list_layout.setSpacing(2)
        self._stem_list.setVisible(False)
        self._container_layout.addWidget(self._stem_list)
        self._container_layout.addStretch(1)

        # 底部完整提示区放在滚动容器外正下方，并设 Ignored 水平策略：
        # 6 轨展开出现滚动条时也始终完整自动换行、绝不被右边缘裁切，也不撑宽窗口。
        self._stem_note = QLabel("", self)
        self._stem_note.setObjectName("muted")
        self._stem_note.setWordWrap(True)
        self._stem_note.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self._stem_note.setContentsMargins(2, 4, 2, 0)
        root.addWidget(self._stem_note)

    # ------------------------------------------------------------------
    # 对外：文件 / 结果 / 音轨
    # ------------------------------------------------------------------
    def set_files(self, files: list[ImportedFile]) -> None:
        self._files = list(files)
        self._rebuild_file_list()
        if self._active >= len(self._files):
            self._active = len(self._files) - 1
        self._active_path = self._files[self._active].path if 0 <= self._active < len(self._files) else None
        self._rebuild()

    def set_active_index(self, index: int) -> None:
        # 只比较 index 不够：删除文件后同一个 index 会指向另一首歌，
        # 必须连同「这个 index 对应哪个文件」一起比较才不会残留旧行。
        path = self._files[index].path if 0 <= index < len(self._files) else None
        if index == self._active and path == self._active_path:
            return
        self._active = index
        self._active_path = path
        self._rebuild()

    def active_index(self) -> int:
        return self._active

    def current_item(self) -> ImportedFile | None:
        if 0 <= self._active < len(self._files):
            return self._files[self._active]
        return None

    def set_result(self, result: TranscriptionResult | None) -> None:
        """绑定当前转写结果。

        左侧不再渲染 MIDI 乐器行，只需保留结果本身供状态查询与波形 / 播放使用。
        """
        self._result = result

    def set_stems(self, stems: list[Stem]) -> None:
        """绑定分离结果。

        高频调用（勾选、音量 / M / S、状态文本、播放图标）传入的往往是同一批
        Stem，此时**只做原地属性刷新**，不销毁重建整排行；只有音轨集合真正
        变化（切换歌曲、重新分离出新路径）才走 ``_rebuild_stems``。
        """
        new = list(stems)
        same = (
            bool(self._stem_rows)
            and len(new) == len(self._stems)
            and all(
                a.key == b.key and str(a.path) == str(b.path)
                for a, b in zip(new, self._stems)
            )
        )
        self._stems = new
        if same:
            self._refresh_stem_rows()
            return
        self._rebuild_source_box()
        self._rebuild_stems()

    def set_separation_model(self, model_key: str) -> None:
        """同步当前设置的分离模型、工作台下拉框并刷新音轨说明。"""
        valid = {k for k, *_ in SEPARATION_MODELS}
        chosen = str(model_key or "demucs")
        if chosen not in valid:
            chosen = "demucs"
        self._sep_model = chosen
        idx = self._sep_model_box.findData(chosen)
        if idx >= 0 and self._sep_model_box.currentIndex() != idx:
            self._sep_model_box.blockSignals(True)
            try:
                self._sep_model_box.setCurrentIndex(idx)
            finally:
                self._sep_model_box.blockSignals(False)
        full_label = next(
            (lbl for k, lbl, *_ in SEPARATION_MODELS if k == chosen), chosen
        )
        self._sep_model_box.setToolTip(
            f"当前分离模型：{full_label}\n修改后自动保存，下次打开保持不变"
        )
        self._stem_note.setText(stem_model_note(self._sep_model, self._stems))

    def _refresh_stem_rows(self) -> None:
        """音轨集合未变时的轻量刷新：文案 / 提示 / 勾选态就地更新。"""
        item = self.current_item()
        selected = item.selected_stems if item is not None else []
        self._btn_stems.setText(self._stems_button_text())
        self._btn_stems.setEnabled(bool(self._stems))
        self._stem_note.setText(stem_model_note(self._sep_model, self._stems))
        self._stem_list.setVisible(self._stems_expanded and bool(self._stems))
        for stem in self._stems:
            row = self._stem_rows.get(stem.key)
            if row is None:
                continue
            # 中间列显示**转写状态**（未转写 / N 音符 / 转写失败），原始时长
            # 等完整信息放 tooltip；正在转写的行不覆盖，避免被「未转写」回刷。
            if not row.get("running"):
                status = self._stem_status_text(item, stem)
                row["info"].set_full_text(status)
                row["status"] = status
            row["holder"].setToolTip(
                f"{row.get('tip', stem.name)}\n{row.get('status', '')}".rstrip()
            )
            check = row.get("check")
            if isinstance(check, QCheckBox) and check.isChecked() != (
                stem.key in selected
            ):
                check.blockSignals(True)
                check.setChecked(stem.key in selected)
                check.blockSignals(False)
        self._refresh_select_all_button()

    # ------------------------------------------------------------------
    # 全选 / 取消全选（就地改勾选态，不重建音轨行）
    # ------------------------------------------------------------------
    def _selected_keys(self) -> set[str]:
        item = self.current_item()
        return set(item.selected_stems) if item is not None else set()

    def _all_stems_selected(self) -> bool:
        """按 **复选框实际状态** 判定，而不是读 ``ImportedFile.selected_stems``。

        面板自身的 ``stemSelectionChanged`` 槽先于工作区连接、DirectConnection
        下先执行；若这里读模型集合，手动逐条勾选时读到的是工作区尚未写入的旧值，
        按钮文案会停留在「全选」。UI 勾选态是即时的唯一真相源。
        """
        stems = list(self._stems)
        if not stems or len(self._stem_rows) != len(stems):
            return False
        for stem in stems:
            row = self._stem_rows.get(stem.key)
            check = row.get("check") if row else None
            if not isinstance(check, QCheckBox) or not check.isChecked():
                return False
        return True

    def _refresh_select_all_button(self) -> None:
        has_stems = bool(self._stems)
        self._btn_select_all.setEnabled(has_stems)
        self._btn_select_all.setText("取消全选" if self._all_stems_selected() else "全选")

    def _on_select_all_clicked(self) -> None:
        """一键全选或全不选：只发一条批量信号，绝不触发 _rebuild_stems。

        勾选集合由面板先就地写入当前 ``ImportedFile``（保持控件状态即时正确），
        再发 ``stemSelectAllRequested`` 让工作区同步波形目标；工作区不再重建音轨行。
        """
        if not self._stems:
            return
        want_all = not self._all_stems_selected()
        keys = [stem.key for stem in self._stems] if want_all else []
        item = self.current_item()
        if item is not None:
            item.selected_stems = sorted(keys)
        self._refresh_stem_rows()
        self.stemSelectAllRequested.emit(self._active, keys)

    def set_separating(self, separating: bool, has_result: bool | None = None) -> None:
        """刷新分离按钮。

        状态来自**当前选中歌曲**（由工作区传入），因此切歌时按钮不会继承
        别的歌曲的「分离中」；已有结果的歌曲再点会走「重新分离」确认流程。
        """
        self._btn_separate.setEnabled(not separating)
        self._sep_model_box.setEnabled(not separating)
        if separating:
            text = "分离中…"
        elif has_result:
            text = "重新分离"
        else:
            text = "分离音轨"
        if self._btn_separate.text() != text:
            self._btn_separate.setText(text)
        tip = (
            "正在分离音轨，可等待完成或到任务页取消"
            if separating
            else "对该音频执行 Demucs 音轨分离（已有结果会先确认）"
        )
        self._btn_separate.setToolTip(tip)

    def set_transcribing(self, running: bool, text: str = "") -> None:
        """转写按钮的运行态：禁用 + 文案，由任务状态机驱动。

        只允许一个入口表达「正在转写」，不用额外的重复状态控件。
        """
        self._btn_transcribe.setEnabled(not running)
        label = "转写中…" if running else "开始转写"
        if self._btn_transcribe.text() != label:
            self._btn_transcribe.setText(label)
        self._btn_transcribe.setToolTip(
            text or ("正在转写，可等待完成或到任务页取消" if running
                     else "用所选模型转写当前音频 / 音轨为 MIDI")
        )

    def set_status(self, text: str, kind: str = "muted") -> None:
        self._status.set_full_text(text)
        if self._status.objectName() != kind:
            self._status.setObjectName(kind)
            self._status.style().unpolish(self._status)
            self._status.style().polish(self._status)

    def set_play_state(self, index: int, playing: bool) -> None:
        row = self._file_rows.get(index)
        if row is not None:
            row.setText("● 播放中" if playing else "")

    def set_file_play_state(self, index: int, playing: bool) -> None:
        """文件行播放键：矢量 ▶ / ⏸ 切换（再次点击原地暂停）。"""
        self.set_play_state(index, playing)
        btn = self._file_play_btns.get(index)
        if btn is None:
            return
        _apply_media_button(
            btn, playing, "只播放原曲", "暂停原曲播放"
        )

    def set_stem_play_state(self, key: str, playing: bool) -> None:
        """分离音轨行播放键：矢量 ▶ / ⏸ 切换。"""
        row = self._stem_rows.get(key)
        btn = row.get("play") if row else None
        if isinstance(btn, QPushButton):
            _apply_media_button(
                btn, playing, "只播放该音轨", "暂停该音轨"
            )

    def set_active_stem(self, key: str) -> None:
        """高亮当前正在播放的分离音轨（空字符串 = 没有单轨在播）。

        左侧必须有明确的选中态：用户点了「只播放贝斯」之后，要能一眼看出
        当前播放对象，而不是只能靠顶部那行小字。
        """
        self._active_stem = key or ""
        for stem_key, row in self._stem_rows.items():
            holder = row.get("holder")
            if holder is None:
                continue
            name = "trackRowActive" if stem_key == self._active_stem else "trackRow"
            if holder.objectName() != name:
                holder.setObjectName(name)
                holder.style().unpolish(holder)
                holder.style().polish(holder)

    def active_stem(self) -> str:
        return self._active_stem

    # ------------------------------------------------------------------
    # 状态存取
    # ------------------------------------------------------------------
    def _file_key(self, item: ImportedFile | None) -> str:
        return str(item.path) if item is not None else ""

    def _state_for(self, item: ImportedFile | None, key: str, store: dict) -> dict:
        return dict(store.get((self._file_key(item), key),
                              {"volume": 1.0, "muted": False, "solo": False}))

    def track_state(self, key: str, index: int | None = None) -> dict:
        item = self.current_item() if index is None else (
            self._files[index] if 0 <= index < len(self._files) else None
        )
        return self._state_for(item, key, self._track_state)

    def stem_state(self, key: str, index: int | None = None) -> dict:
        item = self.current_item() if index is None else (
            self._files[index] if 0 <= index < len(self._files) else None
        )
        return self._state_for(item, key, self._stem_state)

    def set_track_state(self, key: str, volume: float | None = None,
                        muted: bool | None = None, solo: bool | None = None,
                        index: int | None = None) -> None:
        item = self.current_item() if index is None else (
            self._files[index] if 0 <= index < len(self._files) else None
        )
        if item is None:
            return
        state = self._track_state.setdefault(
            (self._file_key(item), key), {"volume": 1.0, "muted": False, "solo": False}
        )
        if volume is not None:
            state["volume"] = max(0.0, min(1.0, float(volume)))
        if muted is not None:
            state["muted"] = bool(muted)
        if solo is not None:
            state["solo"] = bool(solo)

    def set_stem_state(self, key: str, volume: float | None = None,
                       muted: bool | None = None, solo: bool | None = None,
                       index: int | None = None) -> None:
        item = self.current_item() if index is None else (
            self._files[index] if 0 <= index < len(self._files) else None
        )
        if item is None:
            return
        state = self._stem_state.setdefault(
            (self._file_key(item), key), {"volume": 1.0, "muted": False, "solo": False}
        )
        if volume is not None:
            state["volume"] = max(0.0, min(1.0, float(volume)))
        # 同一音轨 M / S 严格互斥：激活其一时另一个必然关闭；不同音轨之间
        # 仍允许多条同时 M 或多条同时 S。这里只改状态并同步按钮，绝不重建行。
        if muted is not None:
            state["muted"] = bool(muted)
            if state["muted"]:
                state["solo"] = False
        if solo is not None:
            state["solo"] = bool(solo)
            if state["solo"]:
                state["muted"] = False
        row = self._stem_rows.get(key)
        if row is not None:
            self._apply_row_state(row, state)

    @staticmethod
    def _apply_row_state(row: dict[str, QWidget], state: dict) -> None:
        vol = row.get("vol")
        want_vol = int(round(state["volume"] * 100))
        if isinstance(vol, QSlider) and vol.value() != want_vol:
            vol.blockSignals(True)
            try:
                vol.setValue(want_vol)
            finally:
                vol.blockSignals(False)
        for field, key_name in (("mute", "muted"), ("solo", "solo")):
            btn = row.get(field)
            want = bool(state[key_name])
            if isinstance(btn, (QPushButton, QCheckBox)) and btn.isChecked() != want:
                btn.blockSignals(True)
                try:
                    btn.setChecked(want)
                finally:
                    btn.blockSignals(False)

    # ------------------------------------------------------------------
    # 重建
    # ------------------------------------------------------------------
    def _rebuild_file_list(self) -> None:
        while self._file_list_layout.count():
            item = self._file_list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._file_rows.clear()
        self._file_play_btns.clear()
        for index, file_item in enumerate(self._files):
            row = QWidget(self._file_list)
            # 选中态：切歌时用户必须一眼看出当前编辑 / 播放的是哪首
            row.setObjectName("fileRowActive" if index == self._active else "fileRow")
            layout = QHBoxLayout(row)
            layout.setContentsMargins(4, 2, 4, 2)
            layout.setSpacing(6)
            dot = QLabel(row)
            dot.setFixedSize(8, 8)
            dot.setStyleSheet(
                f"background-color: {COLORS['accent']}; border-radius: 4px;"
            )
            layout.addWidget(dot)
            # 歌名标签水平伸展填满中间剩余空间（stretch=1），右端省略（ElideRight）
            # + tooltip 全文。reserve_space=False：让布局的 stretch 决定宽度，
            # 不再把槽宽锁死在 96px（那会让播放键偏左、右侧留大片空白）。
            name = ElidedLabel(file_item.display_name, row, reserve_space=False)
            name.setToolTip(f"{file_item.display_name}\n{file_item.path}")
            name.setMinimumWidth(96)
            layout.addWidget(name, 1)
            # 状态标签（● 播放中）放在播放键左侧，播放键固定为行尾最后一件，
            # 从而与下方各分离音轨行的播放键右缘对齐。
            state = QLabel("")
            state.setObjectName("muted")
            state.setMinimumWidth(
                APP_FONT_METRICS.horizontalAdvance("● 播放中") + 6
            )
            state.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            layout.addWidget(state)
            # 「原曲」行播放键：只播放该文件的原曲音频（MIDI 不出声）。
            # 纯矢量图标（无 Emoji 字符），固定尺寸与音轨行播放键一致。
            play = QPushButton(row)
            play.setObjectName("filePlayBtn")
            play.setCheckable(True)
            play.setFixedSize(32, 22)
            # 立即给初始 ▶ 矢量图标，避免「未播放 = 无图标」的空按钮
            _apply_media_button(
                play, False,
                f"只播放原曲 {file_item.display_name}", "暂停原曲播放",
            )
            play.clicked.connect(
                lambda _c, i=index: self.originalPlayRequested.emit(i)
            )
            layout.addWidget(play)
            self._file_rows[index] = state
            self._file_play_btns[index] = play
            row.setCursor(Qt.CursorShape.PointingHandCursor)
            row.mousePressEvent = lambda _e, i=index: self.fileSelected.emit(i)
            self._file_list_layout.addWidget(row)

    def _rebuild_source_box(self) -> None:
        item = self.current_item()
        allowed = allowed_transcribe_sources(self._stems)
        current_source = item.selected_source if item else ""
        self._source_box.blockSignals(True)
        self._source_box.clear()
        if not allowed:
            self._source_box.addItem("请先分离音轨", "")
            self._source_box.setItemData(
                0,
                "请先点击下方「分离音轨」提取钢琴声部，完成后即可选择转写来源",
                Qt.ItemDataRole.ToolTipRole,
            )
            if item is not None and item.selected_source not in ("", "original"):
                item.selected_source = ""
        else:
            for key in allowed:
                if key == "piano+other":
                    self._source_box.addItem("分离：钢琴+其他（防漏音）", "piano+other")
                    self._source_box.setItemData(
                        self._source_box.count() - 1,
                        "把 6 轨分离的「钢琴」与「其他」合起来转写，去掉鼓/贝斯/人声/吉他，同时找回被分进其他轨的弱音与高音",
                        Qt.ItemDataRole.ToolTipRole,
                    )
                elif key == "piano":
                    self._source_box.addItem("分离：钢琴", "piano")
                    self._source_box.setItemData(
                        self._source_box.count() - 1,
                        "仅转写 6 轨分离出的独立「钢琴」轨",
                        Qt.ItemDataRole.ToolTipRole,
                    )
                elif key == "other":
                    self._source_box.addItem("分离：其他", "other")
                    self._source_box.setItemData(
                        self._source_box.count() - 1,
                        "4 轨分离的钢琴声在「其他」轨里，将直接转写该音轨",
                        Qt.ItemDataRole.ToolTipRole,
                    )
                else:
                    self._source_box.addItem(
                        f"分离：{STEM_DISPLAY.get(key, key)}", key
                    )
            if current_source not in allowed:
                current_source = recommended_transcribe_source(self._stems)
                if item is not None:
                    item.selected_source = current_source
            for i in range(self._source_box.count()):
                if self._source_box.itemData(i) == current_source:
                    self._source_box.setCurrentIndex(i)
                    break
        self._source_box.blockSignals(False)

    def _rebuild(self) -> None:
        self._refresh_file_highlight()
        self._rebuild_source_box()
        self._rebuild_stems()

    def _refresh_file_highlight(self) -> None:
        """只改选中态样式，不重建整行（切歌不能卡）。"""
        for index in range(self._file_list_layout.count()):
            widget = self._file_list_layout.itemAt(index).widget()
            if widget is None:
                continue
            name = "fileRowActive" if index == self._active else "fileRow"
            if widget.objectName() != name:
                widget.setObjectName(name)
                widget.style().unpolish(widget)
                widget.style().polish(widget)

    def _clear_layout(self, layout: QVBoxLayout, rows: dict) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        rows.clear()

    def _make_row(self, parent: QWidget, name: str, info: str, color: str,
                  key: str, tip: str,
                  wave: bool = False,
                  select: bool = False,
                  name_width: int = _NAME_WIDTH,
                  info_width: int = _INFO_WIDTH) -> dict[str, QWidget]:
        holder = QWidget(parent)
        # 行内空间分配（用户要求「重新分配行内空间」）：
        # 有波形的分轨行做成**两行**——第一行放控制件，第二行放整宽波形。
        # 之前所有控件挤在一行，波形被压到 2px 完全看不见。
        outer = QVBoxLayout(holder)
        # 右外边距与文件行一致（4px），保证两行播放键右缘像素对齐。
        outer.setContentsMargins(2, 1, 4, 1)
        outer.setSpacing(2)

        row = QHBoxLayout()
        row.setSpacing(2)
        outer.addLayout(row)

        swatch = QLabel(holder)
        swatch.setFixedSize(8, 8)
        swatch.setStyleSheet(
            f"background-color: {color}; border-radius: 3px;"
        )
        row.addWidget(swatch)

        check = None
        if select:
            check = QCheckBox(holder)
            # 勾选框必须走 rowMiniBtn 样式并给足最小宽度：之前用
            # setFixedWidth(16) 且没有 objectName，右侧边框被裁成「[」形。
            check.setObjectName("rowMiniBtn")
            check.setMinimumWidth(20)
            check.setToolTip(f"把 {name} 加入/移出音轨试听")
            row.addWidget(check)

        # reserve_space=True：音轨行的名称 / 信息需要真实占位，否则会被后面的
        # 控件完全遮住（用户截图红圈 1 的位置）。
        # 宽度按「最长要显示的内容」给：名称 2 个汉字（人声/其他/贝斯/鼓），
        # 信息是状态（转写中…）或时长（20s）。
        name_label = ElidedLabel(name, holder, marquee=True, reserve_space=True)
        name_label.setMinimumWidth(name_width)
        name_label.set_clip(True)
        name_label.setToolTip(tip)
        row.addWidget(name_label)

        info_label = ElidedLabel(info, holder, reserve_space=True)
        info_label.setObjectName("muted")
        info_label.setMinimumWidth(info_width)
        info_label.set_clip(True)
        info_label.setToolTip(info)
        row.addWidget(info_label)

        # 控制件统一靠右：无论有没有波形，都在信息槽之后留白，把
        # vol / M / S / play 整体推到行尾，让 play 键落在行右缘，
        # 与左侧「原曲」行的播放键右缘对齐。
        row.addStretch(1)

        vol = QSlider(Qt.Orientation.Horizontal, holder)
        vol.setRange(0, 100)
        vol.setValue(100)
        # 统一固定宽度：4 条音轨的滑块 / M / S / ▶ 才能纵向严格对齐成列，
        # 且切换 M/S 时不会因尺寸变化挤压滑块。
        vol.setFixedWidth(_VOL_WIDTH)
        vol.setToolTip(f"{name} 音量（%）")
        row.addWidget(vol)

        # DAW 风格 M / S：可切换方钮（setCheckable），只显示单字母；
        # 不再使用勾选框（无 ✓、无 indicator）。固定 24×22，点亮前后零变化。
        mute = QPushButton("M", holder)
        mute.setObjectName("stemMuteBtn")
        mute.setCheckable(True)
        mute.setFixedSize(_STEM_BTN_W, _STEM_BTN_H)
        mute.setToolTip(f"静音 {name}（不重启播放）")
        row.addWidget(mute)

        solo = QPushButton("S", holder)
        solo.setObjectName("stemSoloBtn")
        solo.setCheckable(True)
        solo.setFixedSize(_STEM_BTN_W, _STEM_BTN_H)
        solo.setToolTip(f"独奏 {name}（不重启播放）")
        row.addWidget(solo)

        play = QPushButton(holder)
        play.setObjectName("rowMiniBtn")
        play.setCheckable(True)
        # 与文件行播放键同尺寸（32x22），纯矢量图标，避免 Emoji 方块。
        play.setFixedSize(32, 22)
        # 初始 ▶ 矢量图标，与文件行播放键一致
        _apply_media_button(play, False, f"只播放 {name}", "暂停该音轨")
        row.addWidget(play)

        wv = None
        download = None
        if wave:
            # 第二行左侧放整宽波形（高度 24px，可点击定位），右侧紧贴行尾放
            # 32×22 矢量下载键，与上方 32×22 播放键右缘严格对齐，绝不挤压第一行控制列。
            wave_row = QHBoxLayout()
            wave_row.setContentsMargins(0, 0, 0, 0)
            wave_row.setSpacing(4)
            wv = WaveformView(height=24, parent=holder)
            wv.setToolTip("点击定位该音轨播放位置")
            wv.seekRequested.connect(
                lambda frac, k=key: self.stemWaveSeekRequested.emit(self._active, k, frac)
            )
            wave_row.addWidget(wv, 1)

            download = QPushButton(holder)
            download.setObjectName("rowMiniBtn")
            download.setFixedSize(32, 22)
            download.setIcon(_media_icon("download"))
            download.setIconSize(QSize(_MEDIA_ICON_SIZE, _MEDIA_ICON_SIZE))
            download.setToolTip(f"下载「{name}」音轨（另存为 WAV / FLAC / MP3 / OGG）")
            download.clicked.connect(
                lambda _c, k=key: self.stemDownloadRequested.emit(self._active, k)
            )
            wave_row.addWidget(download)
            outer.addLayout(wave_row)

        widgets = {
            "holder": holder, "swatch": swatch, "check": check,
            "name": name_label, "info": info_label,
            "vol": vol, "mute": mute, "solo": solo,
            "play": play, "download": download, "wave": wv,
            # 转写状态文案与「正在转写」标记：轻量刷新时按模型重算，
            # 但不得覆盖任务进行中的「转写中…」。
            "status": info, "running": False, "tip": tip,
        }

        vol.valueChanged.connect(
            lambda value, k=key: self.stemVolumeChanged.emit(self._active, k, value / 100.0)
        )
        mute.toggled.connect(
            lambda checked, k=key: self.stemMuteChanged.emit(self._active, k, checked)
        )
        solo.toggled.connect(
            lambda checked, k=key: self.stemSoloChanged.emit(self._active, k, checked)
        )
        play.clicked.connect(
            lambda _c, k=key: self.stemPlayRequested.emit(self._active, k)
        )
        vol.valueChanged.connect(
            lambda value, k=key: self.set_stem_state(k, volume=value / 100.0))
        mute.toggled.connect(
            lambda checked, k=key: self.set_stem_state(k, muted=checked))
        solo.toggled.connect(
            lambda checked, k=key: self.set_stem_state(k, solo=checked))
        if check is not None:
            check.toggled.connect(
                lambda checked, k=key: self.stemSelectionChanged.emit(
                    self._active, k, checked)
            )
        holder.setToolTip(f"{tip}\n{info}".rstrip())
        return widgets

    def _stem_status_text(self, item: ImportedFile | None, stem: Stem) -> str:
        """音轨行的转写状态文案（与工作区 ``_update_stem_statuses`` 一致）。"""
        if item is not None:
            done = [r for r in item.results if r.source == stem.key]
            if done:
                return f"{done[-1].final_note_count} 音符"
            if item.transcription_states.get(stem.key) == SEP_FAILED:
                return "转写失败"
        return "未转写"

    def _stems_button_text(self) -> str:
        arrow = "▾" if self._stems_expanded else "▸"
        count = len(self._stems)
        if not count:
            return f"{arrow} 分离结果（0）"
        return f"{arrow} 分离结果（{count} 条音轨）"

    def _rebuild_stems(self) -> None:
        self._clear_layout(self._stem_list_layout, self._stem_rows)
        item = self.current_item()
        # 这个按钮只是「展开 / 收起分离结果列表」，不是分离动作本身。
        # 之前叫「分离音轨（4）」容易被当成第二个分离入口，改成明确的
        # 列表标题 + 折叠箭头。
        self._btn_stems.setText(self._stems_button_text())
        self._btn_stems.setEnabled(bool(self._stems))
        # 提示始终显示（按当前模型或实际音轨动态更新），不再随分离结果出现/消失。
        self._stem_note.setText(stem_model_note(self._sep_model, self._stems))
        self._stem_list.setVisible(self._stems_expanded and bool(self._stems))
        for stem in self._stems:
            name = STEM_DISPLAY.get(stem.key, stem.key)
            # 中间列 = 转写状态（未转写 / N 音符 / 转写失败）；原始时长等
            # 完整信息放 tooltip，不再把浮点秒数截断显示。
            info = self._stem_status_text(item, stem)
            color = _TRACK_PALETTE[(len(self._stem_rows) + 1) % len(_TRACK_PALETTE)]
            row = self._make_row(
                self._stem_list, name, info, color, stem.key,
                f"{stem.name} · {stem.duration:.2f}s · {stem.sample_rate}Hz\n{info}",
                wave=True, select=True,
            )
            state = self.stem_state(stem.key)
            self._apply_row_state(row, state)
            check = row.get("check")
            selected = item.selected_stems if item is not None else []
            if isinstance(check, QCheckBox) and check.isChecked() != (stem.key in selected):
                # 阻断信号，避免「重建行 → 设勾选 → 又触发重建」的回环
                check.blockSignals(True)
                check.setChecked(stem.key in selected)
                check.blockSignals(False)
            self._stem_list_layout.addWidget(row["holder"])
            self._stem_rows[stem.key] = row
        self._refresh_select_all_button()

    def _on_toggle_stems(self, checked: bool) -> None:
        self._stems_expanded = bool(checked)
        self._stem_list.setVisible(self._stems_expanded and bool(self._stems))
        self._btn_stems.setText(self._stems_button_text())

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------
    def _on_source_index(self, idx: int) -> None:
        source = self._source_box.itemData(idx)
        if source:
            self.sourceChanged.emit(self._active, source)

    def _on_transcribe(self) -> None:
        self.transcribeRequested.emit(self._active)

    def _on_separate(self) -> None:
        self.separateRequested.emit(self._active)

    def _on_sep_model_index(self, idx: int) -> None:
        chosen = str(self._sep_model_box.itemData(idx) or "").strip()
        if chosen and chosen != self._sep_model:
            self._sep_model = chosen
            self._stem_note.setText(stem_model_note(self._sep_model, self._stems))
            self.separationModelChanged.emit(chosen)

    def _on_export(self) -> None:
        self.exportRequested.emit(self._active)

    # ------------------------------------------------------------------
    # 供工作区读取的便捷信息
    # ------------------------------------------------------------------
    def stem_rows(self) -> dict[str, dict[str, QWidget]]:
        return self._stem_rows

    def file_play_indices(self) -> list[int]:
        """当前文件行「▶ 原曲 / ⏸ 暂停」按钮对应的下标。"""
        return list(self._file_play_btns)

    def stem_wave(self, key: str):
        row = self._stem_rows.get(key)
        return row.get("wave") if row else None

    def set_stem_waveform(self, key: str, peaks) -> None:
        row = self._stem_rows.get(key)
        if row is not None:
            wave = row.get("wave")
            if wave is not None:
                wave.set_peaks(peaks)

    def set_stem_status(self, key: str, text: str, running: bool = False) -> None:
        row = self._stem_rows.get(key)
        if row is None:
            return
        row["running"] = bool(running)
        row["status"] = text
        info = row.get("info")
        if isinstance(info, ElidedLabel):
            info.set_full_text(text)
        elif isinstance(info, QLabel):
            info.setText(
                info.fontMetrics().elidedText(
                    text, Qt.TextElideMode.ElideRight, _INFO_WIDTH - 8
                )
            )
        base = str(row.get("tip") or "")
        row["holder"].setToolTip(f"{base}\n{text}".rstrip())

    def set_stem_playhead(self, key: str, frac: float) -> None:
        # 单独转写按钮已删除（统一走顶部「选择来源 → 开始转写」）。
        row = self._stem_rows.get(key)
        if row is not None:
            wave = row.get("wave")
            if wave is not None:
                wave.set_playhead(frac)

    def set_original_playhead(self, frac: float) -> None:
        # 原曲波形已移到右侧时间轴，这里保留空实现兼容旧调用
        return

    def reset_playheads(self) -> None:
        for row in self._stem_rows.values():
            wave = row.get("wave")
            if wave is not None:
                wave.set_playhead(-1)
