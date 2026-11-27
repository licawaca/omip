"""模型页：自定义模型目录 + 新手一键推荐套装 + 分类模型卡片 + 默认分离模型选择。

设计要点：

- **异常兜底**：整页逻辑由 ``@safe`` 装饰器与 ``try/except`` 双重保护，
  任何网络 / 磁盘 / Qt 异常都只落到提示条与状态文字，不会让进程崩溃。
- **新手友好分类**：
  - 顶部「新手推荐套装」按本机显卡显存自动匹配一套精简组合，支持一键下载（自动跳过已下载项）。
  - 一、音频转 MIDI 模型（转写引擎 · 必装至少 1 个）
  - 二、音源分离模型（人声 / 伴奏 / 拆乐器 · 选装 1 个即可），内置「当前分离模型」选择器并持久化到 ``settings.json``，下次打开应用自动保持不变。
- **统一走全局 ``TaskManager``**：下载任务提交到主窗口持有的任务队列，
  模型页与「任务」页看到的是同一条任务；不自建 ``QThread``。
- **不做手动「加载」**：转写 / 分离任务按需自动加载并在结束后释放显存，
  卡片右侧只保留状态标签与单个主操作按钮。
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QUrl, Qt, QTimer, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ...config import (
    MODEL_MIN_TIER,
    MODEL_WEIGHT_RELATIVE,
    SEPARATION_MODELS,
    default_separation_model,
    model_root_dir,
    model_partial_bytes,
    model_total_size,
    set_default_separation_model,
    set_model_root_dir,
)
from ...core.gpu import (
    VRAM_TIER_BADGES,
    hardware_tier_summary,
    is_cuda_probe_cached,
    model_fits_tier,
    recommend_vram_tier,
    recommended_bundle,
)
from ...core.model_download import (
    ModelDownloadCancelled,
    ModelDownloadError,
    download_model,
)
from ...core.model_manager import ModelManager
from ...core.tasks import TaskConflict, TaskManager, TaskState
from ...exceptions import TaskCancelled
from ...logging_setup import get_logger
from ..exceptions import safe
from ..widgets.elided_label import ElidedLabel

if TYPE_CHECKING:
    from ..state import AppState

log = get_logger("models_page")
_ORIG_HW_SUMMARY = hardware_tier_summary


class _HwPollSignals(QObject):
    ready = Signal(object, str, bool)  # (info, summary, force)


class _HwPollWorker(QRunnable):
    """后台轮询显卡显存与推荐档位，避免停在模型页时每 5s 同步查 CUDA 锁。"""

    def __init__(self, signals: _HwPollSignals, force: bool) -> None:
        super().__init__()
        self._signals = signals
        self._force = force

    def run(self) -> None:
        try:
            info = recommend_vram_tier("auto")
            summary = (
                hardware_tier_summary("auto", info=info)
                if hardware_tier_summary is _ORIG_HW_SUMMARY
                else hardware_tier_summary("auto")
            )
        except Exception:  # noqa: BLE001
            info = None
            summary = ""
        try:
            self._signals.ready.emit(info, summary, self._force)
        except RuntimeError:
            pass

# 卡片里的模型信息（key -> 展示名 / 用途 / 标称体积 / 资源占用说明）
MODEL_INFO: dict[str, tuple[str, str, str, str]] = {
    "transkun": (
        "Transkun 2.0（钢琴主力 · 默认）",
        "专注钢琴扒谱，对干净独奏与分离后的钢琴轨起止节奏、轻重音还原最准，速度极快。",
        "54 MB",
        "资源需求：GPU 显存约 1.5 GB / 纯 CPU 内存约 2.0 GB（无独显自动切 CPU）",
    ),
    "aria_amt": (
        "Aria-AMT（复杂翻弹 / 混响旗舰）",
        "EleutherAI 百万级真实录音训练，面对网录翻弹、大混响和不同琴色更稳、延音更自然。",
        "446 MB",
        "资源需求：GPU 显存约 2.0–2.5 GB / 纯 CPU 内存约 2.5–3.0 GB（纯 CPU 较慢，建议独显）",
    ),
    "demucs_6s": (
        "6 轨分离 · 含独立钢琴（Demucs 6s · 推荐）",
        "在 4 轨基础上多拆出独立的「钢琴」与「吉他」轨，扒钢琴首选；转写可选「钢琴」或「钢琴+其他（防漏音）」。",
        "52 MB",
        "资源需求：GPU 显存约 1.6–2.4 GB / 纯 CPU 内存约 2.0 GB（无独显自动切 CPU）",
    ),
    "demucs": (
        "标准 4 轨分离（Demucs）",
        "拆成「人声 / 鼓 / 贝斯 / 其他」4 条轨，速度最快；不单独拆钢琴，转写时使用「其他」轨。",
        "80 MB",
        "资源需求：GPU 显存约 1.2–2.0 GB / 纯 CPU 内存约 1.5–2.0 GB（无独显自动切 CPU）",
    ),
    "demucs_ft": (
        "高质 4 轨分离（Demucs 精调版）",
        "同样拆成 4 条轨，人声与伴奏漏音更少、更干净，耗时约为标准版 4 倍；转写时使用「其他」轨。",
        "320 MB",
        "资源需求：GPU 显存约 2.2–3.5 GB / 纯 CPU 内存约 2.5 GB（含 4 个文件，显存不够自动降档）",
    ),
}

# 两大分栏（组标识, 标题, 一句话引导, 模型 key 顺序）
MODEL_SECTIONS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "transcription",
        "钢琴转写模型",
        "把分离出的钢琴声部转成钢琴 MIDI 乐谱，至少装 1 个。",
        ("transkun", "aria_amt"),
    ),
    (
        "separation",
        "音轨分离模型",
        "转写钢琴前需先拆分音轨，同时支持试听与导出分轨 WAV；默认推荐「6 轨含钢琴」。",
        ("demucs_6s", "demucs", "demucs_ft"),
    ),
)

_MODEL_ROLE_HINTS: dict[str, str] = {
    "transkun": "钢琴主力",
    "aria_amt": "复杂翻弹旗舰",
    "demucs_6s": "默认 6 轨含钢琴",
    "demucs": "通用 4 轨",
    "demucs_ft": "高质 4 轨（更干净）",
}

_SEPARATION_KEYS = frozenset(k for k, *_ in SEPARATION_MODELS)

_DOWNLOAD_KIND = "model_download"


def _task_key(key: str) -> str:
    return f"model:{key}"


def _clean_error(text: str) -> str:
    """把「ModelDownloadError: xxx」前缀去掉，只给用户看实质原因。"""
    for prefix in ("ModelDownloadError: ", "ModelDownloadCancelled: "):
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def _fmt_size(num_bytes: int) -> str:
    """字节数 → 「54.2 MB」/「128 KB」文案。"""
    mb = num_bytes / 1024 / 1024
    if mb >= 1:
        return f"{mb:.1f} MB"
    return f"{max(1, round(num_bytes / 1024))} KB"


def _repolish(widget: QWidget, object_name: str) -> None:
    if widget.objectName() != object_name:
        widget.setObjectName(object_name)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class ModelRow(QFrame):
    """单个模型的卡片行。"""

    #: 按钮被点击（下载或取消，由页面判断当前态）
    actionRequested = Signal(str)

    def __init__(
        self,
        key: str,
        label: str,
        desc: str,
        size_hint: str,
        need: str,
        min_tier: str = "cpu",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._key = key
        self._label = label
        self._size_hint = size_hint
        self._need = need
        self._min_tier = min_tier
        self._downloading = False
        self._present = False
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setObjectName("card")

        self._name = QLabel(label)
        self._name.setObjectName("h2")
        # 左侧介绍列的标签全部 Ignored：长文本（含无空格 URL）不得
        # 参与布局最小宽度计算，左列始终保持合理宽度，窗口不被撑宽。
        self._name.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self._active_badge = QLabel("当前使用")
        self._active_badge.setObjectName("tierBadgeActive")
        self._active_badge.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._active_badge.setVisible(False)
        self._active_badge.setToolTip("当前工作台「分离音轨」默认使用该模型")

        self._tier_badge = QLabel(VRAM_TIER_BADGES.get(min_tier, min_tier))
        self._tier_badge.setObjectName("tierBadge")
        self._tier_badge.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

        name_row = QHBoxLayout()
        name_row.setContentsMargins(0, 0, 0, 0)
        name_row.setSpacing(6)
        name_row.addWidget(self._name, 1)
        name_row.addWidget(self._active_badge, 0)
        name_row.addWidget(self._tier_badge, 0)

        self._desc = QLabel(desc)
        self._desc.setWordWrap(True)
        self._desc.setObjectName("muted")
        self._desc.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._res = QLabel("")
        self._res.setWordWrap(True)
        self._res.setObjectName("resHint")
        self._res.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        # 状态 / 报错：Ignored + ElideRight，完整内容进 tooltip；
        # 适当放宽右列宽度并右对齐，避免「下载中 22% (117/535 MB)」被过早截断。
        self._status = ElidedLabel("")
        self._status.setObjectName("muted")
        self._status.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._status.setMinimumWidth(148)

        left = QVBoxLayout()
        left.addLayout(name_row)
        left.addWidget(self._desc)
        left.addWidget(self._res)

        self._download_btn = QPushButton("下载模型")
        self._download_btn.setFixedWidth(96)
        self._download_btn.clicked.connect(lambda: self.actionRequested.emit(self._key))

        right = QVBoxLayout()
        right.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        right.addWidget(self._status, 0, Qt.AlignmentFlag.AlignRight)
        right.addWidget(self._download_btn, 0, Qt.AlignmentFlag.AlignRight)

        top = QHBoxLayout()
        top.addLayout(left, 1)
        top.addLayout(right, 0)

        self._bar = QProgressBar()
        self._bar.setMaximumHeight(6)
        self._bar.setTextVisible(False)
        self._bar.setVisible(False)

        body = QVBoxLayout(self)
        body.setContentsMargins(14, 12, 14, 12)
        body.setSpacing(8)
        body.addLayout(top)
        body.addWidget(self._bar)

    # ------------------------------------------------------------------
    @property
    def key(self) -> str:
        return self._key

    @property
    def label(self) -> str:
        return self._label

    @property
    def downloading(self) -> bool:
        return self._downloading

    def _resource_text(self, present: bool, size: int) -> str:
        """体积 + 资源占用：已下载时读实际文件大小，否则用标称体积。"""
        if present and size > 0:
            size_part = f"体积 {_fmt_size(size)}"
        else:
            size_part = f"体积约 {self._size_hint}"
        return f"{size_part} · {self._need}"

    def refresh(self, present: bool, size: int = 0, partial: int = 0) -> None:
        """按「权重文件是否完整」刷新三态；下载中不被打断。

        ``partial`` > 0 表示上次下载中途断开、磁盘上留有残片：按钮改为
        「继续下载」，点击后按 Range 从断点补齐。
        """
        if getattr(self, "_downloading", False):
            return
        self._present = present
        self._bar.setVisible(False)
        self._bar.setValue(0)
        self._res.setText(self._resource_text(present, size))
        if present:
            self._download_btn.setText("已下载")
            self._download_btn.setEnabled(False)
            _repolish(self._download_btn, "")
            self._status.set_full_text("已下载")
        elif partial > 0:
            self._download_btn.setText("继续下载")
            self._download_btn.setEnabled(True)
            _repolish(self._download_btn, "primary")
            self._status.set_full_text(f"未下完（已有 {_fmt_size(partial)}）")
        else:
            self._download_btn.setText("下载模型")
            self._download_btn.setEnabled(True)
            _repolish(self._download_btn, "primary")
            self._status.set_full_text("未下载")

    def set_download(self, ratio: float, detail: str = "") -> None:
        """下载中：显示进度条与「下载中 x% (a / b MB)」。"""
        self._downloading = True
        self._bar.setVisible(True)
        pct = int(round(ratio * 100)) if ratio > 0 else 0
        self._bar.setValue(pct)
        if ratio > 0:
            self._status.set_full_text(
                f"下载中 {pct}% ({detail})" if detail else f"下载中 {pct}%"
            )
        else:
            self._status.set_full_text(f"下载中 ({detail})" if detail else "下载中…")
        self._download_btn.setText("取消")
        self._download_btn.setEnabled(True)
        _repolish(self._download_btn, "")

    def end_download(self) -> None:
        """结束下载态（成功 / 失败 / 取消），恢复按钮文字。"""
        self._downloading = False
        self._bar.setVisible(False)
        self._bar.setValue(0)
        self._download_btn.setText("下载模型")
        self._download_btn.setEnabled(True)
        _repolish(self._download_btn, "primary")

    def set_message(self, text: str) -> None:
        if text:
            self._status.set_full_text(text)

    def set_active_choice(self, active: bool) -> None:
        """标记当前分离模型是否为默认使用项。"""
        self._active_badge.setVisible(bool(active))

    def set_tier_status(self, current_tier: str) -> None:
        """按本机显存区分「推荐 / 可选 / 显存偏紧」。"""
        base = VRAM_TIER_BADGES.get(self._min_tier, self._min_tier)
        bundle = recommended_bundle(current_tier)
        role = _MODEL_ROLE_HINTS.get(self._key, "")
        if self._key in bundle["models"]:
            text = f"推荐 · {base}"
            obj = "tierBadgeRec"
            tip = f"符合本机配置推荐（{role}），建议优先下载"
        elif not model_fits_tier(self._min_tier, current_tier):
            text = f"{base} · 显存偏紧"
            obj = "tierBadgeWarn"
            tip = "显存低于推荐值，仍可下载使用，显存不够时会自动切 CPU"
        else:
            text = f"可选 · {base}"
            obj = "tierBadge"
            tip = f"按需选装（{role}），本机可直接运行"
        if self._tier_badge.text() != text:
            self._tier_badge.setText(text)
        self._tier_badge.setToolTip(tip)
        _repolish(self._tier_badge, obj)


class ModelsPage(QWidget):
    """模型管理页：分类展示 + 新手一键推荐套装 + 默认分离模型选择。"""

    def __init__(
        self,
        model_manager: ModelManager,
        task_manager: TaskManager | None = None,
        parent: QWidget | None = None,
        state: "AppState | None" = None,
    ):
        super().__init__(parent)
        self._mm = model_manager
        self._state = state
        # 兼容旧调用（测试直接给 ModelManager）：没有全局任务管理器时自建一个，
        # 并在页面销毁时关闭，避免残留 QThread。
        self._owns_tm = task_manager is None
        self._tm = task_manager or TaskManager()
        self._rows: dict[str, ModelRow] = {}
        self._stop_events: dict[str, threading.Event] = {}
        self._tasks: dict[str, str] = {}
        # 任务刚收尾后的短暂静默窗口：连点「取消/下载」不会立刻又开一个下载。
        self._terminal_at: dict[str, float] = {}
        self._current_tier: str = "cpu"
        self._last_present: dict[str, bool] = {}

        title = QLabel("模型")
        title.setObjectName("title")
        subtitle = QLabel("下载后可离线运行。")
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        subtitle.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        # 当前设备与显存档位一行：Ignored + wordWrap，长显卡名不得撑宽最小窗口。
        self._device_hint = QLabel("")
        self._device_hint.setObjectName("muted")
        self._device_hint.setWordWrap(True)
        self._device_hint.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        # 顶部卡片栏：当前模型存放目录 + 切换 / 打开（单行紧凑排版，为下方推荐卡留足可视空间）
        self._dir_card = QFrame()
        self._dir_card.setObjectName("card")
        self._dir_path = QLabel()
        self._dir_path.setObjectName("muted")
        self._dir_path.setWordWrap(True)
        # 长路径（含无空格 UNC / URL）不得参与最小宽度计算。
        self._dir_path.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._dir_path.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self._browse_dir_btn = QPushButton("选择文件夹...")
        self._open_dir_btn = QPushButton("打开文件夹")

        dir_title = QLabel("模型存放文件夹")
        dir_title.setObjectName("h2")
        dir_title.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)

        dir_row = QHBoxLayout(self._dir_card)
        dir_row.setContentsMargins(14, 10, 14, 10)
        dir_row.setSpacing(10)
        dir_row.addWidget(dir_title, 0)
        dir_row.addWidget(self._dir_path, 1)
        dir_row.addWidget(self._browse_dir_btn, 0)
        dir_row.addWidget(self._open_dir_btn, 0)

        self._browse_dir_btn.clicked.connect(self._choose_model_dir)
        self._open_dir_btn.clicked.connect(self._open_model_dir)

        self._list = QWidget()
        self._list_layout = QVBoxLayout(self._list)
        self._list_layout.setContentsMargins(0, 0, 6, 0)
        self._list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._list_layout.setSpacing(10)

        # ── 1) 顶部「配置推荐」卡片（放在滚动区最上方） ──
        self._bundle_card = QFrame()
        self._bundle_card.setObjectName("bundleCard")
        self._bundle_title = QLabel("配置推荐")
        self._bundle_title.setObjectName("sectionTitle")
        self._bundle_title.setWordWrap(True)
        self._bundle_title.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._bundle_desc = QLabel("")
        self._bundle_desc.setObjectName("muted")
        self._bundle_desc.setWordWrap(True)
        self._bundle_desc.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._bundle_meta = QLabel("")
        self._bundle_meta.setObjectName("resHint")
        self._bundle_meta.setWordWrap(True)
        self._bundle_meta.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self._bundle_btn = QPushButton("一键下载")
        self._bundle_btn.setObjectName("primary")
        self._bundle_btn.setFixedWidth(116)
        self._bundle_btn.clicked.connect(self._on_bundle_action)

        bundle_left = QVBoxLayout()
        bundle_left.setSpacing(4)
        bundle_left.addWidget(self._bundle_title)
        bundle_left.addWidget(self._bundle_desc)
        bundle_left.addWidget(self._bundle_meta)

        bundle_row = QHBoxLayout(self._bundle_card)
        bundle_row.setContentsMargins(14, 12, 14, 12)
        bundle_row.setSpacing(12)
        bundle_row.addLayout(bundle_left, 1)
        bundle_row.addWidget(self._bundle_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self._list_layout.addWidget(self._bundle_card)

        # ── 2) 分类构建两栏模型卡片；在「音源分离」分组头部嵌入默认分离模型选择栏 ──
        self._sep_model = QComboBox()
        for key, label, _model_name, _tier in SEPARATION_MODELS:
            self._sep_model.addItem(label, key)
        self._sep_model.setMinimumWidth(210)
        self._sep_model.setToolTip(
            "选择工作台「分离音轨」默认使用的模型；选择会自动保存，下次打开软件保持不变。"
        )
        self._sep_status = ElidedLabel("")
        self._sep_status.setObjectName("muted")

        self._sep_bar = QFrame()
        self._sep_bar.setObjectName("card")
        sep_bar_row = QHBoxLayout(self._sep_bar)
        sep_bar_row.setContentsMargins(14, 10, 14, 10)
        sep_bar_row.setSpacing(10)
        sep_label = QLabel("当前分离模型")
        sep_label.setObjectName("h2")
        sep_bar_row.addWidget(sep_label, 0)
        sep_bar_row.addWidget(self._sep_model, 0)
        sep_bar_row.addWidget(self._sep_status, 1)

        self._section_headers: dict[str, QLabel] = {}
        for sec_key, sec_title, sec_desc, model_keys in MODEL_SECTIONS:
            header = QLabel(sec_title)
            header.setObjectName("sectionTitle")
            header.setWordWrap(True)
            header.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self._section_headers[sec_key] = header
            self._list_layout.addWidget(header)

            sec_tip = QLabel(sec_desc)
            sec_tip.setObjectName("muted")
            sec_tip.setWordWrap(True)
            sec_tip.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self._list_layout.addWidget(sec_tip)

            if sec_key == "separation":
                self._list_layout.addWidget(self._sep_bar)

            for key in model_keys:
                label, desc, size_hint, need = MODEL_INFO[key]
                row = ModelRow(
                    key,
                    label,
                    desc,
                    size_hint,
                    need,
                    min_tier=MODEL_MIN_TIER.get(key, "cpu"),
                )
                row.actionRequested.connect(self._on_action_requested)
                self._rows[key] = row
                self._list_layout.addWidget(row)
        self._list_layout.addStretch(1)

        # 全部模型卡片与推荐卡片放入独立滚动区：保证窗口最小高度 <= 768px，且顶部目录栏常驻。
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._list)

        self._hint = ElidedLabel("")
        self._hint.setObjectName("muted")

        # 外层最大宽度 880 居中，滚动区吃掉剩余高度。
        container = QWidget()
        container.setMaximumWidth(880)
        container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        cl = QVBoxLayout(container)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(8)
        cl.addWidget(title)
        cl.addWidget(subtitle)
        cl.addWidget(self._device_hint)
        cl.addWidget(self._dir_card)
        cl.addWidget(self._scroll, 1)
        cl.addWidget(self._hint)

        center_row = QHBoxLayout()
        center_row.setContentsMargins(0, 0, 0, 0)
        center_row.addStretch(1)
        center_row.addWidget(container, 1000)
        center_row.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.addLayout(center_row, 1)

        self._sep_model.currentIndexChanged.connect(self._on_sep_model_changed)
        if self._state is not None:
            self._state.settings_changed.connect(self._sync_sep_model_from_state)

        self._tm.signals.task_updated.connect(self._on_task_updated)
        self._tm.signals.task_finished.connect(self._on_task_finished)
        self._tm.signals.task_rejected.connect(self._on_task_rejected)

        self._dead = False
        self._alive = [True]
        self._tier_initialized = False
        self._hw_poll_inflight = False
        self._hw_signals = _HwPollSignals(self)
        self._hw_signals.ready.connect(self._on_hw_polled)

        self._load_sep_model()
        self._refresh_dir_label()
        if is_cuda_probe_cached() or hardware_tier_summary is not _ORIG_HW_SUMMARY:
            self._refresh_device_hint()
        else:
            self._current_tier = "cpu"
            self._device_hint.setText("当前设备：检测中…")
            self._poll_device_hint_async(force=True)
        self.refresh()

        # 兜底轮询：外部删掉 / 补齐权重文件后自动同步状态。
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

        alive = self._alive
        stop_events_ref = self._stop_events
        timer_ref = self._timer
        owns_tm = self._owns_tm
        tm_ref = self._tm

        def _on_page_destroyed(*_args) -> None:
            alive[0] = False
            for ev in list(stop_events_ref.values()):
                try:
                    ev.set()
                except Exception:  # noqa: BLE001
                    pass
            try:
                timer_ref.stop()
            except RuntimeError:
                pass
            if owns_tm:
                try:
                    tm_ref.shutdown()
                except Exception:  # noqa: BLE001
                    pass

        self.destroyed.connect(_on_page_destroyed)

    # ------------------------------------------------------------------
    # 默认分离模型选择（持久化到 settings.json）
    # ------------------------------------------------------------------
    @staticmethod
    def _sep_label(key: str) -> str:
        for k, label, _model_name, _tier in SEPARATION_MODELS:
            if k == key:
                return label
        return key

    def _current_separation_model(self) -> str:
        chosen = str(self._sep_model.currentData() or "").strip()
        if chosen in _SEPARATION_KEYS:
            return chosen
        if self._state is not None:
            return str(self._state.settings.separation_model or "demucs_6s")
        return default_separation_model()

    def _load_sep_model(self) -> None:
        """从持久化设置 / AppState 恢复上次选择的分离模型。"""
        saved = (
            self._state.settings.separation_model
            if self._state is not None
            else default_separation_model()
        )
        if saved not in _SEPARATION_KEYS:
            saved = default_separation_model()
        self._sep_model.blockSignals(True)
        try:
            idx = self._sep_model.findData(saved)
            self._sep_model.setCurrentIndex(max(0, idx))
        finally:
            self._sep_model.blockSignals(False)
        self._refresh_sep_status()

    @safe
    def _sync_sep_model_from_state(self) -> None:
        if self._state is None:
            return
        wanted = str(self._state.settings.separation_model or "demucs_6s")
        if wanted != self._sep_model.currentData():
            self._sep_model.blockSignals(True)
            try:
                idx = self._sep_model.findData(wanted)
                if idx >= 0:
                    self._sep_model.setCurrentIndex(idx)
            finally:
                self._sep_model.blockSignals(False)
        self._refresh_sep_status()

    def _apply_separation_model(self, chosen: str, *, announce: bool = True) -> None:
        if chosen not in _SEPARATION_KEYS:
            chosen = "demucs_6s"
        try:
            set_default_separation_model(chosen)
        except OSError:
            log.debug("持久化默认分离模型失败", exc_info=True)
        if self._sep_model.currentData() != chosen:
            self._sep_model.blockSignals(True)
            try:
                idx = self._sep_model.findData(chosen)
                if idx >= 0:
                    self._sep_model.setCurrentIndex(idx)
            finally:
                self._sep_model.blockSignals(False)
        if self._state is not None and self._state.settings.separation_model != chosen:
            self._state.update_settings(separation_model=chosen)
        self._refresh_sep_status()
        if announce:
            self._hint.set_full_text(
                f"默认分离模型已设为「{self._sep_label(chosen)}」，下次打开软件自动保持不变"
            )

    @safe
    def _on_sep_model_changed(self, _index: int = 0) -> None:
        chosen = str(self._sep_model.currentData() or "demucs_6s")
        self._apply_separation_model(chosen, announce=True)

    def _refresh_sep_status(self) -> None:
        chosen = self._current_separation_model()
        present = self._present(chosen)
        row = self._rows.get(chosen)
        downloading = bool(row is not None and row.downloading)
        if present:
            self._sep_status.set_full_text("✓ 已下载，可在工作台直接使用")
            _repolish(self._sep_status, "success")
        elif downloading:
            self._sep_status.set_full_text("正在下载中…")
            _repolish(self._sep_status, "muted")
        else:
            self._sep_status.set_full_text("未下载")
            _repolish(self._sep_status, "warning")
        for key in _SEPARATION_KEYS:
            r = self._rows.get(key)
            if r is not None:
                r.set_active_choice(key == chosen)

    # ------------------------------------------------------------------
    # 配置推荐一键下载
    # ------------------------------------------------------------------
    def _refresh_bundle_card(self) -> None:
        bundle = recommended_bundle(self._current_tier)
        models = tuple(bundle["models"])
        done = [k for k in models if self._present(k)]
        active = [
            k for k in models
            if k in self._tasks or (k in self._rows and self._rows[k].downloading)
        ]
        missing = [k for k in models if k not in done]

        self._bundle_title.setText(f"配置推荐 · {bundle['title']}")
        self._bundle_desc.setText(bundle["summary"])
        if not missing:
            self._bundle_meta.setText(
                f"推荐的 {len(models)} 个模型已全部就绪，可直接回工作台使用。"
            )
            self._bundle_btn.setText("已全部下载")
            self._bundle_btn.setEnabled(False)
            _repolish(self._bundle_btn, "")
        elif active:
            self._bundle_meta.setText(
                f"正在下载推荐模型：已完成 {len(done)}/{len(models)}，"
                f"队列中 {len(active)} 个…"
            )
            self._bundle_btn.setText("取消下载")
            self._bundle_btn.setEnabled(True)
            _repolish(self._bundle_btn, "")
        else:
            self._bundle_meta.setText(
                f"共 {len(models)} 个模型（已装 {len(done)} 个，还差 {len(missing)} 个"
                f" · 共 {bundle['size_hint']}）"
            )
            self._bundle_btn.setText("一键下载")
            self._bundle_btn.setEnabled(True)
            _repolish(self._bundle_btn, "primary")

    @safe
    def _on_bundle_action(self) -> None:
        bundle = recommended_bundle(self._current_tier)
        models = tuple(bundle["models"])
        active = [
            k for k in models
            if k in self._tasks or (k in self._rows and self._rows[k].downloading)
        ]
        if active:
            for key in active:
                self._cancel_download(key)
            self._hint.set_full_text("已取消推荐套装下载")
            self._refresh_bundle_card()
            return

        missing = [k for k in models if not self._present(k)]
        if not missing:
            self._refresh_bundle_card()
            return

        started = 0
        for key in missing:
            if key not in self._tasks and not self._rows[key].downloading:
                if self._start_download(key):
                    started += 1

        # 若当前选中的分离模型既未下载也不在推荐套装内，自动同步为推荐套装对应的分离模型，
        # 避免小白点完一键下载回到工作台还要再切分离模型。
        cur_sep = self._current_separation_model()
        rec_sep = bundle["separation_model"]
        synced_note = ""
        if cur_sep != rec_sep and not self._present(cur_sep) and cur_sep not in models:
            self._apply_separation_model(rec_sep, announce=False)
            synced_note = f"，默认分离模型已同步为「{self._sep_label(rec_sep)}」"

        self._hint.set_full_text(
            f"已提交 {started} 个推荐模型下载任务{synced_note}"
        )
        self._refresh_bundle_card()
        self._refresh_sep_status()

    @safe
    def start_download_and_focus(self, key: str) -> None:
        """外部入口（如工作台缺失模型弹窗点「确定」）：定位卡片并立即开始下载。"""
        row = self._rows.get(key)
        if row is None:
            return
        self._scroll.ensureWidgetVisible(row)
        if self._present(key):
            self.refresh()
            return
        if key not in self._tasks and not row.downloading:
            self._start_download(key)
        self._refresh_bundle_card()
        self._refresh_sep_status()

    # ------------------------------------------------------------------
    # 模型目录
    # ------------------------------------------------------------------
    @safe
    def _refresh_dir_label(self) -> None:
        self._dir_path.setText(str(model_root_dir()))

    def _apply_device_hint(
        self, info: dict | None, summary: str, *, force: bool
    ) -> None:
        if info is None:
            if self._device_hint.text():
                self._device_hint.setText("")
            return
        if self._device_hint.text() != summary:
            self._device_hint.setText(summary)
        new_tier = info["tier"]
        tier_changed = new_tier != getattr(self, "_current_tier", None)
        first_init = not self._tier_initialized
        self._current_tier = new_tier
        self._tier_initialized = True
        if force or tier_changed or first_init:
            for row in self._rows.values():
                row.set_tier_status(self._current_tier)
            self._refresh_bundle_card()

    @safe
    def _on_hw_polled(self, info, summary: str, force: bool) -> None:
        self._hw_poll_inflight = False
        if self._dead or not self._alive[0]:
            return
        self._apply_device_hint(info, summary, force=force)

    def _poll_device_hint_async(self, *, force: bool = False) -> None:
        if self._dead or not self._alive[0] or self._hw_poll_inflight:
            return
        self._hw_poll_inflight = True
        QThreadPool.globalInstance().start(_HwPollWorker(self._hw_signals, force))

    @safe
    def _refresh_device_hint(self, *, force: bool = True) -> None:
        """当前设备与显存推荐档位一行 + 档位变化时刷新推荐套装与各模型卡片徽章。"""
        try:
            info = recommend_vram_tier("auto")
            summary = (
                hardware_tier_summary("auto", info=info)
                if hardware_tier_summary is _ORIG_HW_SUMMARY
                else hardware_tier_summary("auto")
            )
            self._apply_device_hint(info, summary, force=force)
        except Exception:  # noqa: BLE001
            self._device_hint.setText("")

    @safe
    def _choose_model_dir(self) -> None:
        """切换自定义模型目录：持久化 + 立即重新扫描刷新卡片。"""
        if self._tasks:
            self._hint.set_full_text("请先等待或取消正在进行的模型下载，再切换模型存放目录")
            return
        path = QFileDialog.getExistingDirectory(
            self, "选择模型存放文件夹", str(model_root_dir()))
        if not path:
            return
        try:
            target = set_model_root_dir(path)
        except Exception as exc:  # noqa: BLE001 - 磁盘异常只提示不崩
            self._hint.set_full_text(f"设置模型目录失败：{type(exc).__name__}: {exc}")
            log.error("设置模型目录失败", exc_info=True)
            return
        self._refresh_dir_label()
        self.refresh()
        self._hint.set_full_text(f"已切换到模型目录：{target}")

    @safe
    def _open_model_dir(self) -> None:
        path = model_root_dir()
        try:
            path.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        except Exception as exc:  # noqa: BLE001
            self._hint.set_full_text(f"打开文件夹失败：{type(exc).__name__}: {exc}")
            log.error("打开模型目录失败", exc_info=True)

    # ------------------------------------------------------------------
    # 下载 / 取消
    # ------------------------------------------------------------------
    @safe
    def _on_action_requested(self, key: str) -> None:
        row = self._rows.get(key)
        if row is None:
            return
        # 以「行是否还处在下载态」为准，而不是只看 _tasks：
        # 收尾信号刚到、按钮还没刷新的瞬间再点一下，不会变成新任务。
        if key in self._tasks or row.downloading:
            self._cancel_download(key)
            return
        if time.monotonic() < self._terminal_at.get(key, 0.0):
            log.debug("忽略模型页连点：%s", key)
            return
        self._start_download(key)

    def _start_download(self, key: str) -> bool:
        row = self._rows.get(key)
        if row is None:
            return False
        key_str = _task_key(key)
        try:
            if self._tm.find_active(key_str) is not None:
                row.set_message("该模型已有下载任务在进行中")
                return False
        except Exception:  # noqa: BLE001
            log.debug("find_active 失败", exc_info=True)

        event = threading.Event()
        self._stop_events[key] = event
        self._terminal_at.pop(key, None)
        row.set_download(-1.0, "准备下载…")
        try:
            task = self._tm.submit(
                _DOWNLOAD_KIND,
                f"下载模型 · {row.label}",
                lambda ctx: self._run_download(ctx, key, event),
                key=key_str,
                meta={"model": key},
            )
        except TaskConflict:
            self._stop_events.pop(key, None)
            row.end_download()
            row.set_message("该模型已有下载任务在进行中")
            return False
        except Exception as exc:  # noqa: BLE001 - 提交失败也要走 UI 提示
            self._stop_events.pop(key, None)
            row.end_download()
            row.set_message(f"提交下载任务失败：{type(exc).__name__}: {exc}")
            log.error("提交模型下载任务失败", exc_info=True)
            return False
        self._tasks[key] = task.id
        if not task.is_active:
            self._on_task_finished(task.id)
            return True
        self._refresh_bundle_card()
        self._refresh_sep_status()
        log.info("模型下载任务已提交：%s (%s)", key, task.id)
        return True

    def _run_download(self, ctx, key: str, event: threading.Event):  # noqa: ANN001
        """后台执行体：只允许抛出异常给 ``TaskManager`` 统一收尾。"""

        class _CombinedStopEvent:
            """同步响应模型页取消按钮与任务页取消标志。"""

            def is_set(self) -> bool:
                return event.is_set() or ctx.is_cancelled()

            def set(self) -> None:
                event.set()

            def wait(self, timeout: float | None = None) -> bool:
                if self.is_set():
                    return True
                if timeout is None:
                    while not self.is_set():
                        event.wait(0.1)
                    return True
                end = time.monotonic() + float(timeout)
                while not self.is_set():
                    rem = end - time.monotonic()
                    if rem <= 0:
                        return self.is_set()
                    event.wait(min(0.1, rem))
                return True

        combined = _CombinedStopEvent()

        def progress(ratio: float, text: str) -> None:
            try:
                ctx.update_progress(ratio if ratio > 0 else -1.0)
                if text:
                    ctx.set_message(text)
            except Exception:  # noqa: BLE001 - 进度回传失败不能中断下载
                log.debug("下载进度回传失败", exc_info=True)

        try:
            outcome = download_model(key, progress=progress, stop_event=combined)
        except ModelDownloadCancelled as exc:
            # 取消属于正常终态，不能落成「失败」把用户吓到。
            ctx.log(f"模型下载已取消：{key}")
            raise TaskCancelled("模型下载已取消") from exc
        ctx.update_progress(1.0)
        ctx.set_message(outcome.path.name)
        return outcome.path

    @safe
    def _cancel_download(self, key: str) -> None:
        row = self._rows.get(key)
        event = self._stop_events.pop(key, None)
        if event is not None:
            event.set()
        task_id = self._tasks.get(key)
        if task_id:
            try:
                self._tm.cancel(task_id)
            except Exception:  # noqa: BLE001
                log.debug("取消任务失败：%s", task_id, exc_info=True)
            # 排队期取消会同步发终态并把行恢复成三态；此时不要再覆盖成
            # 「正在取消…」，否则按钮会卡在「取消」上。
            task = None
            try:
                task = self._tm.get(task_id)
            except Exception:  # noqa: BLE001
                log.debug("读取任务状态失败：%s", task_id, exc_info=True)
            if row is not None and task is not None and task.is_active:
                row.set_download(-1.0, "正在取消…")
        self._refresh_bundle_card()
        log.info("模型下载已请求取消：%s", key)

    def _cancel_all(self) -> None:
        for key in list(self._tasks):
            try:
                self._cancel_download(key)
            except Exception:  # noqa: BLE001
                log.debug("取消模型下载失败：%s", key, exc_info=True)

    # ------------------------------------------------------------------
    # 任务信号 → UI
    # ------------------------------------------------------------------
    def _row_for(self, task):  # noqa: ANN001
        if task is None:
            return None, None
        key = (task.meta or {}).get("model")
        if not key or key not in self._rows:
            return None, None
        if self._tasks.get(key) != task.id:
            return None, None
        return key, self._rows[key]

    @safe
    def _on_task_updated(self, task_id: str) -> None:
        task = self._tm.get(task_id)
        key, row = self._row_for(task)
        if row is None:
            return
        if task.cancel_flag:
            ev = self._stop_events.get(key)
            if ev is not None:
                ev.set()
        if task.state == TaskState.RUNNING:
            row.set_download(task.progress, task.message or "")
        elif task.state == TaskState.PENDING:
            row.set_download(-1.0, "排队中…")

    @safe
    def _on_task_finished(self, task_id: str) -> None:
        task = self._tm.get(task_id)
        key, row = self._row_for(task)
        if row is None:
            return
        self._tasks.pop(key, None)
        self._stop_events.pop(key, None)
        self._terminal_at[key] = time.monotonic() + 0.5
        row.end_download()
        # 先按「权重是否真的存在」恢复三态，再叠加终态文案；
        # 否则 refresh() 会把「已取消 / 下载失败」抹成「未下载」。
        self.refresh()
        if task.state == TaskState.DONE:
            if self._present(key):
                row.set_message("下载完成")
        elif task.state == TaskState.CANCELLED:
            row.set_message("已取消")
        else:
            rel = MODEL_WEIGHT_RELATIVE.get(key)
            sub = rel.parent.name if rel else key
            row.set_message(
                f"下载失败：{_clean_error(task.error)}"
                f"（可点上方「打开文件夹」手动放入 {sub}/）"
            )

    @safe
    def _on_task_rejected(self, key: str, existing_id: str) -> None:
        log.info("重复的模型下载任务被拒绝：%s (%s)", key, existing_id)

    # ------------------------------------------------------------------
    # 状态刷新
    # ------------------------------------------------------------------
    def _stat(self, key: str) -> tuple[bool, int]:
        """返回 (模型全部必需权重是否存在, 总字节数)。"""
        try:
            return model_total_size(key)
        except OSError:
            return False, 0

    def _present(self, key: str) -> bool:
        return self._stat(key)[0]

    def _partial(self, key: str, present: bool) -> int:
        if present:
            return 0
        try:
            return model_partial_bytes(key)
        except OSError:
            return 0

    def refresh(self) -> None:
        for key, row in self._rows.items():
            present, size = self._stat(key)
            self._last_present[key] = present
            row.refresh(present, size, self._partial(key, present))
        self._refresh_bundle_card()
        self._refresh_sep_status()

    @safe
    def _tick(self) -> None:
        # 页面不可见时轮询纯属空转；设备显存每 5 秒在后台刷新一次即可，
        # 且仅在权重存在状态真的发生变化时才刷新卡片，避免每 1s 无效重绘和刷日志。
        if not self.isVisible():
            return
        now = time.monotonic()
        if now - getattr(self, "_last_hw_poll", 0.0) >= 5.0:
            self._last_hw_poll = now
            self._poll_device_hint_async(force=False)
        changed = False
        for key, row in self._rows.items():
            if row.downloading:
                continue
            present, size = self._stat(key)
            if present != self._last_present.get(key):
                self._last_present[key] = present
                row.refresh(present, size, self._partial(key, present))
                changed = True
        if changed:
            self._refresh_bundle_card()
            self._refresh_sep_status()
            log.debug("模型状态发生变化，已刷新")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._load_sep_model()
        self._refresh_dir_label()
        if not self._tier_initialized:
            self._poll_device_hint_async(force=True)
        else:
            self._poll_device_hint_async(force=False)
        self.refresh()

    def shutdown(self) -> None:
        """供主窗口关闭流程同步唤醒全部下载停止事件并停表。"""
        self._dead = True
        self._alive[0] = False
        for ev in list(self._stop_events.values()):
            try:
                ev.set()
            except Exception:  # noqa: BLE001
                pass
        try:
            self._timer.stop()
        except RuntimeError:
            pass

    def closeEvent(self, event) -> None:  # noqa: N802
        self._dead = True
        self._alive[0] = False
        self._cancel_all()
        self._timer.stop()
        if self._owns_tm:
            # 自建的任务管理器必须在这里收干净：否则 QThread 还活着对象就被回收，
            # Qt 会以 qFatal（STATUS_FAIL_FAST_EXCEPTION）直接 abort 进程。
            try:
                self._tm.shutdown()
            except Exception:  # noqa: BLE001
                log.debug("自有任务管理器关闭失败", exc_info=True)
        super().closeEvent(event)

    @safe
    def _on_destroyed(self) -> None:
        self._dead = True
        self._alive[0] = False
        for ev in list(self._stop_events.values()):
            try:
                ev.set()
            except Exception:  # noqa: BLE001
                pass
        try:
            self._timer.stop()
        except RuntimeError:
            pass
        if self._owns_tm:
            try:
                self._tm.shutdown()
            except Exception:  # noqa: BLE001
                log.debug("自有任务管理器关闭失败", exc_info=True)
