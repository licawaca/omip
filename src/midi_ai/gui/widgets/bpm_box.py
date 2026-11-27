"""BPM 编辑控件：点击数字即进入编辑，支持键盘 / 上下键 / 滚轮。

为什么不直接用带 prefix/suffix 的 ``QSpinBox``：

``QSpinBox`` 把 prefix / suffix 也画在同一个 line edit 里，用户点到
「Tempo」或「BPM」字样上时光标落在文本而非数字上，双击还会把整段文本
（含前后缀）全选，于是出现「点一下选中整个控件、改不了数字」的现象。

这里把标题与单位拆成独立 ``QLabel``，``QSpinBox`` 只承载纯数字：
- 在控件任意位置按下鼠标 → 聚焦到数字并定位到末尾，不全选；
- 上下键 / 滚轮立即生效；键盘输入在回车或失焦时提交并做范围校验；
- ``valueEdited`` 只在**用户**改动时发出，程序性 ``set_value`` 不发信号，
  这样才能区分「自动检测写入」与「用户手动设置」，手动值不会被覆盖。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

BPM_MIN = 20
BPM_MAX = 400


class BpmBox(QWidget):
    """带标题与单位的 BPM 数字框。"""

    valueEdited = Signal(float)

    def __init__(
        self,
        caption: str = "BPM",
        parent: QWidget | None = None,
        *,
        minimum: int = BPM_MIN,
        maximum: int = BPM_MAX,
        suffix: str = "",
        tooltip: str = "",
    ):
        super().__init__(parent)
        self._caption_text = caption
        self._suffix_text = suffix
        self._estimate = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._caption = QLabel(caption, self)
        self._caption.setObjectName("muted")
        layout.addWidget(self._caption)

        self._spin = QSpinBox(self)
        self._spin.setRange(int(minimum), int(maximum))
        self._spin.setValue(120)
        self._spin.setKeyboardTracking(False)
        self._spin.setAccelerated(True)
        self._spin.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        self._spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._spin.setMinimumWidth(78)
        self._spin.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        layout.addWidget(self._spin)

        self._unit = QLabel(suffix, self)
        self._unit.setObjectName("muted")
        if not suffix:
            self._unit.hide()
        layout.addWidget(self._unit)

        layout.addStretch(0)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        if tooltip:
            self.setToolTip(tooltip)
            self._spin.setToolTip(tooltip)

        self._spin.valueChanged.connect(self._on_spin_changed)
        self._spin.editingFinished.connect(self._on_editing_finished)

    # ------------------------------------------------------------------
    # 对外 API
    # ------------------------------------------------------------------
    def value(self) -> float:
        return float(self._spin.value())

    def set_value(self, bpm: float | None, *, estimate: bool = False) -> None:
        """程序性写入：不发 ``valueEdited``，也不标记为用户手动值。"""
        self._estimate = bool(estimate) and bpm is not None
        lo, hi = self._spin.minimum(), self._spin.maximum()
        if bpm is None:
            self._spin.blockSignals(True)
            self._spin.setValue(lo)
            self._spin.blockSignals(False)
            self._spin.setSpecialValueText("—")
            self._spin.setEnabled(False)
            self._refresh_caption()
            return
        self._spin.setEnabled(True)
        self._spin.setSpecialValueText("")
        value = int(round(max(lo, min(hi, float(bpm)))))
        if self._spin.value() != value:
            self._spin.blockSignals(True)
            self._spin.setValue(value)
            self._spin.blockSignals(False)
        self._refresh_caption()

    def set_editable(self, editable: bool) -> None:
        self._spin.setEnabled(bool(editable))

    def spin_box(self) -> QSpinBox:
        return self._spin

    def caption(self) -> str:
        return self._caption_text

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _refresh_caption(self) -> None:
        text = self._caption_text
        if self._estimate:
            text = f"≈ {text}"
        self._caption.setText(text)

    def _on_spin_changed(self, value: int) -> None:
        # 只有用户操作（键盘输入提交 / 上下键 / 滚轮）才会走到这里：
        # 程序性 set_value 已 blockSignals。
        self._estimate = False
        self._refresh_caption()
        self.valueEdited.emit(float(value))

    def _on_editing_finished(self) -> None:
        # 越界输入由 QSpinBox 自身夹到 [min, max]；这里再兜一次并回写显示
        lo, hi = self._spin.minimum(), self._spin.maximum()
        value = max(lo, min(hi, self._spin.value()))
        if value != self._spin.value():
            self._spin.setValue(value)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        """点击标题 / 单位 / 空白处也把焦点给数字，并定位到末尾而不是全选。"""
        self._focus_number()
        event.accept()

    def _focus_number(self) -> None:
        if not self._spin.isEnabled():
            return
        self._spin.setFocus(Qt.FocusReason.MouseFocusReason)
        line = self._spin.lineEdit()
        if line is not None:
            line.deselect()
            line.setCursorPosition(len(line.text()))
