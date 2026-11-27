"""可点击定位 + 拖动定位的播放进度条。

普通 ``QSlider`` 点击轨道只会按 ``pageStep`` 逐步移动，长音频定位很吃力。
``SeekSlider`` 让「点击轨道任意位置」直接跳到该处，同时保留「按住滑块拖动」
的连续定位：

- 点击轨道 → 立即把滑块移到点击位置并发出 ``seekRequested``；
- 按住拖动（无论起点在滑块上还是轨道上）→ 连续发出 ``seekRequested``；
- 程序化 ``setValue`` / ``set_position_quietly`` 不会触发 ``seekRequested``，
  因此播放时钟回灌进度不会反过来触发 seek；
- ``sliderReleased`` 也会触发 ``seekRequested``，便于脚本 / 测试直接
  ``setValue(...)`` + ``sliderReleased.emit()`` 复现定位路径。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QSlider, QStyle, QStyleOptionSlider

_RESOLUTION = 1000


class SeekSlider(QSlider):
    """进度条：0..1000 内部值，对外暴露 0..1 比例。"""

    # 用户定位（点击 / 拖动 / 释放）→ 目标比例 0..1
    seekRequested = Signal(float)

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(0, _RESOLUTION)
        self.setSingleStep(10)
        self.setPageStep(100)
        self.setValue(0)
        self._pressed = False
        self._last_emitted: float | None = None
        # 兼容外部直接 emit sliderReleased()（测试与脚本路径）
        self.sliderReleased.connect(self._emit_seek)

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------
    def is_seeking(self) -> bool:
        """用户正在用鼠标定位（点击或拖动中）。"""
        return self._pressed or self.isSliderDown()

    def set_position_quietly(self, value: int) -> None:
        """由播放时钟回灌进度：只改显示，不触发 seekRequested。"""
        value = max(self.minimum(), min(self.maximum(), int(value)))
        if self.value() == value:
            return
        self.blockSignals(True)
        try:
            self.setValue(value)
        finally:
            self.blockSignals(False)

    def ratio(self) -> float:
        span = self.maximum() - self.minimum()
        return 0.0 if span <= 0 else (self.value() - self.minimum()) / span

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _value_at(self, x: float) -> int:
        """把鼠标横坐标映射为滑块值（按滑块行程等比）。"""
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider,
            opt,
            QStyle.SubControl.SC_SliderGroove,
            self,
        )
        handle = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider,
            opt,
            QStyle.SubControl.SC_SliderHandle,
            self,
        )
        span = max(1, groove.width() - handle.width())
        offset = x - groove.x() - handle.width() / 2.0
        ratio = max(0.0, min(1.0, offset / span))
        if opt.upsideDown:
            ratio = 1.0 - ratio
        return int(round(self.minimum() + ratio * (self.maximum() - self.minimum())))

    def _emit_seek(self) -> None:
        """按当前滑块值发出定位请求；与上次相同则忽略（避免释放时重复）。"""
        ratio = self.ratio()
        if self._last_emitted is not None and abs(ratio - self._last_emitted) < 1e-9:
            return
        self._last_emitted = ratio
        self.seekRequested.emit(ratio)

    # ------------------------------------------------------------------
    # 鼠标交互
    # ------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self._pressed = True
        self._last_emitted = None
        self.setSliderDown(True)
        self.setValue(self._value_at(event.position().x()))
        self._emit_seek()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._pressed and (event.buttons() & Qt.MouseButton.LeftButton):
            self.setValue(self._value_at(event.position().x()))
            self._emit_seek()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return
        was_pressed = self._pressed
        self._pressed = False
        if was_pressed:
            self.setValue(self._value_at(event.position().x()))
        if self.isSliderDown():
            self.setSliderDown(False)
        else:
            super().mouseReleaseEvent(event)
        self._emit_seek()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        if self._pressed or self.isSliderDown():
            self._pressed = False
            self._last_emitted = self.ratio()
            self.setSliderDown(False)
        super().focusOutEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        if self._pressed or self.isSliderDown():
            self._pressed = False
            self._last_emitted = self.ratio()
            self.setSliderDown(False)
        super().hideEvent(event)
