"""文本标签：空间不足时省略，并提供悬停全文；可选跑马灯滚动。

两种显示模式：

- 默认（``marquee=False``）：按 ``ElideRight`` 省略，鼠标悬停用 tooltip 显示全文。
- 跑马灯（``set_marquee(True)``）：文本宽度超出可视宽度时，逐步丢弃开头的字符，
  让尾部依次露出来；滚到末尾停顿后回到开头重新滚。不超出时与普通标签一致，
  不启动定时器。

实现要点：滚动通过 ``setText(尾部片段)`` 完成，**不使用 contentsMargins 位移**——
改边距会触发父布局重新排布、反过来把偏移清零，跑马灯会卡在起点不动。
定时器只有一个，不做逐帧重排，避免长文件名拖慢主线程。

滚动速度：每 ``_TICK_MS`` 毫秒丢弃开头 1 个字符。原来是 40ms = 25 字符/秒，
用户反馈太快，先降到 100ms = 10 字符/秒，再按「速度调到 2」的要求降到
``_TICK_MS = 500`` = **2 字符/秒**（滚完一个 60 字符的歌名约 30 秒）。
想更快就把 ``_TICK_MS`` 调小（250 = 4 字符/秒，100 = 10 字符/秒）。
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QPainter, QPalette
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget


class ElidedLabel(QLabel):
    """省略 + tooltip 的标签，可选跑马灯。"""

    # 500ms = 2 字符/秒（用户要求「速度调到 2」）。
    # 历史：40ms = 25 字符/秒 → 100ms = 10 字符/秒 → 现在 500ms = 2 字符/秒。
    _TICK_MS = 500
    # 停顿 3 拍 × 500ms = 1.5 秒。
    _PAUSE_TICKS = 3  # 滚到末尾 / 回到起点后的停顿

    def __init__(self, text: str = "", parent: QWidget | None = None,
                 marquee: bool = False, reserve_space: bool = False):
        # 注意：必须在 super().__init__ 之前赋值——Qt 的构造过程可能回调
        # setMinimumWidth，届时 self._reserve 要已经存在。
        self._reserve = bool(reserve_space)
        super().__init__(parent)
        self._full = ""
        self._marquee = bool(marquee)
        self._offset = 0
        self._pause = 0
        self._rewind_pending = False
        # 绘制层裁剪：文本溢出自身 rect 时（缺字库导致 fontMetrics 与实际
        # 绘制字体不一致）不会画到相邻控件上，用于音轨行的名称 / 状态槽。
        self._clip = False
        self._cached_max_offset: int | None = None
        self._cached_avail: int = -1
        self._timer = QTimer(self)
        self._timer.setInterval(self._TICK_MS)
        self._timer.timeout.connect(self._tick)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        if self._reserve:
            # 需要真实参与布局占位的标签（运输栏品牌、音轨行的名称 / 信息）。
            # Ignored 会让父布局把它的槽位算成 0，但标签仍按自身最小宽度绘制，
            # 结果就是与相邻控件重叠、文字被遮住（用户截图里两处红圈都是这个）。
            self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        else:
            # 填充满余空间的标签（提示语、文件名、结果信息等）：保持 Ignored，
            # 由 stretch 决定实际宽度，避免长文本的 sizeHint 把行撑宽。
            self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.set_full_text(text)

    # ------------------------------------------------------------------
    def minimumSizeHint(self) -> QSize:  # noqa: N802
        hint = super().minimumSizeHint()
        return QSize(40, hint.height())

    def setMinimumWidth(self, w: int) -> None:  # noqa: N802
        super().setMinimumWidth(w)
        if self._reserve:
            # reserve_space 的标签槽宽固定为 w（最小 = 最大）。
            # 否则长文本（长文件名 / 长音轨名 / 长统计信息）的 sizeHint 会
            # 占满整行，把同一行的其它控件挤出去；行宽超出左面板后会被
            # 滚动区直接裁掉（横向滚动条是关着的），按钮就点不到了。
            super().setMaximumWidth(w)

    def set_full_text(self, text: str) -> None:
        text = text or ""
        changed = text != self._full
        self._full = text
        if changed:
            self.setToolTip(text)
            self._offset = 0
            self._pause = 0
            self._rewind_pending = False
            self._cached_max_offset = None
        self._refresh()
        self._update_timer()

    def full_text(self) -> str:
        return self._full

    def set_marquee(self, enabled: bool) -> None:
        self._marquee = bool(enabled)
        self._offset = 0
        self._pause = 0
        self._rewind_pending = False
        self._cached_max_offset = None
        self._refresh()
        self._update_timer()

    def set_clip(self, enabled: bool) -> None:
        """开启后文本被强制裁剪在自身矩形内（防与相邻控件重叠）。"""
        self._clip = bool(enabled)
        self.update()

    def marquee(self) -> bool:
        return self._marquee

    # ------------------------------------------------------------------
    def _available(self) -> int:
        return max(1, self.width() - 4)

    def _needs_scroll(self) -> bool:
        if not self._marquee or not self._full:
            return False
        return self.fontMetrics().horizontalAdvance(self._full) > self._available()

    def _max_offset(self) -> int:
        """最小的丢弃字符数：丢掉这么多后，剩余文本刚好放得下（按可用宽度缓存）。"""
        avail = self._available()
        if self._cached_max_offset is not None and self._cached_avail == avail:
            return self._cached_max_offset
        metrics = self.fontMetrics()
        found = max(0, len(self._full) - 1)
        for offset in range(0, len(self._full)):
            if metrics.horizontalAdvance(self._full[offset:]) <= avail:
                found = offset
                break
        self._cached_avail = avail
        self._cached_max_offset = found
        return found

    def _update_timer(self) -> None:
        if self.isVisible() and self._needs_scroll():
            if not self._timer.isActive():
                self._timer.start()
        else:
            if self._timer.isActive():
                self._timer.stop()
            if not self._needs_scroll():
                self._offset = 0
                self._rewind_pending = False

    def _tick(self) -> None:
        if not self.isVisible() or not self._needs_scroll():
            self._timer.stop()
            if not self._needs_scroll():
                self._offset = 0
                self._rewind_pending = False
                self._refresh()
            return
        if self._pause > 0:
            self._pause -= 1
            if self._pause == 0 and self._rewind_pending:
                self._rewind_pending = False
                self._rewind()
            return
        limit = self._max_offset()
        if self._offset >= limit:
            self._offset = limit
            self._pause = self._PAUSE_TICKS
            self._rewind_pending = True
            self._refresh()
            return
        self._offset += 1
        self._refresh()

    def _rewind(self) -> None:
        if not self._needs_scroll():
            self._rewind_pending = False
            return
        self._offset = 0
        self._pause = self._PAUSE_TICKS
        self._rewind_pending = False
        self._refresh()

    def _refresh(self) -> None:
        avail = self._available()
        metrics = self.fontMetrics()
        if self._needs_scroll():
            self._offset = max(0, min(self._offset, self._max_offset()))
            shown = self._full[self._offset:]
            if metrics.horizontalAdvance(shown) > avail:
                shown = metrics.elidedText(shown, Qt.TextElideMode.ElideRight, avail)
            super().setText(shown)
            return
        super().setText(
            metrics.elidedText(self._full, Qt.TextElideMode.ElideRight, avail)
        )

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self._clip:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        try:
            rect = self.rect().adjusted(2, 0, -2, 0)
            painter.setClipRect(rect)
            painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignVCenter
                | Qt.TextFlag.TextSingleLine,
                self.text(),
            )
        finally:
            painter.end()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._cached_max_offset = None
        self._refresh()
        self._update_timer()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        if self._timer.isActive():
            self._timer.stop()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._update_timer()
