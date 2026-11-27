"""波形预览控件：传入 ``(buckets, 2)`` 的 min/max 峰值，支持进度与播放头。

点击波形会发出 ``seekRequested(frac)``（frac ∈ [0,1]），由上层换算成秒并定位播放。
``set_progress`` 表示任务进度（着色的波形），``set_playhead`` 表示播放位置（竖线），
两者互不覆盖。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..style import COLORS


class WaveformView(QWidget):
    seekRequested = Signal(float)

    def __init__(self, parent: QWidget | None = None, height: int = 64):
        super().__init__(parent)
        self._peaks = np.zeros((0, 2), dtype=np.float32)
        self._progress = 0.0
        self._playhead = -1.0
        self._played_color = COLORS["accent"]
        self._base_color = COLORS["waveform"]
        # 静态波形缓存：未播放色 / 已播放色两份，进度只改裁剪区域。
        self._cache_base: QPixmap | None = None
        self._cache_played: QPixmap | None = None
        self._cache_key: tuple | None = None
        self._peaks_rev = 0
        self.setMinimumHeight(height)
        self.setMaximumHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("点击定位播放位置")

    def set_peaks(self, peaks: np.ndarray) -> None:
        if peaks is self._peaks:
            return
        self._peaks = np.asarray(peaks, dtype=np.float32) if peaks is not None else np.zeros((0, 2), dtype=np.float32)
        self._peaks_rev += 1
        self.update()

    def peaks(self) -> np.ndarray:
        return self._peaks

    def set_progress(self, frac: float) -> None:
        new = max(0.0, min(1.0, frac))
        if new == self._progress:
            return
        old = self._progress
        self._progress = new
        self._update_span(old, new)

    def set_playhead(self, frac: float) -> None:
        """``frac < 0`` 表示隐藏播放头。"""
        new = frac if 0.0 <= frac <= 1.0 else -1.0
        if new == self._playhead:
            return
        old = self._playhead
        self._playhead = new
        self._update_span(old, new)

    # ------------------------------------------------------------------
    # 局部刷新：进度分界 / 播放头每帧只重画扫过的一小条，不整幅贴图
    # ------------------------------------------------------------------
    def _span_x(self, frac: float) -> int:
        if not (0.0 <= frac <= 1.0) or self.width() <= 0:
            return -1
        return int(frac * self.width())

    def _update_span(self, old_frac: float, new_frac: float) -> None:
        xs = [x for x in (self._span_x(old_frac), self._span_x(new_frac)) if x >= 0]
        if not xs:
            return
        w, h = self.width(), self.height()
        x0 = max(0, min(xs) - 2)
        x1 = min(w, max(xs) + 3)
        if x1 > x0:
            self.update(x0, 0, x1 - x0, h)
        else:
            self.update()

    def clear(self) -> None:
        self._peaks = np.zeros((0, 2), dtype=np.float32)
        self._peaks_rev += 1
        self._cache_key = None
        self._progress = 0.0
        self._playhead = -1.0
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._peaks.size and self.width() > 0:
            frac = max(0.0, min(1.0, event.position().x() / float(self.width())))
            self.seekRequested.emit(frac)
        super().mousePressEvent(event)

    def clear_cache(self) -> None:
        """丢弃静态波形缓存。"""
        self._cache_base = None
        self._cache_played = None
        self._cache_key = None

    def _static_cache_key(self) -> tuple:
        peaks = self._peaks
        return (
            id(peaks),
            self._peaks_rev,
            int(getattr(peaks, "size", 0)),
            self.width(),
            self.height(),
            round(float(self.devicePixelRatioF()), 3),
        )

    def _new_cache_pixmap(self) -> QPixmap:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        size = self.size()
        pixmap = QPixmap(
            max(1, int(round(size.width() * dpr))),
            max(1, int(round(size.height() * dpr))),
        )
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(Qt.GlobalColor.transparent)
        return pixmap

    def _render_static_into(self, pixmap: QPixmap, played: bool) -> None:
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            # 缓存 pixmap 的物理尺寸是 logical×dpr，而 painter 使用逻辑坐标；
            # 必须按逻辑尺寸（self.size()）渲染，否则高 DPI 下波形会被压缩。
            size = self.size()
            w, h = max(1.0, float(size.width())), max(1.0, float(size.height()))
            rect = QRectF(0.0, 0.0, w, h)
            painter.fillRect(rect, QColor(COLORS["surface2"]))

            if self._peaks.size == 0 or w <= 0:
                return

            n = len(self._peaks)
            cols = max(1, int(round(w)))
            mid = h / 2.0
            pen = QPen(
                QColor(self._played_color if played else self._base_color),
                1.0,
                Qt.PenStyle.SolidLine,
            )
            painter.setPen(pen)

            peaks_f64 = np.abs(self._peaks).astype(np.float64)
            if n > cols:
                edges = np.linspace(0, n, cols + 1, dtype=np.int64)
                neg = np.maximum.reduceat(peaks_f64[:, 0], edges[:-1])
                pos = np.maximum.reduceat(peaks_f64[:, 1], edges[:-1])
                xs = (np.arange(cols, dtype=np.float64) + 0.5) * (w / cols)
            else:
                neg = peaks_f64[:, 0]
                pos = peaks_f64[:, 1]
                xs = (np.arange(n, dtype=np.float64) + 0.5) * (w / n)
            top = mid - pos * mid
            bottom = mid + neg * mid
            np.maximum(bottom, top + 1.0, out=bottom)
            path = QPainterPath()
            for x, y0, y1 in zip(xs.tolist(), top.tolist(), bottom.tolist()):
                path.moveTo(x, y0)
                path.lineTo(x, y1)
            painter.drawPath(path)
        finally:
            painter.end()

    def paintEvent(self, event) -> None:  # noqa: N802
        """贴出缓存背景（含进度裁剪）+ 单独画一条播放头竖线。"""
        key = self._static_cache_key()
        if (
            self._cache_base is None
            or self._cache_played is None
            or self._cache_key != key
            or self._cache_base.isNull()
            or self._cache_played.isNull()
        ):
            self._cache_base = self._new_cache_pixmap()
            self._render_static_into(self._cache_base, False)
            self._cache_played = self._new_cache_pixmap()
            self._render_static_into(self._cache_played, True)
            self._cache_key = key

        painter = QPainter(self)
        try:
            # 脏矩形局部刷新时只重画事件区域，避免整幅贴图
            er = event.rect()
            w, h = self.width(), self.height()
            if 0 < er.width() < w or 0 < er.height() < h:
                painter.setClipRect(er)
            painter.drawPixmap(0, 0, self._cache_base)
            if self._progress > 0.0 and w > 0:
                clip_right = int(self._progress * w)
                if clip_right > 0:
                    painter.save()
                    painter.setClipRect(0, 0, min(clip_right, w), h, Qt.ClipOperation.IntersectClip)
                    painter.drawPixmap(0, 0, self._cache_played)
                    painter.restore()
            if 0.0 <= self._playhead <= 1.0:
                pen_head = QPen(QColor(self._played_color), 1.0, Qt.PenStyle.DashLine)
                painter.setPen(pen_head)
                head_x = int(self._playhead * w)
                painter.drawLine(head_x, 0, head_x, h)
        finally:
            painter.end()
