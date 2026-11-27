"""原曲时间轴波形：与钢琴卷帘共用同一时间轴（缩放 / 滚动 / 播放头）。

相比 ``WaveformView``（整首固定缩略图），本控件按「起止时间 + 每秒像素」
绘制可见窗口，因此可以和钢琴卷帘保持同一时间比例：卷帘缩放 / 滚动时，
原曲波形同步跟随；点击波形按绝对时间发出定位请求。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from ..style import COLORS

_STEPS = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0)
# 内容区左右留白（像素）：与钢琴卷帘 _MARGIN 一致，点击换算按内容总宽计算
_MARGIN = 10.0


class TimelineWaveform(QWidget):
    """可缩放 / 滚动的原曲波形 + 时间刻度 + 播放头。"""

    # 用户点击波形 → 绝对时间（秒）
    seekRequested = Signal(float)

    def __init__(self, parent: QWidget | None = None, height: int = 96):
        super().__init__(parent)
        self.setMinimumHeight(height)
        self.setSizePolicy(
            self.sizePolicy().horizontalPolicy(), self.sizePolicy().verticalPolicy()
        )
        self._peaks: np.ndarray | None = None
        self._duration = 0.0
        self._time_total = 0.0
        self._view_start = 0.0
        self._sec_per_px = 0.0
        self._playhead_sec = -1.0
        self._progress_sec = -1.0
        # 静态背景缓存：底色 / 刻度尺 + 柱状波形各一份（未播放色 / 已播放色）。
        # 进度条只改裁剪区域，播放头每帧单独画线。
        self._cache_base: QPixmap | None = None
        self._cache_played: QPixmap | None = None
        self._cache_key: tuple | None = None
        self._peaks_rev = 0

    def clear_cache(self) -> None:
        """丢弃静态波形缓存（重新导入 / 释放资源时调用）。"""
        self._cache_base = None
        self._cache_played = None
        self._cache_key = None

    # ------------------------------------------------------------------
    # 数据
    # ------------------------------------------------------------------
    def set_peaks(self, peaks) -> None:
        if peaks is self._peaks:
            return
        self._peaks = peaks
        self._peaks_rev += 1
        self.update()

    def peaks(self):
        return self._peaks

    def clear(self) -> None:
        self._peaks = None
        self._peaks_rev += 1
        self._playhead_sec = -1.0
        self._progress_sec = -1.0
        self._duration = 0.0
        self._time_total = 0.0
        self.clear_cache()
        self.update()

    def set_duration(self, seconds: float) -> None:
        self._duration = max(0.0, float(seconds))
        self.update()

    def duration(self) -> float:
        return self._duration

    def set_time_total(self, seconds: float) -> None:
        """全局时间轴时长（原曲 / MIDI 的最大值），与钢琴卷帘一致。"""
        self._time_total = max(0.0, float(seconds))
        self.update()

    def time_total(self) -> float:
        return self._time_total or self._duration

    def set_playhead_seconds(self, seconds: float) -> None:
        new = float(seconds)
        if new == self._playhead_sec:
            return
        old_x = self._line_x(self._playhead_sec)
        self._playhead_sec = new
        self._update_playhead_line(old_x, self._line_x(new))

    def set_playhead(self, fraction: float) -> None:
        """兼容 ``WaveformView`` 的 0..1 语义（相对全局时间轴）。"""
        frac = float(fraction)
        self.set_playhead_seconds(-1.0 if frac < 0 else frac * self.time_total())

    def set_progress(self, fraction: float) -> None:
        """0..1（相对全局时间轴）的已播放着色分界。"""
        frac = float(fraction)
        self.set_progress_seconds(-1.0 if frac < 0 else frac * self.time_total())

    def set_progress_seconds(self, seconds: float) -> None:
        new = float(seconds)
        if new == self._progress_sec:
            return
        old_x = self._line_x(self._progress_sec)
        self._progress_sec = new
        self._update_progress_span(old_x, self._line_x(new))

    # ------------------------------------------------------------------
    # 局部刷新：播放头 / 进度线每帧只重画扫过的一小条，不整幅贴图
    # ------------------------------------------------------------------
    def _line_x(self, seconds: float) -> float | None:
        if seconds < 0 or self._sec_per_px <= 0:
            return None
        return self.x_of(seconds)

    def _update_playhead_line(self, old_x: float | None, new_x: float | None) -> None:
        w = self.width()
        xs = [x for x in (old_x, new_x) if x is not None and -4.0 <= x <= w + 4.0]
        if not xs:
            return
        x0 = max(0, int(min(xs)) - 3)
        x1 = min(w, int(max(xs)) + 4)
        if x1 > x0:
            self.update(x0, 0, x1 - x0, self.height())

    def _update_progress_span(self, old_x: float | None, new_x: float | None) -> None:
        w = self.width()
        if w <= 0:
            return
        left = _MARGIN
        right = _MARGIN + self.content_width()
        a = None if old_x is None else max(left, min(right, old_x))
        b = None if new_x is None else max(left, min(right, new_x))
        if a is None and b is None:
            return
        lo, hi = (left, b) if a is None else ((left, a) if b is None else (min(a, b), max(a, b)))
        x0 = max(0, int(lo) - 2)
        x1 = min(w, int(hi) + 3)
        if x1 > x0:
            self.update(x0, 0, x1 - x0, self.height())

    def set_view(self, start_seconds: float, sec_per_px: float) -> None:
        """设置可见窗口：起始时间 + 每秒像素（由钢琴卷帘的缩放 / 滚动推导）。"""
        new_start = max(0.0, float(start_seconds))
        new_spp = max(1e-6, float(sec_per_px))
        if abs(new_start - self._view_start) < 1e-9 and abs(new_spp - self._sec_per_px) < 1e-12:
            return
        self._view_start = new_start
        self._sec_per_px = new_spp
        self.update()

    def view_start(self) -> float:
        return self._view_start

    def sec_per_px(self) -> float:
        return self._sec_per_px

    def content_width(self) -> float:
        """内容区宽度：去掉左右留白后的可映射宽度。"""
        return max(1.0, float(self.width()) - 2.0 * _MARGIN)

    def x_of(self, seconds: float) -> float:
        """时间 → 控件 x：内容原点 + (时间 − 视口起点) / 每秒像素。"""
        if self._sec_per_px <= 0:
            return _MARGIN
        return _MARGIN + (float(seconds) - self._view_start) / self._sec_per_px

    def seconds_at(self, x: float) -> float:
        """控件 x → 时间：视口起点 + (点击偏移 − 留白) × 每秒像素。

        必须用内容总宽对应的 ``_sec_per_px`` + 当前横向偏移 ``_view_start``
        换算，而不是 ``click_x / viewport_width × 整首时长``：后者在滚动偏移
        非 0（高倍率缩放）时会把点击直接映射到曲尾。
        """
        if self._sec_per_px <= 0:
            return self._view_start
        return self._view_start + (float(x) - _MARGIN) * self._sec_per_px

    # ------------------------------------------------------------------
    def _pick_step(self, visible_seconds: float) -> float:
        for step in _STEPS:
            if visible_seconds / step <= 12:
                return step
        return _STEPS[-1]

    def _draw_ruler(self, painter: QPainter, ruler_h: int) -> None:
        total = self.time_total()
        if total <= 0 or self._sec_per_px <= 0:
            return
        content_w = self.content_width()
        visible = content_w * self._sec_per_px
        step = self._pick_step(visible)
        start = self._view_start
        end = start + visible
        first = int(np.ceil(start / step) * step)
        painter.setPen(QPen(QColor(COLORS["border_strong"]), 1))
        painter.setBrush(QColor(COLORS["text_muted"]))
        for value in np.arange(first, end + step * 0.5, step):
            x = self.x_of(value)
            if x < _MARGIN or x > _MARGIN + content_w:
                continue
            painter.drawLine(int(x), 0, int(x), ruler_h - 4)
            minutes = int(value // 60)
            seconds = value - minutes * 60
            if step < 1.0:
                text = f"{minutes:02d}:{seconds:04.1f}"
            else:
                text = f"{minutes:02d}:{int(seconds):02d}"
            painter.drawText(int(x) + 3, ruler_h - 5, text)

    # 世界条带最大物理像素宽：超长工程回退按视口重绘，避免巨型位图。
    _WORLD_STRIP_MAX_PX = 10000.0
    _WORLD_STRIP_MAX_PHYS_PX = 10000.0

    def _px_per_sec(self) -> float:
        return 1.0 / self._sec_per_px if self._sec_per_px > 0 else 0.0

    def _world_width(self) -> float:
        total = self.time_total()
        if total <= 0:
            return max(1.0, float(self.width()))
        return total * self._px_per_sec()

    def _use_world_strip(self) -> bool:
        """能否把波形预渲染成与滚动无关的「世界条带」。"""
        peaks = self._peaks
        if peaks is None or getattr(peaks, "size", 0) == 0:
            return False
        if self._duration <= 0 or self._sec_per_px <= 0:
            return False
        dpr = max(1.0, float(self.devicePixelRatioF()))
        return self._world_width() * dpr <= self._WORLD_STRIP_MAX_PHYS_PX

    def _static_cache_key(self) -> tuple:
        peaks = self._peaks
        if self._use_world_strip():
            view_key: tuple = ("strip", round(self._world_width(), 3))
        else:
            view_key = ("view", round(self._view_start, 4))
        return (
            id(peaks),
            self._peaks_rev,
            int(getattr(peaks, "size", 0)),
            round(self._duration, 4),
            round(self.time_total(), 4),
            view_key,
            round(self._sec_per_px, 8),
            self.width(),
            self.height(),
            round(float(self.devicePixelRatioF()), 3),
        )

    def _cache_size(self) -> tuple:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        if self._use_world_strip():
            w = max(1, int(round(self._world_width() * dpr)))
        else:
            w = max(1, int(round(self.width() * dpr)))
        h = max(1, int(round(self.height() * dpr)))
        return w, h, dpr

    def _new_cache_pixmap(self) -> QPixmap:
        w, h, dpr = self._cache_size()
        pixmap = QPixmap(w, h)
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(Qt.GlobalColor.transparent)
        return pixmap

    def _render_static_into(self, pixmap: QPixmap, played: bool) -> None:
        """把与播放头 / 进度无关的内容（底色 + 刻度尺 + 柱状波形）画进缓存图。

        世界条带模式：横坐标 = 时间 × 每秒像素，与 view_start 无关；贴图时按
        ``view_start`` 平移即可，播放跟随滚动不再逐帧重画上千条波形线。
        ``played`` 决定波形颜色（已播放高亮 / 未播放基色），两份缓存配合裁剪
        区域实现进度着色。
        """
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            dpr = max(1.0, float(pixmap.devicePixelRatioF()))
            logic_w = max(1.0, pixmap.width() / dpr)
            logic_h = max(1.0, pixmap.height() / dpr)
            rect = QRectF(0.0, 0.0, logic_w, logic_h)
            painter.fillRect(rect, COLORS["surface"])
            peaks = self._peaks
            if peaks is None or getattr(peaks, "size", 0) == 0:
                painter.setPen(QColor(COLORS["text_muted"]))
                painter.drawText(
                    rect, Qt.AlignmentFlag.AlignCenter, "导入音频后显示原曲波形"
                )
                return

            ruler_h = 16
            wave_top = ruler_h
            wave_bottom = logic_h - 2
            wave_h = max(1.0, wave_bottom - wave_top)

            duration = self._duration
            if duration <= 0 or self._sec_per_px <= 0:
                return
            buckets = int(getattr(peaks, "shape", (0, 0))[0])
            if buckets <= 0:
                return

            px_per_sec = self._px_per_sec()
            strip = self._use_world_strip()

            color = QColor(COLORS["accent"] if played else COLORS["waveform"])
            painter.setPen(QPen(color, 1))
            mid = wave_top + wave_h / 2.0
            half = wave_h / 2.0

            if strip:
                n = min(int(logic_w), max(1, int(round(duration * px_per_sec))))
                xs = np.arange(n, dtype=np.float64)
                t_arr = xs / px_per_sec
            else:
                x_lo = _MARGIN
                x_hi = min(logic_w, _MARGIN + int(self.content_width()))
                if x_hi <= x_lo:
                    return
                xs = np.arange(x_lo, x_hi, dtype=np.float64)
                t_arr = self._view_start + (xs - _MARGIN) * self._sec_per_px
            keep = np.nonzero((t_arr >= 0.0) & (t_arr <= duration))[0]
            if keep.size:
                b = (t_arr[keep] / duration * buckets).astype(np.int64)
                np.clip(b, 0, buckets - 1, out=b)
                lo = peaks[b, 0].astype(np.float64)
                hi = peaks[b, 1].astype(np.float64)
                y0 = mid - hi * half
                y1 = mid - lo * half
                y1 = np.where(y1 - y0 < 1.0, y0 + 1.0, y1)
                path = QPainterPath()
                for x, py0, py1 in zip(xs[keep].tolist(), y0.tolist(), y1.tolist()):
                    path.moveTo(x, py0)
                    path.lineTo(x, py1)
                painter.drawPath(path)
            if strip:
                self._draw_ruler_world(painter, ruler_h, logic_w, px_per_sec)
            else:
                self._draw_ruler(painter, ruler_h)
        finally:
            painter.end()

    @staticmethod
    def _blit_strip(
        painter: QPainter,
        pixmap: QPixmap,
        dst_clip: QRectF,
        origin_x: float,
    ) -> None:
        """按脏区映射物理像素源矩形贴图，避免播放头局部重绘时拷贝整张宽条带。"""
        if dst_clip.isEmpty() or pixmap.isNull():
            return
        dpr = max(1.0, float(pixmap.devicePixelRatioF()))
        pm_logic_w = pixmap.width() / dpr
        pm_logic_h = pixmap.height() / dpr
        src_logic = QRectF(
            dst_clip.x() - origin_x,
            dst_clip.y(),
            dst_clip.width(),
            dst_clip.height(),
        ).intersected(QRectF(0.0, 0.0, pm_logic_w, pm_logic_h))
        if src_logic.isEmpty():
            return
        dst_rect = QRectF(
            origin_x + src_logic.x(),
            src_logic.y(),
            src_logic.width(),
            src_logic.height(),
        )
        src_phys = QRectF(
            src_logic.x() * dpr,
            src_logic.y() * dpr,
            src_logic.width() * dpr,
            src_logic.height() * dpr,
        )
        painter.drawPixmap(dst_rect, pixmap, src_phys)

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
            er = event.rect()
            w, h = self.width(), self.height()
            dirty = QRectF(er) if (0 < er.width() < w or 0 < er.height() < h) else QRectF(0.0, 0.0, float(w), float(h))
            if 0 < er.width() < w or 0 < er.height() < h:
                painter.setClipRect(er)
            strip = self._use_world_strip()
            src_x = self._view_start * self._px_per_sec() if strip else 0.0
            origin_x = (_MARGIN - src_x) if strip else 0.0
            painter.fillRect(dirty, QColor(COLORS["surface"]))
            base_clip = (
                QRectF(_MARGIN, 0.0, self.content_width(), float(h)).intersected(dirty)
                if strip
                else dirty
            )
            self._blit_strip(painter, self._cache_base, base_clip, origin_x)
            if self._progress_sec >= 0 and self._sec_per_px > 0:
                px = int(self.x_of(self._progress_sec))
                clip_right = min(px, _MARGIN + int(self.content_width()))
                if clip_right > _MARGIN:
                    played_clip = QRectF(
                        _MARGIN, 0.0, clip_right - _MARGIN, float(h)
                    ).intersected(dirty)
                    self._blit_strip(painter, self._cache_played, played_clip, origin_x)
            if self._playhead_sec >= 0:
                x = self.x_of(self._playhead_sec)
                if -2 <= x <= w + 2:
                    painter.setPen(QPen(QColor(COLORS["accent"]), 2))
                    painter.drawLine(int(x), 0, int(x), h)
        finally:
            painter.end()

    def _draw_ruler_world(
        self,
        painter: QPainter,
        ruler_h: int,
        world_right: float,
        px_per_sec: float,
    ) -> None:
        """世界坐标下的刻度尺（整首只画一次，与滚动无关）。"""
        total = self.time_total() or self._duration
        content_w = max(1.0, self.content_width())
        visible = content_w * self._sec_per_px
        step = self._pick_step(visible)
        painter.setPen(QPen(QColor(COLORS["border_strong"]), 1))
        painter.setBrush(QColor(COLORS["text_muted"]))
        value = 0.0
        guard = 0
        while value <= total + 1e-9 and guard < 20000:
            guard += 1
            x = value * px_per_sec
            if x > world_right + 2.0:
                break
            painter.drawLine(int(x), 0, int(x), ruler_h - 4)
            minutes = int(value // 60)
            seconds = value - minutes * 60
            if step < 1.0:
                text = f"{minutes:02d}:{seconds:04.1f}"
            else:
                text = f"{minutes:02d}:{int(seconds):02d}"
            painter.drawText(int(x) + 3, ruler_h - 5, text)
            value += step

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._sec_per_px <= 0:
            return
        seconds = self.seconds_at(event.position().x())
        total = self.time_total()
        seconds = max(0.0, min(total, float(seconds))) if total > 0 else max(0.0, float(seconds))
        self.seekRequested.emit(seconds)
