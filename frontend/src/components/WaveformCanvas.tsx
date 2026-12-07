import React, { useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n";

export interface WaveformCanvasProps {
  peaks: [number, number][];
  duration: number;
  currentTime: number;
  viewStart: number;
  viewDuration: number;
  onChangeView?: (start: number, dur: number) => void;
  onManualPan?: () => void;
  onSeek: (timeSec: number) => void;
  onScrubStart?: () => void;
  onScrubEnd?: (timeSec: number) => void;
  onScrubbingChange?: (scrubbing: boolean) => void;
  label?: string;
}

export const WaveformCanvas: React.FC<WaveformCanvasProps> = ({
  peaks,
  duration,
  currentTime,
  viewStart,
  viewDuration,
  onChangeView,
  onManualPan,
  onSeek,
  onScrubStart,
  onScrubEnd,
  onScrubbingChange,
  label,
}) => {
  const { t } = useI18n();
  const displayLabel = label ?? t("waveform.origTrack");
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [scrubbing, setScrubbing] = useState(false);
  const scrubbingRef = useRef(false);
  const lastScrubTimeRef = useRef(currentTime);
  const [panning, setPanning] = useState(false);
  const panStateRef = useRef<{ startX: number; startViewStart: number } | null>(null);

  const viewStateRef = useRef({
    viewStart,
    viewDuration,
    duration,
    onChangeView,
    onManualPan,
    onSeek,
  });
  viewStateRef.current = { viewStart, viewDuration, duration, onChangeView, onManualPan, onSeek };

  // 支持鼠标滚轮在原曲波形区同步平移或 Ctrl+滚轮缩放
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      const { viewStart: vs, viewDuration: vd, duration: dur, onChangeView: updateView, onManualPan: pauseFollow } =
        viewStateRef.current;
      if (!updateView || dur <= 0) return;
      e.preventDefault();
      const ed = Math.max(dur, 1);
      const rect = el.getBoundingClientRect();
      const relX = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));

      if (e.ctrlKey || e.metaKey) {
        const factor = e.deltaY > 0 ? 1.25 : 0.8;
        const nextDur = Math.min(ed, Math.max(4, vd * factor));
        const anchorTime = vs + relX * vd;
        const nextStart = Math.min(Math.max(0, ed - nextDur), Math.max(0, anchorTime - relX * nextDur));
        updateView(nextStart, nextDur);
        return;
      }

      if (vd < ed - 0.15) {
        const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
        const shiftSec = (delta / 360) * vd;
        const nextStart = Math.min(Math.max(0, ed - vd), Math.max(0, vs + shiftSec));
        pauseFollow?.();
        updateView(nextStart, vd);
      } else if (e.deltaY < 0 && ed > 4) {
        const nextDur = Math.max(4, vd * 0.8);
        const anchorTime = vs + relX * vd;
        const nextStart = Math.min(Math.max(0, ed - nextDur), Math.max(0, anchorTime - relX * nextDur));
        updateView(nextStart, nextDur);
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    const draw = () => {
      const rect = container.getBoundingClientRect();
      const width = Math.max(1, Math.floor(rect.width));
      const height = Math.max(1, Math.floor(rect.height));
      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.round(width * dpr);
      const targetH = Math.round(height * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const cs = getComputedStyle(document.documentElement);
      const bg = cs.getPropertyValue("--color-bg").trim() || "#0b0e14";
      const border = cs.getPropertyValue("--color-border").trim() || "#232b3a";
      const origColor = cs.getPropertyValue("--color-audio-orig").trim() || "#3ddc97";
      const playheadColor = cs.getPropertyValue("--color-audio-playhead").trim() || "#5b9dff";
      const inkSec = cs.getPropertyValue("--color-text-secondary").trim() || "#a8b2c2";

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, width, height);

      // 中线
      const midY = height / 2;
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(width, midY);
      ctx.stroke();

      if (peaks.length > 0 && duration > 0 && viewDuration > 0) {
        const totalBuckets = peaks.length;
        ctx.fillStyle = origColor;
        ctx.globalAlpha = 0.85;
        for (let px = 0; px < width; px += 2) {
          const t = viewStart + (px / width) * viewDuration;
          if (t < 0 || t > duration) continue;
          const idx = Math.min(totalBuckets - 1, Math.max(0, Math.floor((t / duration) * totalBuckets)));
          const [minVal, maxVal] = peaks[idx];
          const amp = Math.max(Math.abs(minVal), Math.abs(maxVal));
          const barH = Math.max(2, amp * (height * 0.84));
          ctx.fillRect(px, midY - barH / 2, 1.5, barH);
        }
        ctx.globalAlpha = 1;
      } else {
        ctx.fillStyle = inkSec;
        ctx.font = "12px Inter, sans-serif";
        ctx.fillText("等待原曲音频波形数据...", 12, midY + 4);
      }

      // 蓝色播放头（钳位在可视画布内，避免 t=0 贴边裁切，支持拖动）
      if (
        viewDuration > 0 &&
        currentTime >= viewStart - 1e-3 &&
        currentTime <= viewStart + viewDuration + 1e-3
      ) {
        const rawX = ((currentTime - viewStart) / viewDuration) * width;
        const x = Math.min(width - 1, Math.max(1, rawX));
        ctx.fillStyle = playheadColor;
        ctx.beginPath();
        ctx.moveTo(Math.max(0, x - 5), 0);
        ctx.lineTo(Math.min(width, x + 5), 0);
        ctx.lineTo(x, 7);
        ctx.closePath();
        ctx.fill();

        ctx.strokeStyle = playheadColor;
        ctx.lineWidth = scrubbing ? 2.2 : 1.75;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [peaks, duration, currentTime, viewStart, viewDuration, scrubbing]);

  const seekAtClientX = (clientX: number) => {
    const { viewStart: vs, viewDuration: vd, duration: dur, onSeek: emitSeek } = viewStateRef.current;
    if (!containerRef.current || vd <= 0 || dur <= 0) return;
    const rect = containerRef.current.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)));
    const target = Math.min(dur, Math.max(0, vs + ratio * vd));
    lastScrubTimeRef.current = target;
    emitSeek(target);
  };

  useEffect(() => {
    return () => {
      if (scrubbingRef.current) {
        scrubbingRef.current = false;
        onScrubbingChange?.(false);
      }
    };
  }, [onScrubbingChange]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button === 2) {
      e.preventDefault();
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      panStateRef.current = {
        startX: e.clientX,
        startViewStart: viewStateRef.current.viewStart,
      };
      setPanning(true);
      return;
    }
    if (e.button !== 0) return;
    e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    scrubbingRef.current = true;
    setScrubbing(true);
    onScrubStart?.();
    onScrubbingChange?.(true);
    seekAtClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (panStateRef.current) {
      const { startX, startViewStart } = panStateRef.current;
      const {
        viewDuration: vd,
        duration: dur,
        onChangeView: updateView,
        onManualPan: pauseFollow,
      } = viewStateRef.current;
      const rect = containerRef.current?.getBoundingClientRect();
      const ed = Math.max(dur, 1);
      if (rect && vd < ed - 0.05) {
        const dx = e.clientX - startX;
        const nextStart = Math.min(
          Math.max(0, ed - vd),
          Math.max(0, startViewStart - (dx / Math.max(1, rect.width)) * vd)
        );
        pauseFollow?.();
        updateView?.(nextStart, vd);
      }
      return;
    }
    if (!scrubbingRef.current) return;
    seekAtClientX(e.clientX);
  };

  const finishInteraction = (e: React.PointerEvent<HTMLDivElement>) => {
    if (panStateRef.current) {
      panStateRef.current = null;
      setPanning(false);
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore
      }
      return;
    }
    if (!scrubbingRef.current) return;
    scrubbingRef.current = false;
    setScrubbing(false);
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
    onScrubbingChange?.(false);
    onScrubEnd?.(lastScrubTimeRef.current);
  };

  return (
    <div className="border-b border-line bg-canvas shrink-0">
      <div className="h-6 px-3 border-b border-line/60 bg-surface/60 flex items-center justify-between gap-2 text-[11px] text-ink-secondary">
        <div className="flex items-center gap-2 min-w-0">
          <span className="h-2 w-2 rounded-full bg-audio-orig shrink-0" />
          <span className="font-medium text-ink-primary shrink-0">{t("waveform.origTrack")}</span>
          <span className="text-ink-disabled truncate">{displayLabel}</span>
        </div>
        <span className="font-mono tabular-nums shrink-0 truncate max-w-[55%]">
          {t("waveform.hint", {
            start: viewStart.toFixed(1),
            end: (viewStart + viewDuration).toFixed(1),
          })}
        </span>
      </div>
      <div
        ref={containerRef}
        onContextMenu={(e) => e.preventDefault()}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={finishInteraction}
        onPointerCancel={finishInteraction}
        onLostPointerCapture={finishInteraction}
        className={[
          "h-14 w-full relative overflow-hidden touch-none",
          panning ? "cursor-grabbing" : scrubbing ? "cursor-ew-resize" : "cursor-pointer",
        ].join(" ")}
        title={t("wave.tip")}
      >
        <canvas ref={canvasRef} className="block w-full h-full" />
      </div>
    </div>
  );
};
