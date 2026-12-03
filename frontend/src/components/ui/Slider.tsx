// Custom OJO Design tactile audio Slider & ORIG<->MIDI Crossfader (replaces native HTML <input type="range">).
import React, { useCallback, useRef, useState } from "react";

export interface SliderProps {
  value: number;
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
  variant?: "default" | "crossfader" | "playhead";
  tone?: "primary" | "secondary" | "orig" | "midi";
  accentColor?: string;
  size?: "sm" | "md";
  centerDetent?: number;
  ariaLabel?: string;
  className?: string;
  onChange: (value: number) => void;
  onDragStart?: () => void;
  onDragEnd?: (value: number) => void;
  onDoubleClickReset?: () => void;
}

const TONE_COLOR: Record<NonNullable<SliderProps["tone"]>, string> = {
  primary: "var(--color-primary)",
  secondary: "var(--color-secondary)",
  orig: "var(--color-audio-orig)",
  midi: "var(--color-audio-midi)",
};

export const Slider: React.FC<SliderProps> = ({
  value,
  min = 0,
  max = 1,
  step = 0.01,
  disabled = false,
  variant = "default",
  tone = "primary",
  accentColor,
  size = "md",
  centerDetent,
  ariaLabel,
  className = "",
  onChange,
  onDragStart,
  onDragEnd,
  onDoubleClickReset,
}) => {
  const trackRef = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState(false);
  const draggingRef = useRef(false);

  const safeSpan = max > min ? max - min : 1;
  const clamped = Math.min(max, Math.max(min, Number.isFinite(value) ? value : min));
  const lastValueRef = useRef(clamped);
  lastValueRef.current = clamped;
  const pct = ((clamped - min) / safeSpan) * 100;

  const commitFromClientX = useCallback(
    (clientX: number): number | null => {
      const el = trackRef.current;
      if (!el || disabled) return null;
      const rect = el.getBoundingClientRect();
      const ratio = rect.width > 0 ? Math.min(1, Math.max(0, (clientX - rect.left) / rect.width)) : 0;
      const raw = min + ratio * safeSpan;
      const snapped = step > 0 ? Math.round(raw / step) * step : raw;
      const finalVal = Math.min(max, Math.max(min, Number(snapped.toFixed(6))));
      lastValueRef.current = finalVal;
      onChange(finalVal);
      return finalVal;
    },
    [disabled, max, min, onChange, safeSpan, step]
  );

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || e.button !== 0) return;
    e.preventDefault();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore unsupported capture
    }
    draggingRef.current = true;
    setDragging(true);
    onDragStart?.();
    commitFromClientX(e.clientX);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current || disabled) return;
    commitFromClientX(e.clientX);
  };

  const finishDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
    setDragging(false);
    onDragEnd?.(lastValueRef.current);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (disabled) return;
    const coarse = safeSpan / 10;
    const fine = step > 0 ? step : safeSpan / 100;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") {
      e.preventDefault();
      onChange(Math.min(max, Number((clamped + (e.shiftKey ? coarse : fine)).toFixed(6))));
    } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
      e.preventDefault();
      onChange(Math.max(min, Number((clamped - (e.shiftKey ? coarse : fine)).toFixed(6))));
    } else if (e.key === "Home") {
      e.preventDefault();
      onChange(min);
    } else if (e.key === "End") {
      e.preventDefault();
      onChange(max);
    }
  };

  const fillColor =
    accentColor ??
    (variant === "playhead" ? "var(--color-audio-playhead)" : TONE_COLOR[tone]);

  const trackHeight = size === "sm" ? "h-1" : variant === "crossfader" ? "h-2" : "h-1.5";
  const thumbSize = size === "sm" ? "w-2.5 h-2.5" : variant === "crossfader" ? "w-3.5 h-3.5" : "w-3 h-3";

  const detentPct =
    centerDetent !== undefined
      ? Math.min(100, Math.max(0, ((centerDetent - min) / safeSpan) * 100))
      : variant === "crossfader"
        ? 50
        : null;

  return (
    <div
      ref={trackRef}
      role="slider"
      tabIndex={disabled ? -1 : 0}
      aria-label={ariaLabel}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={clamped}
      aria-disabled={disabled || undefined}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={finishDrag}
      onPointerCancel={finishDrag}
      onLostPointerCapture={finishDrag}
      onDoubleClick={() => {
        if (!disabled && onDoubleClickReset) onDoubleClickReset();
      }}
      onKeyDown={onKeyDown}
      className={[
        "group relative flex items-center select-none touch-none",
        size === "sm" ? "h-4" : "h-6",
        disabled ? "opacity-45 cursor-not-allowed" : "cursor-pointer",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary rounded-full",
        className,
      ].join(" ")}
    >
      {/* Track background */}
      <div
        className={[
          "relative w-full rounded-full bg-canvas border border-line overflow-hidden",
          trackHeight,
        ].join(" ")}
      >
        {variant === "crossfader" ? (
          <>
            {/* Left ORIG side fill from center or left edge */}
            <div
              className="absolute inset-y-0 left-0 opacity-85 transition-opacity"
              style={{
                width: `${pct}%`,
                backgroundColor: "var(--color-audio-orig)",
              }}
            />
            {/* Right MIDI side fill */}
            <div
              className="absolute inset-y-0 right-0 opacity-85 transition-opacity"
              style={{
                width: `${100 - pct}%`,
                backgroundColor: "var(--color-audio-midi)",
              }}
            />
          </>
        ) : (
          <div
            className="h-full rounded-full"
            style={{
              width: `${pct}%`,
              backgroundColor: fillColor,
            }}
          />
        )}
      </div>

      {/* Center detent notch */}
      {detentPct !== null && (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-[2px] h-3.5 rounded-full bg-ink-primary/45"
          style={{ left: `${detentPct}%` }}
        />
      )}

      {/* Tactile handle */}
      <span
        aria-hidden="true"
        className={[
          "pointer-events-none absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full",
          "bg-[#FFFFFF] border-2 shadow-control transition-transform duration-150 ease-spring",
          thumbSize,
          dragging
            ? "scale-125"
            : "group-hover:scale-115",
        ].join(" ")}
        style={{
          left: `${pct}%`,
          borderColor:
            variant === "crossfader"
              ? pct < 48
                ? "var(--color-audio-orig)"
                : pct > 52
                  ? "var(--color-audio-midi)"
                  : "var(--color-text-primary)"
              : fillColor,
        }}
      />
    </div>
  );
};
