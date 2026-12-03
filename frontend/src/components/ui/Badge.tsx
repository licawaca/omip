// Adapted from uiverse-io/galaxy (MIT License) with OJO Design semantic tokens & 8-state hygiene.
import React from "react";

export type BadgeTone = "neutral" | "primary" | "secondary" | "success" | "warning" | "error";

export interface BadgeProps {
  tone?: BadgeTone;
  children: React.ReactNode;
  className?: string;
  dot?: boolean;
}

const TONE_MAP: Record<BadgeTone, string> = {
  neutral: "bg-elevated text-ink-secondary border-line",
  primary: "bg-primary/14 text-primary border-primary/35",
  secondary: "bg-secondary/14 text-secondary border-secondary/35",
  success: "bg-status-success/14 text-status-success border-status-success/35",
  warning: "bg-status-warning/14 text-status-warning border-status-warning/35",
  error: "bg-status-error/14 text-status-error border-status-error/35",
};

const DOT_MAP: Record<BadgeTone, string> = {
  neutral: "bg-ink-secondary",
  primary: "bg-primary",
  secondary: "bg-secondary",
  success: "bg-status-success",
  warning: "bg-status-warning",
  error: "bg-status-error",
};

export const Badge: React.FC<BadgeProps> = ({
  tone = "neutral",
  children,
  className = "",
  dot = false,
}) => {
  return (
    <span
      className={[
        "inline-flex items-center gap-1.5 rounded-[6px] border px-2 py-0.5 text-[11px] font-medium leading-tight tabular-nums whitespace-nowrap",
        TONE_MAP[tone],
        className,
      ].join(" ")}
    >
      {dot ? <span className={`h-1.5 w-1.5 rounded-full ${DOT_MAP[tone]}`} /> : null}
      {children}
    </span>
  );
};
