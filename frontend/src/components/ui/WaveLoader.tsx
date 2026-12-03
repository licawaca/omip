// Adapted from uiverse-io/galaxy (loaders/AHMED-MIT_quick-dragonfly-5.html & loaders/A-nshuman_fluffy-fox-90.html, MIT License)
// with OJO Design semantic tokens & prefers-reduced-motion compliance.
import React from "react";

export interface WaveLoaderProps {
  size?: "sm" | "md" | "lg";
  tone?: "primary" | "secondary" | "current";
  label?: string;
  className?: string;
}

export const WaveLoader: React.FC<WaveLoaderProps> = ({
  size = "md",
  tone = "primary",
  label,
  className = "",
}) => {
  const heightCls =
    size === "sm" ? "h-3.5 gap-[2px]" : size === "lg" ? "h-6 gap-1" : "h-4 gap-[3px]";
  const barWidth = size === "sm" ? "w-[2px]" : size === "lg" ? "w-[3px]" : "w-[2.5px]";
  const colorCls =
    tone === "current"
      ? "bg-current"
      : tone === "secondary"
        ? "bg-secondary"
        : "bg-primary";

  const delays = ["0ms", "140ms", "280ms", "420ms", "210ms"];

  return (
    <span
      className={`inline-flex items-center gap-2 ${className}`}
      role="status"
      aria-live="polite"
      aria-label={label ?? "正在处理"}
    >
      <span className={`inline-flex items-end ${heightCls}`} aria-hidden="true">
        {delays.map((delay, idx) => (
          <span
            key={idx}
            className={`ojo-wave-bar h-full rounded-full ${barWidth} ${colorCls}`}
            style={{ animationDelay: delay }}
          />
        ))}
      </span>
      {label ? <span className="text-[13px] text-ink-secondary">{label}</span> : null}
    </span>
  );
};
