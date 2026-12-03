import React from "react";

export interface BrandWordmarkProps {
  compact?: boolean;
  className?: string;
}

/**
 * 1:1 矢量还原原版 v0.1.0 `_BrandWordmark`（src/midi_ai/gui/main_window.py）：
 * 定制宽圆小写 `omip` 笔画 + `i` 上方主题蓝点与高光点 + 宽字距 `AUDIO · MIDI` 副标。
 */
export const BrandWordmark: React.FC<BrandWordmarkProps> = ({
  compact = false,
  className = "",
}) => {
  return (
    <svg
      viewBox="0 0 84 44"
      className={[compact ? "h-8 w-[64px]" : "h-11 w-[84px]", "shrink-0 select-none", className]
        .filter(Boolean)
        .join(" ")}
      aria-label="omip AUDIO · MIDI"
      role="img"
    >
      {/* o */}
      <circle
        cx="10.5"
        cy="15.5"
        r="7.4"
        fill="none"
        stroke="#eef2fa"
        strokeWidth="3.05"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* m：左侧立柱 + 双均称几何拱 */}
      <path
        d="M 24.2 22.8 L 24.2 8.4 M 24.2 13.0 C 25.1 10.0 27.4 8.3 30.2 8.3 C 33.2 8.3 35.1 10.2 35.1 13.4 L 35.1 22.8 M 35.1 13.0 C 36.0 10.0 38.4 8.3 41.2 8.3 C 44.2 8.3 46.1 10.2 46.1 13.4 L 46.1 22.8"
        fill="none"
        stroke="#eef2fa"
        strokeWidth="3.05"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* i 竖干 */}
      <line
        x1="54.2"
        y1="9.1"
        x2="54.2"
        y2="22.8"
        stroke="#eef2fa"
        strokeWidth="3.05"
        strokeLinecap="round"
      />

      {/* p 下伸立柱 + 几何圆腔 */}
      <line
        x1="62.5"
        y1="8.4"
        x2="62.5"
        y2="28.4"
        stroke="#eef2fa"
        strokeWidth="3.05"
        strokeLinecap="round"
      />
      <circle
        cx="70.0"
        cy="15.5"
        r="7.4"
        fill="none"
        stroke="#eef2fa"
        strokeWidth="3.05"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* i 顶部标志性主题蓝点 + 高光 */}
      <circle cx="54.2" cy="3.5" r="2.35" fill="#5b9dff" />
      <circle cx="53.65" cy="2.95" r="0.75" fill="#a8ccff" fillOpacity="0.9" />

      {/* 宽字距极简副标 AUDIO · MIDI */}
      <text
        x="2.2"
        y="40.5"
        fill="#6f7a8c"
        fontSize="8.5"
        fontWeight="600"
        fontFamily='"Segoe UI", Inter, sans-serif'
        letterSpacing="2.0"
      >
        AUDIO · MIDI
      </text>
    </svg>
  );
};
