import React, { useEffect, useState } from "react";

export interface NumericInputProps {
  value: number;
  min?: number;
  max?: number;
  step?: number;
  className?: string;
  onChangeValue: (val: number) => void;
}

/** 支持输入 0 与清空重填的受控数字输入框（失焦后按范围兜底）。 */
export const NumericInput: React.FC<NumericInputProps> = ({
  value,
  min,
  max,
  step,
  className,
  onChangeValue,
}) => {
  const [text, setText] = useState(() => String(value));
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    if (!focused) {
      setText(String(value));
    }
  }, [value, focused]);

  return (
    <input
      type="number"
      step={step}
      min={min}
      max={max}
      value={focused ? text : String(value)}
      onFocus={() => {
        setFocused(true);
        setText(String(value));
      }}
      onChange={(e) => {
        const raw = e.target.value;
        setText(raw);
        if (raw.trim() === "") return;
        const parsed = Number(raw);
        if (Number.isFinite(parsed)) {
          onChangeValue(parsed);
        }
      }}
      onBlur={() => {
        setFocused(false);
        const parsed = text.trim() === "" ? NaN : Number(text);
        if (Number.isFinite(parsed)) {
          let clamped = parsed;
          if (typeof min === "number") clamped = Math.max(min, clamped);
          if (typeof max === "number") clamped = Math.min(max, clamped);
          onChangeValue(clamped);
          setText(String(clamped));
        } else {
          setText(String(value));
        }
      }}
      className={className}
    />
  );
};
