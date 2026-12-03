// Adapted from uiverse-io/galaxy (Toggle-switches/Adir-SL_warm-falcon-58.html by Adir-SL, MIT License)
// with OJO Design semantic tokens, spring thumb stretch & 8-state hygiene.
import React from "react";

export interface SwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  loading?: boolean;
  error?: boolean;
  label?: string;
  description?: string;
  id?: string;
  tone?: "primary" | "secondary";
}

export const Switch: React.FC<SwitchProps> = ({
  checked,
  onChange,
  disabled = false,
  loading = false,
  error = false,
  label,
  description,
  id,
  tone = "primary",
}) => {
  const generatedId = React.useId();
  const controlId = id ?? generatedId;
  const isDisabled = disabled || loading;

  return (
    <div className="flex items-center justify-between gap-3">
      {(label || description) && (
        <label
          htmlFor={controlId}
          className={`flex flex-col min-w-0 select-none ${
            isDisabled ? "opacity-50 cursor-not-allowed" : "cursor-pointer"
          }`}
        >
          {label ? (
            <span className="text-[13px] font-medium text-ink-primary truncate">{label}</span>
          ) : null}
          {description ? (
            <span className="text-[12px] text-ink-secondary leading-snug">{description}</span>
          ) : null}
        </label>
      )}
      <button
        id={controlId}
        type="button"
        role="switch"
        aria-checked={checked}
        aria-busy={loading || undefined}
        data-tone={tone}
        disabled={isDisabled}
        onClick={() => onChange(!checked)}
        className={[
          "ojo-switch shrink-0 cursor-pointer",
          "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-canvas",
          "disabled:opacity-50 disabled:cursor-not-allowed",
          error ? "!border-status-error !bg-status-error/25" : "",
        ].join(" ")}
      />
    </div>
  );
};
