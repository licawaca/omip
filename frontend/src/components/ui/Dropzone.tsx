// Adapted from uiverse-io/galaxy (Inputs/0xnihilism_calm-baboon-55.html, MIT License)
// with OJO Design semantic tokens & 8-state hygiene.
import React from "react";
import { Upload, CheckCircle2, AlertTriangle } from "lucide-react";
import { WaveLoader } from "./WaveLoader";
import { useI18n } from "../../i18n";

export interface DropzoneProps {
  onPickFiles: () => void;
  isDragging?: boolean;
  loading?: boolean;
  disabled?: boolean;
  errorMessage?: string | null;
  successMessage?: string | null;
  compact?: boolean;
  title?: string;
  subtitle?: string;
}

export const Dropzone: React.FC<DropzoneProps> = ({
  onPickFiles,
  isDragging = false,
  loading = false,
  disabled = false,
  errorMessage = null,
  successMessage = null,
  compact = false,
  title,
  subtitle,
}) => {
  const { t } = useI18n();
  const displayTitle = title ?? t("drop.title");
  const displaySubtitle = subtitle ?? t("drop.sub");
  const borderState = errorMessage
    ? "border-status-error bg-status-error/10"
    : successMessage
      ? "border-status-success bg-status-success/10"
      : isDragging
        ? "border-primary bg-primary/12 -translate-y-[1px] ring-2 ring-primary/25"
        : "border-line bg-elevated/50 hover:border-primary/65 hover:bg-elevated hover:-translate-y-[1px]";

  return (
    <button
      type="button"
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      onClick={onPickFiles}
      className={[
        "group w-full text-left rounded-[10px] border border-dashed transition-all duration-200 ease-spring",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-canvas",
        "active:scale-[0.985]",
        "disabled:opacity-50 disabled:cursor-not-allowed disabled:transform-none",
        compact ? "p-2.5" : "p-6",
        borderState,
      ].join(" ")}
    >
      <div className={`flex ${compact ? "items-center gap-2.5" : "flex-col items-center text-center gap-2.5"}`}>
        <div
          className={[
            "flex items-center justify-center rounded-[8px] border border-line bg-surface shrink-0 transition-transform duration-200 ease-spring group-hover:-translate-y-[1px]",
            compact ? "w-8 h-8" : "w-11 h-11",
          ].join(" ")}
        >
          {loading ? (
            <WaveLoader size="sm" tone="primary" />
          ) : errorMessage ? (
            <AlertTriangle className="w-4 h-4 text-status-error" />
          ) : successMessage ? (
            <CheckCircle2 className="w-4 h-4 text-status-success" />
          ) : (
            <Upload className={`w-4 h-4 transition-colors ${isDragging ? "text-primary" : "text-ink-secondary group-hover:text-primary"}`} />
          )}
        </div>
        <div className="min-w-0 flex-1">
          <div className={`${compact ? "text-[12px]" : "text-[14px]"} font-medium text-ink-primary truncate`}>
            {loading ? t("drop.loading") : errorMessage || successMessage || displayTitle}
          </div>
          {!compact ? (
            <div className="mt-1 text-[12px] text-ink-secondary truncate">{displaySubtitle}</div>
          ) : null}
        </div>
      </div>
    </button>
  );
};
