import React from "react";
import { AlertTriangle, Cpu, Download, Layers, ShieldAlert, X } from "lucide-react";
import { Button } from "./ui";
import { useI18n } from "../i18n";

export type PreflightGuardPayload =
  | {
      kind: "missing";
      actionLabel: string;
      missingLabels: string[];
      focusModelKey: string;
    }
  | {
      kind: "overload";
      actionLabel: string;
      currentTierLabel: string;
      requiredTierLabel: string;
      etaText: string;
      severeRamRisk: boolean;
      freeRamGib: number;
      vulkanTip: boolean;
      hasHardwareMatch: boolean;
      onUseHardwareMatch?: () => void;
      onForceSafeRun: () => void;
    };

export interface PreflightGuardModalProps {
  guard: PreflightGuardPayload | null;
  onClose: () => void;
  onGoModels: (focusModelKey?: string) => void;
}

export const PreflightGuardModal: React.FC<PreflightGuardModalProps> = ({
  guard,
  onClose,
  onGoModels,
}) => {
  const { t } = useI18n();
  if (!guard) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      className="fixed inset-0 z-50 flex items-center justify-center bg-canvas/85 p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-[440px] rounded-[12px] border border-line-strong bg-surface shadow-modal overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-4 py-3 border-b border-line flex items-center justify-between gap-2 bg-elevated/60">
          <div className="flex items-center gap-2 min-w-0">
            {guard.kind === "missing" ? (
              <Download className="w-4 h-4 text-status-warning shrink-0" />
            ) : (
              <ShieldAlert className="w-4 h-4 text-status-warning shrink-0" />
            )}
            <h3 className="text-[13px] font-semibold text-ink-primary truncate">
              {guard.kind === "missing" ? t("guard.missingTitle") : t("guard.overloadTitle")}
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={t("common.close")}
            className="p-1 rounded-[5px] text-ink-secondary hover:text-ink-primary hover:bg-canvas transition-colors"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        {guard.kind === "missing" ? (
          <div className="p-4 space-y-3 text-[12px]">
            <p className="text-ink-secondary leading-relaxed">
              {t("guard.missingDesc", { action: guard.actionLabel })}
            </p>
            <ul className="rounded-[8px] border border-status-warning/35 bg-status-warning/10 p-2.5 space-y-1.5">
              {guard.missingLabels.map((lbl, idx) => (
                <li
                  key={`${lbl}-${idx}`}
                  className="flex items-center gap-2 text-[11px] font-medium text-ink-primary"
                >
                  <Layers className="w-3.5 h-3.5 text-status-warning shrink-0" />
                  <span className="truncate">{lbl}</span>
                </li>
              ))}
            </ul>
            <div className="flex items-center justify-end gap-2 pt-1">
              <Button size="sm" variant="outline" onClick={onClose}>
                {t("common.cancel")}
              </Button>
              <Button
                size="sm"
                variant="primary"
                icon={<Download className="w-3.5 h-3.5" />}
                onClick={() => {
                  const fk = guard.focusModelKey;
                  onClose();
                  onGoModels(fk);
                }}
              >
                {t("guard.goModels")}
              </Button>
            </div>
          </div>
        ) : (
          <div className="p-4 space-y-3 text-[12px]">
            <p className="text-ink-secondary leading-relaxed">
              {t("guard.overloadDesc", {
                current: guard.currentTierLabel,
                required: guard.requiredTierLabel,
              })}
            </p>
            <div className="rounded-[8px] border border-line bg-canvas px-3 py-2 flex items-center justify-between text-[11px]">
              <span className="text-ink-secondary inline-flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-primary shrink-0" />
                {t("guard.overloadEta", { eta: guard.etaText })}
              </span>
            </div>
            {guard.severeRamRisk && (
              <div className="rounded-[8px] border border-status-error/45 bg-status-error/10 px-3 py-2 text-[11px] text-status-error flex items-start gap-2 leading-snug">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                <span>{t("guard.overloadRamWarn", { free: guard.freeRamGib.toFixed(1) })}</span>
              </div>
            )}
            {guard.vulkanTip && (
              <div className="rounded-[8px] border border-primary/35 bg-primary/10 px-3 py-2 text-[11px] text-primary leading-snug">
                {t("guard.overloadVulkanTip")}
              </div>
            )}
            <div className="flex flex-col gap-1.5 pt-1">
              {guard.hasHardwareMatch && guard.onUseHardwareMatch && (
                <Button
                  size="sm"
                  variant="primary"
                  className="w-full"
                  onClick={() => {
                    const cb = guard.onUseHardwareMatch;
                    onClose();
                    cb?.();
                  }}
                >
                  {t("guard.useHwMatch")}
                </Button>
              )}
              <div className="flex items-center justify-end gap-2 pt-0.5">
                <Button size="sm" variant="outline" onClick={onClose}>
                  {t("common.cancel")}
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => {
                    const cb = guard.onForceSafeRun;
                    onClose();
                    cb();
                  }}
                >
                  {t("guard.forceSafeRun")}
                </Button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
