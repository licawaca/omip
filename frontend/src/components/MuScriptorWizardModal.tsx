import React, { useEffect, useState } from "react";
import { X, ShieldAlert, KeyRound, CheckCircle2, ExternalLink } from "lucide-react";
import { Button, Badge, Card } from "./ui";
import { omipClient } from "../api/client";
import { useI18n } from "../i18n";
import type { MuScriptorStatus, MuScriptorTestResult } from "../types/api";

export interface MuScriptorWizardModalProps {
  open: boolean;
  status: MuScriptorStatus | null;
  targetModelKey?: string;
  initialStep?: 1 | 2 | 3 | 4;
  onClose: () => void;
  onSuccessDownload: () => void;
  onRefreshStatus: () => Promise<void>;
}

export const MuScriptorWizardModal: React.FC<MuScriptorWizardModalProps> = ({
  open,
  status,
  targetModelKey = "muscriptor_medium",
  initialStep = 1,
  onClose,
  onSuccessDownload,
  onRefreshStatus,
}) => {
  const { t } = useI18n();
  const [step, setStep] = useState<1 | 2 | 3 | 4>(initialStep);
  const [agreedLicense, setAgreedLicense] = useState(false);
  const [tokenInput, setTokenInput] = useState("");
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testResult, setTestResult] = useState<MuScriptorTestResult | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const isLarge = targetModelKey === "muscriptor_large";
  const targetRepo = isLarge
    ? (status?.large_repo_id ?? "MuScriptor/muscriptor-large")
    : (status?.repo_id ?? "MuScriptor/muscriptor-medium");
  const otherRepo = isLarge
    ? (status?.repo_id ?? "MuScriptor/muscriptor-medium")
    : (status?.large_repo_id ?? "MuScriptor/muscriptor-large");

  useEffect(() => {
    if (!open) return;
    setStep(initialStep);
    setTestResult(null);
    setErrMsg(null);
  }, [open, targetModelKey, initialStep]);

  if (!open) return null;

  const handleSaveAndTest = async (): Promise<boolean> => {
    setErrMsg(null);
    const trimmed = tokenInput.trim();
    if (!trimmed && !status?.has_token) {
      setErrMsg(t("wiz.tokenErr"));
      return false;
    }
    setSaving(true);
    try {
      if (trimmed) {
        await omipClient.saveMuScriptorToken(trimmed);
        await onRefreshStatus();
      }
      setTesting(true);
      const res = await omipClient.testMuScriptorToken(trimmed || undefined, targetModelKey);
      setTestResult(res);
      return true;
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : t("common.failed"));
      return false;
    } finally {
      setSaving(false);
      setTesting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label={t("wiz.aria")}
    >
      <Card className="ojo-modal-enter w-full max-w-xl bg-surface shadow-modal border-line overflow-hidden flex flex-col max-h-[88vh]">
        <div className="px-5 py-3.5 border-b border-line flex items-start justify-between gap-2 shrink-0">
          <div className="flex items-center flex-wrap gap-2 min-w-0">
            <KeyRound className="w-4 h-4 text-primary shrink-0" />
            <h3 className="text-[16px] font-semibold text-ink-primary leading-snug">
              {t("wiz.title")}
            </h3>
            <Badge tone="warning" className="shrink-0">{t("wiz.badge")}</Badge>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="h-7 w-7 rounded-[6px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary flex items-center justify-center shrink-0"
            aria-label={t("common.close")}
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Stepper bar */}
        <div className="px-5 py-2.5 border-b border-line bg-canvas flex items-center flex-wrap gap-2 text-[12px] shrink-0">
          {[
            { id: 1, title: t("wiz.s1") },
            { id: 2, title: t("wiz.s2") },
            { id: 3, title: t("wiz.s3") },
            { id: 4, title: t("wiz.s4") },
          ].map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => setStep(s.id as 1 | 2 | 3 | 4)}
              className={[
                "px-2.5 py-1 rounded-[6px] font-medium transition-colors",
                step === s.id
                  ? "bg-primary/15 text-primary border border-primary/40"
                  : "text-ink-secondary hover:text-ink-primary",
              ].join(" ")}
            >
              {s.title}
            </button>
          ))}
        </div>

        <div className="p-5 space-y-4 text-[14px] overflow-y-auto">
          {step === 1 && (
            <div className="space-y-3">
              <div className="rounded-[8px] border border-status-warning/40 bg-status-warning/10 p-3.5 flex items-start gap-2.5">
                <ShieldAlert className="w-5 h-5 text-status-warning shrink-0 mt-0.5" />
                <div className="space-y-1 text-[13px] text-ink-primary leading-relaxed min-w-0">
                  <div className="font-semibold">{t("wiz.ncTitle")}</div>
                  <p className="text-ink-secondary break-words">
                    {t("wiz.ncDesc", { repo: targetRepo })}
                  </p>
                </div>
              </div>
              <label className="flex items-start gap-2.5 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={agreedLicense}
                  onChange={(e) => setAgreedLicense(e.target.checked)}
                  className="h-4 w-4 accent-primary rounded mt-0.5 shrink-0"
                />
                <span className="text-ink-primary text-[13px] leading-relaxed">{t("wiz.ncAgree")}</span>
              </label>
              <div className="flex justify-end gap-2 pt-2">
                <Button variant="outline" onClick={onClose}>
                  {t("common.cancel")}
                </Button>
                <Button disabled={!agreedLicense} onClick={() => setStep(2)}>
                  {t("wiz.nextToken")}
                </Button>
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="space-y-3 text-[13px] text-ink-secondary leading-relaxed">
              <ol className="space-y-2.5 text-ink-primary">
                <li className="rounded-[8px] border border-line bg-canvas/70 p-3 space-y-1.5">
                  <div className="font-medium text-ink-primary">
                    1. {t("wiz.s2Step1")}
                  </div>
                  <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 text-[12px]">
                    <button
                      type="button"
                      onClick={() =>
                        void omipClient.openExternalUrl(`https://huggingface.co/${targetRepo}`)
                      }
                      className="text-primary underline hover:text-primary-hover inline-flex items-center gap-1 cursor-pointer break-all text-left"
                    >
                      <span>huggingface.co/{targetRepo}</span>
                      <ExternalLink className="w-3 h-3 shrink-0" />
                    </button>
                    <span className="text-ink-secondary">→</span>
                    <strong className="text-ink-primary">Agree and access repository</strong>
                  </div>
                </li>

                <li className="rounded-[8px] border border-line bg-canvas/70 p-3 space-y-1.5">
                  <div className="font-medium text-ink-primary">
                    2. {t("wiz.s2Step2")}
                  </div>
                  <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 text-[12px]">
                    <button
                      type="button"
                      onClick={() =>
                        void omipClient.openExternalUrl("https://huggingface.co/settings/tokens")
                      }
                      className="text-primary underline hover:text-primary-hover inline-flex items-center gap-1 cursor-pointer break-all text-left"
                    >
                      <span>huggingface.co/settings/tokens</span>
                      <ExternalLink className="w-3 h-3 shrink-0" />
                    </button>
                    <span className="text-ink-secondary">→</span>
                    <strong className="text-ink-primary">Create new token (Read)</strong>
                  </div>
                </li>

                <li className="rounded-[8px] border border-line bg-canvas/70 p-3 space-y-1">
                  <div className="font-medium text-ink-primary">
                    3. {t("wiz.s2Step3")}
                  </div>
                  <div className="text-[12px] text-ink-secondary">
                    <code className="font-mono text-ink-primary bg-surface px-1.5 py-0.5 rounded border border-line">
                      hf_...
                    </code>
                  </div>
                </li>
              </ol>

              <div className="rounded-[8px] border border-status-warning/35 bg-status-warning/10 px-3 py-2 text-[12px] text-ink-secondary leading-relaxed space-y-1">
                <p>{t("wiz.s2SeparateNote", { otherRepo })}</p>
                <button
                  type="button"
                  onClick={() =>
                    void omipClient.openExternalUrl(`https://huggingface.co/${otherRepo}`)
                  }
                  className="text-primary underline hover:text-primary-hover inline-flex items-center gap-1 cursor-pointer break-all text-left"
                >
                  <span>{t("wiz.s2OtherRepo", { repo: otherRepo })}</span>
                  <ExternalLink className="w-3 h-3 shrink-0" />
                </button>
              </div>

              <div className="flex justify-between pt-2">
                <Button variant="outline" onClick={() => setStep(1)}>
                  {t("wiz.prev")}
                </Button>
                <Button onClick={() => setStep(3)}>{t("wiz.nextFill")}</Button>
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="space-y-3">
              <p className="text-[13px] text-ink-secondary">{t("wiz.dpapiDesc")}</p>
              {status?.has_token && (
                <div className="rounded-[6px] border border-status-success/40 bg-status-success/10 px-3 py-2 text-[13px] text-status-success flex items-center justify-between gap-2">
                  <span>{t("wiz.hasToken")}</span>
                  <button
                    type="button"
                    onClick={async () => {
                      await omipClient.deleteMuScriptorToken();
                      await onRefreshStatus();
                    }}
                    className="underline text-[12px] shrink-0"
                  >
                    {t("wiz.clearOld")}
                  </button>
                </div>
              )}
              <label className="block space-y-1.5">
                <span className="text-[13px] font-medium text-ink-primary">Hugging Face Read Token</span>
                <input
                  type="password"
                  value={tokenInput}
                  onChange={(e) => setTokenInput(e.target.value)}
                  placeholder="hf_********************************"
                  className="w-full h-9 rounded-[6px] border border-line bg-canvas px-3 font-mono text-[13px] text-ink-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
                />
              </label>
              {errMsg && <div className="text-[13px] text-status-error">{errMsg}</div>}
              <div className="flex justify-between pt-2">
                <Button variant="outline" onClick={() => setStep(2)}>
                  {t("wiz.prev")}
                </Button>
                <Button
                  feedback={saving || testing ? "loading" : "idle"}
                  onClick={async () => {
                    const ok = await handleSaveAndTest();
                    if (ok) setStep(4);
                  }}
                >
                  {t("wiz.saveTest")}
                </Button>
              </div>
            </div>
          )}

          {step === 4 && (
            <div className="space-y-3">
              {testing ? (
                <div className="py-6 text-center text-ink-secondary">{t("wiz.testingMsg")}</div>
              ) : testResult ? (
                <div
                  className={[
                    "rounded-[8px] border p-3.5 space-y-1.5",
                    testResult.ok
                      ? "border-status-success/50 bg-status-success/10"
                      : "border-status-error/50 bg-status-error/10",
                  ].join(" ")}
                >
                  <div className="flex items-center gap-2 font-medium text-ink-primary">
                    {testResult.ok ? (
                      <CheckCircle2 className="w-4 h-4 text-status-success" />
                    ) : (
                      <ShieldAlert className="w-4 h-4 text-status-error" />
                    )}
                    <span>
                      {testResult.ok
                        ? t("wiz.testOk")
                        : t("wiz.testFail", { code: testResult.code })}
                    </span>
                  </div>
                  <p className="text-[13px] text-ink-secondary break-words leading-relaxed">{testResult.message}</p>
                  {testResult.endpoint && (
                    <div className="text-[12px] font-mono text-ink-disabled break-all">
                      {testResult.endpoint}
                    </div>
                  )}
                </div>
              ) : (
                <div className="text-[13px] text-ink-secondary">{t("wiz.testHint")}</div>
              )}

              {errMsg && <div className="text-[13px] text-status-error">{errMsg}</div>}

              <div className="flex justify-between pt-2">
                <Button variant="outline" onClick={() => setStep(3)}>
                  {t("wiz.reenter")}
                </Button>
                <div className="flex items-center gap-2">
                  <Button
                    variant="outline"
                    feedback={testing ? "loading" : "idle"}
                    onClick={() => void handleSaveAndTest()}
                  >
                    {t("wiz.retest")}
                  </Button>
                  <Button
                    variant="primary"
                    disabled={!status?.has_token && !testResult?.ok}
                    onClick={() => {
                      onSuccessDownload();
                      onClose();
                    }}
                  >
                    {t("wiz.dlNow")}
                  </Button>
                </div>
              </div>
            </div>
          )}
        </div>
      </Card>
    </div>
  );
};
