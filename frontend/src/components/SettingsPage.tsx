// 设置与更新页：恢复原版 v0.1.0 全设置项（设备/输出目录/SoundFont 校验/高级参数）
// 并按用户要求移除可编辑更新源 URL，仅保留干净检查/更新按钮与「启动时自动检查更新」开关。
import React, { useEffect, useState } from "react";
import {
  FolderOpen,
  Trash2,
  RefreshCw,
  Download,
  ShieldCheck,
  HardDrive,
  FileText,
  Sliders,
  ChevronDown,
  ChevronUp,
  CheckCircle2,
  AlertCircle,
  RotateCcw,
  Sparkles,
  ArrowUpCircle,
} from "lucide-react";
import {
  Badge,
  Button,
  Card,
  Select,
  Switch,
  NumericInput,
} from "./ui";
import { omipClient } from "../api/client";
import { ModelTierLegend } from "./ModelTierLegend";
import { getModelReadinessInfo, getModelTier, getModelTierRank } from "../constants/modelColors";
import {
  LOCALE_OPTIONS,
  localizeModelTitle,
  useI18n,
  type LocaleCode,
} from "../i18n";
import type {
  AdvancedTranscribeParams,
  AppSettings,
  CacheStats,
  FfmpegStatus,
  ModelInfo,
  MuScriptorGgufStatus,
  MuScriptorStatus,
  SoundfontValidateResult,
  SystemInfo,
  TaskRecord,
  UpdateCheckResult,
} from "../types/api";

export interface SettingsPageProps {
  settings: AppSettings | null;
  systemInfo: SystemInfo | null;
  models?: ModelInfo[];
  muscriptorStatus?: MuScriptorStatus | null;
  ggufStatus?: MuScriptorGgufStatus | null;
  cacheStats: CacheStats | null;
  updateCheck: UpdateCheckResult | null;
  checkingUpdate: boolean;
  downloadingUpdate: boolean;
  updateDownloadProgress: number;
  updateDownloadStage: string;
  readyInstallerPath: string | null;
  installingUpdate: boolean;
  updateMsg: string | null;
  onSaveSettings: (patch: Partial<AppSettings>) => Promise<void>;
  onCleanCache: (categories?: string[]) => Promise<void>;
  onCheckUpdate: () => Promise<UpdateCheckResult>;
  onDownloadUpdate: () => Promise<void>;
  onRequestImmediateUpdate: () => void;
  ffmpegStatus?: FfmpegStatus | null;
  ffmpegTask?: TaskRecord | null;
  onInstallFfmpeg?: () => Promise<void>;
  onCancelFfmpeg?: () => Promise<void>;
}

const DEFAULT_ADV: AdvancedTranscribeParams = {
  onset_threshold: 0.5,
  frame_threshold: 0.3,
  minimum_note_length: 60.0,
  segment_size: 16.0,
  segment_hop: 8.0,
  discard_second_half: false,
  merge_incomplete: true,
};

export const SettingsPage: React.FC<SettingsPageProps> = ({
  settings,
  systemInfo,
  models,
  muscriptorStatus = null,
  ggufStatus = null,
  cacheStats,
  updateCheck,
  checkingUpdate,
  downloadingUpdate,
  updateDownloadProgress,
  updateDownloadStage,
  readyInstallerPath,
  installingUpdate,
  updateMsg,
  onSaveSettings,
  onCleanCache,
  onCheckUpdate,
  onDownloadUpdate,
  onRequestImmediateUpdate,
  ffmpegStatus = null,
  ffmpegTask = null,
  onInstallFfmpeg,
  onCancelFfmpeg,
}) => {
  const [modelDir, setModelDir] = useState(settings?.model_dir ?? "");
  const [outputDir, setOutputDir] = useState(settings?.output_dir ?? "");
  const [soundfont, setSoundfont] = useState(settings?.soundfont ?? "");
  const [sfStatus, setSfStatus] = useState<SoundfontValidateResult | null>(null);
  const [sfValidating, setSfValidating] = useState(false);

  const [advOpen, setAdvOpen] = useState(false);
  const [adv, setAdv] = useState<AdvancedTranscribeParams>(
    settings?.advanced_transcribe ?? DEFAULT_ADV
  );
  const [savingAdv, setSavingAdv] = useState(false);
  const [advSaved, setAdvSaved] = useState(false);

  const [cleaning, setCleaning] = useState(false);
  const { locale, setLocale, t } = useI18n();

  useEffect(() => {
    if (settings) {
      setModelDir(settings.model_dir ?? "");
      setOutputDir(settings.output_dir ?? "");
      setSoundfont(settings.soundfont ?? "");
      setAdv(settings.advanced_transcribe ?? DEFAULT_ADV);
    }
  }, [settings]);

  const handleBrowseModelDir = async () => {
    const dir = await omipClient.pickDirectory(t("settings.browseModelDir"), modelDir || undefined);
    if (dir) {
      setModelDir(dir);
      await onSaveSettings({ model_dir: dir });
    }
  };

  const handleBrowseOutputDir = async () => {
    const dir = await omipClient.pickDirectory(t("settings.browseOutputDir"), outputDir || undefined);
    if (dir) {
      setOutputDir(dir);
      await onSaveSettings({ output_dir: dir });
    }
  };

  const handleBrowseSoundfont = async () => {
    const picked = await omipClient.pickSoundfontFile(soundfont || undefined);
    if (picked) {
      setSoundfont(picked);
      setSfStatus(null);
      await onSaveSettings({ soundfont: picked });
      await handleValidateSoundfont(picked);
    }
  };

  const handleValidateSoundfont = async (targetPath = soundfont) => {
    setSfValidating(true);
    try {
      const res = await omipClient.validateSoundfont(targetPath);
      setSfStatus(res);
    } catch (err) {
      setSfStatus({
        ok: false,
        message: err instanceof Error ? err.message : t("settings.sfFail"),
        resolved_path: targetPath,
      });
    } finally {
      setSfValidating(false);
    }
  };

  const handleSaveAdv = async () => {
    setSavingAdv(true);
    try {
      await onSaveSettings({ advanced_transcribe: adv });
      setAdvSaved(true);
      window.setTimeout(() => setAdvSaved(false), 1800);
    } finally {
      setSavingAdv(false);
    }
  };

  const hasUpdateAvailable = Boolean(updateCheck?.available);
  const isUpdateDownloaded = Boolean(hasUpdateAvailable && readyInstallerPath);

  const languageOptions = LOCALE_OPTIONS.map((opt) => ({
    value: opt.code,
    label: opt.nativeLabel,
    hint: opt.code,
  }));

  const deviceOptions = [
    { value: "auto", label: t("settings.deviceAuto"), hint: t("settings.deviceAutoHint") },
    { value: "cuda", label: t("settings.deviceCuda"), hint: t("settings.deviceCudaHint") },
    { value: "xpu", label: t("settings.deviceXpu"), hint: t("settings.deviceXpuHint") },
    { value: "cpu", label: t("settings.deviceCpu"), hint: t("settings.deviceCpuHint") },
  ];

  const sepOptions = [...(systemInfo?.separation_models ?? [])]
    .sort((a, b) => getModelTierRank(a.key) - getModelTierRank(b.key))
    .map((m) => {
      const tier = getModelTier(m.key, undefined, locale);
      const readiness = getModelReadinessInfo("sep", m.key, models, muscriptorStatus, ggufStatus, locale);
      const label = localizeModelTitle(m.key, m.label, locale);
      return {
        value: m.key,
        label,
        shortLabel: localizeModelTitle(m.key, m.short_label || m.label, locale),
        statusBadge: readiness.ready ? undefined : (readiness.statusTag ?? t("common.missing")),
        hint: readiness.ready
          ? `${tier.meaning} · ${m.min_tier}`
          : `${t("common.notReady")} (${readiness.statusTag ?? t("common.missing")}) · ${m.min_tier}`,
        dotColor: tier.color,
        badge: tier.badge,
        shortBadge: tier.shortLabel,
        badgeColor: tier.color,
        badgeBg: tier.bg,
        badgeBorder: tier.border,
      };
    });

  const transOptions = [...(systemInfo?.transcribers ?? [])]
    .sort((a, b) => getModelTierRank(a.key) - getModelTierRank(b.key))
    .map((tr) => {
      const tier = getModelTier(tr.key, undefined, locale);
      const readiness = getModelReadinessInfo("trans", tr.key, models, muscriptorStatus, ggufStatus, locale);
      const ggufNote =
        tr.key === "muscriptor_gguf"
          ? " · Large(S) / Medium(A+) / Small(B)"
          : "";
      return {
        value: tr.key,
        label: localizeModelTitle(tr.key, tr.name, locale),
        statusBadge: readiness.ready ? undefined : (readiness.statusTag ?? t("common.missing")),
        hint: readiness.ready
          ? `${tier.meaning}${ggufNote}`
          : `${t("common.notReady")} (${readiness.statusTag ?? t("common.missing")})${ggufNote}`,
        dotColor: tier.color,
        badge: tier.badge,
        shortBadge: tier.shortLabel,
        badgeColor: tier.color,
        badgeBg: tier.bg,
        badgeBorder: tier.border,
      };
    });

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto space-y-5">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
          {/* 卡片 1：计算设备、语言与默认引擎 */}
          <Card className="p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <Sliders className="w-4 h-4 text-primary shrink-0" />
                <h2 className="text-[15px] font-semibold text-ink-primary truncate">
                  {t("settings.deviceCard")}
                </h2>
              </div>
            </div>

            <div className="space-y-3">
              <div className="space-y-1.5">
                <span className="text-[12px] font-medium text-ink-primary block">
                  {t("settings.languageLabel")}
                </span>
                <Select
                  size="md"
                  value={locale}
                  options={languageOptions}
                  onChange={(v) => void setLocale(v as LocaleCode)}
                  ariaLabel={t("settings.languageLabel")}
                  className="w-full"
                />
                <p className="text-[11px] text-ink-disabled">{t("settings.languageHint")}</p>
              </div>

              <div className="space-y-1.5">
                <span className="text-[12px] font-medium text-ink-primary block">
                  {t("settings.deviceLabel")}
                </span>
                <Select
                  size="md"
                  value={String(settings?.device ?? "auto")}
                  options={deviceOptions}
                  onChange={(v) => void onSaveSettings({ device: v })}
                  ariaLabel={t("settings.deviceLabel")}
                  className="w-full"
                />
                {systemInfo?.gpu && (
                  <p className="text-[11px] text-ink-secondary">
                    {systemInfo.gpu.available
                      ? t("settings.gpuSummary", {
                          backend: (systemInfo.gpu.backend || "cuda").toUpperCase(),
                          name: systemInfo.gpu.name || "GPU",
                          total: (systemInfo.gpu.total_mib / 1024).toFixed(1),
                          free: (
                            Math.max(0, systemInfo.gpu.total_mib - systemInfo.gpu.used_mib) / 1024
                          ).toFixed(1),
                        })
                      : t("settings.gpuCpuSummary")}
                  </p>
                )}
                {(!systemInfo?.gpu?.available || systemInfo?.gpu?.backend === "cpu") &&
                  (systemInfo?.gpu?.legacy_amd_gpu ? (
                    <div className="rounded-[7px] border border-primary/40 bg-primary/10 px-2.5 py-2 text-[11px] text-ink-primary leading-relaxed">
                      {t("settings.legacyAmdHint", { gpu: systemInfo.gpu.legacy_amd_gpu })}
                    </div>
                  ) : (
                    <p className="text-[11px] text-primary/90">{t("settings.oldGpuGgufHint")}</p>
                  ))}
              </div>

              {sepOptions.length > 0 && (
                <div className="space-y-1.5">
                  <span className="text-[12px] font-medium text-ink-primary block">
                    {t("settings.defSepLabel")}
                  </span>
                  <Select
                    size="md"
                    value={settings?.separation_model ?? "bs_roformer_hyperace_2stage"}
                    options={sepOptions}
                    onChange={(v) => void onSaveSettings({ separation_model: v })}
                    ariaLabel={t("settings.defSepLabel")}
                    className="w-full"
                    footer={<ModelTierLegend variant="compact" />}
                  />
                </div>
              )}

              {transOptions.length > 0 && (
                <div className="space-y-1.5">
                  <span className="text-[12px] font-medium text-ink-primary block">
                    {t("settings.defTransLabel")}
                  </span>
                  <Select
                    size="md"
                    value={settings?.transcription_engine ?? "ensemble_pro"}
                    options={transOptions}
                    onChange={(v) => void onSaveSettings({ transcription_engine: v })}
                    ariaLabel={t("settings.defTransLabel")}
                    className="w-full"
                    footer={<ModelTierLegend variant="compact" />}
                  />
                </div>
              )}
            </div>
          </Card>

          {/* 卡片 2：软件安全更新 */}
          <Card className="p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <ShieldCheck className="w-4 h-4 text-secondary shrink-0" />
                <h2 className="text-[15px] font-semibold text-ink-primary truncate">
                  {t("settings.updateCard")}
                </h2>
              </div>
              <Badge tone="primary" className="font-mono shrink-0">
                {t("settings.currentVer", { ver: systemInfo?.version ?? "1.0.1" })}
              </Badge>
            </div>

            <div className="rounded-[9px] border border-line bg-canvas p-3">
              <Switch
                label={t("settings.autoCheck")}
                description={t("settings.autoCheckDesc")}
                checked={settings?.auto_check_update !== false}
                onChange={(v) => void onSaveSettings({ auto_check_update: v })}
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="text-[12px] text-ink-secondary">{t("settings.updateDesc")}</span>
              <div className="flex items-center gap-1.5 shrink-0">
                {hasUpdateAvailable && !downloadingUpdate && !installingUpdate && (
                  <button
                    type="button"
                    disabled={checkingUpdate}
                    onClick={() => void onCheckUpdate()}
                    title={t("settings.recheck")}
                    aria-label={t("settings.recheck")}
                    className="h-8 w-8 rounded-[7px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary hover:border-line-strong inline-flex items-center justify-center transition-colors disabled:opacity-45"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${checkingUpdate ? "animate-spin" : ""}`} />
                  </button>
                )}

                {isUpdateDownloaded ? (
                  <Button
                    variant="secondary"
                    size="sm"
                    icon={<ArrowUpCircle className="w-3.5 h-3.5" />}
                    feedback={installingUpdate ? "loading" : "idle"}
                    disabled={Boolean(systemInfo?.is_dev_git) || installingUpdate}
                    onClick={onRequestImmediateUpdate}
                    className="shrink-0"
                  >
                    {installingUpdate ? t("settings.updating") : t("settings.installUpdate")}
                  </Button>
                ) : hasUpdateAvailable ? (
                  <Button
                    variant="primary"
                    size="sm"
                    icon={<Download className="w-3.5 h-3.5" />}
                    feedback={downloadingUpdate ? "loading" : "idle"}
                    disabled={
                      !updateCheck?.signature_valid ||
                      downloadingUpdate ||
                      Boolean(systemInfo?.is_dev_git)
                    }
                    onClick={() => void onDownloadUpdate()}
                    className="shrink-0"
                  >
                    {downloadingUpdate
                      ? t("settings.downloadingPct", { pct: Math.round(updateDownloadProgress * 100) })
                      : t("settings.downloadUpdate")}
                  </Button>
                ) : (
                  <Button
                    variant="primary"
                    size="sm"
                    icon={<RefreshCw className="w-3.5 h-3.5" />}
                    feedback={checkingUpdate ? "loading" : "idle"}
                    onClick={() => void onCheckUpdate()}
                    className="shrink-0"
                  >
                    {t("settings.checkUpdate")}
                  </Button>
                )}
              </div>
            </div>

            {downloadingUpdate && (
              <div className="rounded-[8px] border border-primary/35 bg-canvas p-2.5 space-y-1.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-ink-secondary truncate">
                    {updateDownloadStage || t("settings.downloadingStage")}
                  </span>
                  <span className="font-mono tabular-nums text-primary font-semibold shrink-0">
                    {Math.round(updateDownloadProgress * 100)}%
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-surface overflow-hidden">
                  <div
                    className="h-full bg-primary transition-all duration-200"
                    style={{ width: `${Math.min(100, Math.max(3, Math.round(updateDownloadProgress * 100)))}%` }}
                  />
                </div>
              </div>
            )}

            {systemInfo?.is_dev_git && (
              <div className="rounded-[7px] border border-status-warning/40 bg-status-warning/10 px-3 py-2 text-[12px] text-status-warning leading-relaxed">
                {t("settings.devGitNotice")}
              </div>
            )}

            {updateCheck?.available && (
              <div className="rounded-[9px] border border-primary/45 bg-canvas p-3.5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-[14px] font-semibold text-ink-primary">
                      {t("settings.foundVer", { ver: updateCheck.latest_version })}
                    </span>
                    <Badge tone={updateCheck.signature_valid ? "success" : "error"}>
                      {updateCheck.signature_valid ? t("settings.sigValid") : t("settings.sigInvalid")}
                    </Badge>
                    {isUpdateDownloaded && <Badge tone="primary">{t("settings.pkgReady")}</Badge>}
                  </div>
                </div>
                {updateCheck.notes && (
                  <pre className="text-[12px] text-ink-secondary whitespace-pre-wrap font-sans leading-relaxed max-h-36 overflow-y-auto">
                    {updateCheck.notes}
                  </pre>
                )}
              </div>
            )}

            {updateMsg && <div className="text-[12px] text-ink-secondary">{updateMsg}</div>}
          </Card>
        </div>

        {/* 独立卡片：FFmpeg (LGPL) 与界面动效 */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
          <Card className="p-5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-primary shrink-0" />
                <h2 className="text-[15px] font-semibold text-ink-primary">{t("settings.uiCard")}</h2>
              </div>
            </div>
            <div className="rounded-[9px] border border-line bg-canvas p-3 space-y-3">
              <Switch
                label={t("settings.disableAnim")}
                description={t("settings.disableAnimDesc")}
                checked={Boolean(settings?.disable_animations)}
                onChange={(v) => void onSaveSettings({ disable_animations: v })}
              />
              <div className="border-t border-line/60 pt-3">
                <Switch
                  label={t("settings.highlightRepaired")}
                  description={t("settings.highlightRepairedDesc")}
                  checked={Boolean(settings?.highlight_repaired_notes)}
                  onChange={(v) => void onSaveSettings({ highlight_repaired_notes: v })}
                />
              </div>
            </div>
          </Card>

          <Card className="p-5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <Download className="w-4 h-4 text-secondary shrink-0" />
                <h2 className="text-[15px] font-semibold text-ink-primary truncate">
                  {t("settings.ffmpegCard")}
                </h2>
              </div>
              <Badge
                tone={ffmpegStatus?.available ? "success" : "warning"}
                dot={Boolean(ffmpegStatus?.available)}
                className="shrink-0"
              >
                {ffmpegStatus?.available
                  ? ffmpegStatus.source === "user"
                    ? t("settings.ffmpegInstalled")
                    : ffmpegStatus.source === "bundled"
                      ? t("settings.ffmpegBundled")
                      : t("settings.ffmpegSystem")
                  : t("common.notReady")}
              </Badge>
            </div>
            <div className="text-[12px] text-ink-secondary leading-relaxed">
              {t("settings.ffmpegDesc")}
            </div>
            {ffmpegStatus?.available && (
              <div className="rounded-[7px] border border-line bg-canvas px-3 py-2 font-mono text-[11px] text-ink-secondary truncate" title={ffmpegStatus.ffmpeg_path}>
                {ffmpegStatus.version ? `${ffmpegStatus.version} · ` : ""}
                {ffmpegStatus.ffmpeg_path}
              </div>
            )}
            {ffmpegTask && (ffmpegTask.status === "running" || ffmpegTask.status === "queued") ? (
              <div className="space-y-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-primary font-medium truncate">
                    {ffmpegTask.stage || t("settings.ffmpegDownloading")}
                  </span>
                  <span className="font-mono tabular-nums text-primary">
                    {Math.round(Math.max(0, ffmpegTask.progress) * 100)}%
                  </span>
                </div>
                <div className="h-2 rounded-full bg-canvas border border-line overflow-hidden">
                  <div
                    className="h-full rounded-full bg-primary transition-all duration-200"
                    style={{ width: `${Math.max(4, Math.round(Math.max(0, ffmpegTask.progress) * 100))}%` }}
                  />
                </div>
                {onCancelFfmpeg && (
                  <div className="flex justify-end">
                    <Button size="sm" variant="ghost" onClick={() => void onCancelFfmpeg()}>
                      {t("settings.ffmpegCancel")}
                    </Button>
                  </div>
                )}
              </div>
            ) : (
              onInstallFfmpeg && (
                <div className="flex justify-end">
                  <Button
                    size="sm"
                    variant={ffmpegStatus?.available ? "outline" : "primary"}
                    icon={<Download className="w-3.5 h-3.5" />}
                    onClick={() => void onInstallFfmpeg()}
                  >
                    {ffmpegStatus?.available
                      ? t("settings.ffmpegReinstall")
                      : t("settings.ffmpegInstall")}
                  </Button>
                </div>
              )
            )}
          </Card>
        </div>

        {/* 卡片 3：存储路径、SoundFont 音色校验与缓存 */}
        <Card className="p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <HardDrive className="w-4 h-4 text-primary shrink-0" />
              <h2 className="text-[15px] font-semibold text-ink-primary truncate">
                {t("settings.storageCard")}
              </h2>
            </div>
            {cacheStats && (
              <Badge tone="neutral" className="font-mono tabular-nums shrink-0">
                {t("settings.totalCacheBadge", { size: cacheStats.total_human })}
              </Badge>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <span className="text-[12px] font-medium text-ink-primary block">
                {t("settings.modelDir")}
              </span>
              <div className="flex items-center gap-2">
                <div
                  title={modelDir}
                  className="flex-1 h-8 rounded-[7px] border border-line bg-canvas px-2.5 flex items-center font-mono text-[12px] text-ink-secondary truncate"
                >
                  {modelDir || t("settings.defaultCacheDir")}
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  icon={<FolderOpen className="w-3.5 h-3.5" />}
                  onClick={() => void handleBrowseModelDir()}
                >
                  {t("settings.chooseDir")}
                </Button>
              </div>
            </div>

            <div className="space-y-1.5">
              <span className="text-[12px] font-medium text-ink-primary block">
                {t("settings.outputDir")}
              </span>
              <div className="flex items-center gap-2">
                <div
                  title={outputDir}
                  className="flex-1 h-8 rounded-[7px] border border-line bg-canvas px-2.5 flex items-center font-mono text-[12px] text-ink-secondary truncate"
                >
                  {outputDir || t("settings.defaultOutputDir")}
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  icon={<FolderOpen className="w-3.5 h-3.5" />}
                  onClick={() => void handleBrowseOutputDir()}
                >
                  {t("settings.chooseDir")}
                </Button>
              </div>
            </div>
          </div>

          {/* SoundFont 音色库 + 校验 */}
          <div className="space-y-1.5 pt-1">
            <span className="text-[12px] font-medium text-ink-primary block">
              {t("settings.soundfont")}
            </span>
            <div className="flex flex-wrap items-center gap-2">
              <div
                title={soundfont || settings?.default_soundfont}
                className="flex-1 min-w-[200px] h-8 rounded-[7px] border border-line bg-canvas px-2.5 flex items-center font-mono text-[12px] text-ink-secondary truncate"
              >
                {soundfont ||
                  t("settings.defaultSfDir", {
                    name: settings?.default_soundfont ?? "MuseScore_General.sf3",
                  })}
              </div>
              <Button
                variant="outline"
                size="sm"
                icon={<FolderOpen className="w-3.5 h-3.5" />}
                onClick={() => void handleBrowseSoundfont()}
              >
                {t("settings.chooseSf")}
              </Button>
              <Button
                variant="secondary"
                size="sm"
                feedback={sfValidating ? "loading" : "idle"}
                onClick={() => void handleValidateSoundfont()}
              >
                {t("settings.validateSf")}
              </Button>
              {soundfont && (
                <Button
                  variant="ghost"
                  size="sm"
                  icon={<RotateCcw className="w-3.5 h-3.5" />}
                  onClick={async () => {
                    setSoundfont("");
                    setSfStatus(null);
                    await onSaveSettings({ soundfont: "" });
                  }}
                >
                  {t("common.reset")}
                </Button>
              )}
            </div>
            {sfStatus && (
              <div
                className={`flex items-center gap-1.5 text-[12px] ${
                  sfStatus.ok ? "text-status-success" : "text-status-error"
                }`}
              >
                {sfStatus.ok ? (
                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                ) : (
                  <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                )}
                <span>{sfStatus.message}</span>
              </div>
            )}
          </div>

          {cacheStats && (
            <div className="rounded-[9px] border border-line bg-canvas p-3 flex flex-wrap items-center justify-between gap-3">
              <div className="text-[12px] text-ink-secondary">{t("settings.cacheCleanHint")}</div>
              <Button
                size="sm"
                variant="outline"
                icon={<Trash2 className="w-3.5 h-3.5" />}
                feedback={cleaning ? "loading" : "idle"}
                disabled={cacheStats.total_bytes === 0}
                onClick={async () => {
                  setCleaning(true);
                  try {
                    await onCleanCache();
                  } finally {
                    setCleaning(false);
                  }
                }}
              >
                {t("settings.cleanAllCacheBtn", { size: cacheStats.total_human })}
              </Button>
            </div>
          )}
        </Card>

        {/* 卡片 4：可折叠高级转写参数 */}
        <Card className="overflow-hidden">
          <button
            type="button"
            onClick={() => setAdvOpen((v) => !v)}
            className="w-full px-5 py-3.5 flex items-center justify-between text-left hover:bg-elevated/40 transition-colors"
          >
            <div className="flex items-center gap-2 min-w-0">
              <Sliders className="w-4 h-4 text-ink-secondary shrink-0" />
              <span className="text-[14px] font-semibold text-ink-primary truncate">
                {t("settings.advParams")}
              </span>
              <span className="text-[12px] text-ink-disabled truncate hidden sm:inline">
                {t("settings.advHint")}
              </span>
            </div>
            {advOpen ? (
              <ChevronUp className="w-4 h-4 text-ink-secondary shrink-0" />
            ) : (
              <ChevronDown className="w-4 h-4 text-ink-secondary shrink-0" />
            )}
          </button>

          <div className="ojo-collapse" data-open={advOpen ? "true" : "false"}>
            <div className="ojo-collapse-inner">
              <div className="px-5 pb-5 pt-2 border-t border-line space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5 text-[12px]">
                <label className="rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">{t("settings.advOnset")}</span>
                    <NumericInput
                      step={0.05}
                      min={0.05}
                      max={0.95}
                      value={adv.onset_threshold}
                      onChangeValue={(v) => setAdv((p) => ({ ...p, onset_threshold: v }))}
                      className="w-16 h-7 rounded-[6px] border border-line bg-surface px-2 text-right font-mono tabular-nums text-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-primary"
                    />
                  </div>
                  <p className="text-[11px] text-ink-secondary leading-relaxed">
                    {t("settings.advOnsetDesc")}
                  </p>
                </label>

                <label className="rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">{t("settings.advFrame")}</span>
                    <NumericInput
                      step={0.05}
                      min={0.05}
                      max={0.95}
                      value={adv.frame_threshold}
                      onChangeValue={(v) => setAdv((p) => ({ ...p, frame_threshold: v }))}
                      className="w-16 h-7 rounded-[6px] border border-line bg-surface px-2 text-right font-mono tabular-nums text-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-primary"
                    />
                  </div>
                  <p className="text-[11px] text-ink-secondary leading-relaxed">
                    {t("settings.advFrameDesc")}
                  </p>
                </label>

                <label className="rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">{t("settings.advMinLen")}</span>
                    <NumericInput
                      step={10}
                      min={10}
                      max={1000}
                      value={adv.minimum_note_length}
                      onChangeValue={(v) => setAdv((p) => ({ ...p, minimum_note_length: v }))}
                      className="w-16 h-7 rounded-[6px] border border-line bg-surface px-2 text-right font-mono tabular-nums text-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-primary"
                    />
                  </div>
                  <p className="text-[11px] text-ink-secondary leading-relaxed">
                    {t("settings.advMinLenDesc")}
                  </p>
                </label>

                <label className="rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">{t("settings.advSegSize")}</span>
                    <NumericInput
                      step={1}
                      min={4}
                      max={64}
                      value={adv.segment_size}
                      onChangeValue={(v) => setAdv((p) => ({ ...p, segment_size: v }))}
                      className="w-16 h-7 rounded-[6px] border border-line bg-surface px-2 text-right font-mono tabular-nums text-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-primary"
                    />
                  </div>
                  <p className="text-[11px] text-ink-secondary leading-relaxed">
                    {t("settings.advSegSizeDesc")}
                  </p>
                </label>

                <label className="sm:col-span-2 lg:col-span-2 rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">{t("settings.advSegHop")}</span>
                    <NumericInput
                      step={1}
                      min={2}
                      max={32}
                      value={adv.segment_hop}
                      onChangeValue={(v) => setAdv((p) => ({ ...p, segment_hop: v }))}
                      className="w-16 h-7 rounded-[6px] border border-line bg-surface px-2 text-right font-mono tabular-nums text-ink-primary focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-primary"
                    />
                  </div>
                  <p className="text-[11px] text-ink-secondary leading-relaxed">
                    {t("settings.advSegHopDesc")}
                  </p>
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 rounded-[9px] border border-line bg-canvas p-3">
                <Switch
                  label={t("settings.advDiscardHalf")}
                  description={t("settings.advDiscardHalfDesc")}
                  checked={adv.discard_second_half}
                  onChange={(v) => setAdv((p) => ({ ...p, discard_second_half: v }))}
                />
                <Switch
                  label={t("settings.advMerge")}
                  description={t("settings.advMergeDesc")}
                  checked={adv.merge_incomplete}
                  onChange={(v) => setAdv((p) => ({ ...p, merge_incomplete: v }))}
                />
              </div>

              <div className="flex items-center justify-end gap-2">
                <Button
                  size="sm"
                  variant="ghost"
                  icon={<RotateCcw className="w-3.5 h-3.5" />}
                  onClick={() => setAdv(DEFAULT_ADV)}
                >
                  {t("settings.advReset")}
                </Button>
                <Button
                  size="sm"
                  variant="primary"
                  feedback={savingAdv ? "loading" : advSaved ? "success" : "idle"}
                  onClick={() => void handleSaveAdv()}
                >
                  {advSaved ? t("settings.advSaved") : t("settings.advSave")}
                </Button>
              </div>
              </div>
            </div>
          </div>
        </Card>

        {/* 卡片 5：开源组件许可合规摘要 */}
        <Card className="p-5 space-y-2.5">
          <div className="flex items-center gap-2">
            <FileText className="w-4 h-4 text-ink-secondary" />
            <h2 className="text-[14px] font-semibold text-ink-primary">{t("settings.licensesTitle")}</h2>
          </div>
          <ul className="text-[12px] text-ink-secondary space-y-1 leading-relaxed list-disc list-inside">
            <li>
              <strong>Transkun 2.0 / Demucs / BS-RoFormer / ViperX / BTC-ISMIR19 / RMVPE / uiverse-io/galaxy</strong>：MIT License
            </li>
            <li>
              <strong>Aria-AMT</strong>：Apache-2.0 License
            </li>
            <li>
              <strong>ByteDance High-Res Piano</strong>：{t("settings.licByteDance")}
            </li>
            <li>
              <strong>MuScriptor (Medium / Large / GGUF)</strong>：{t("settings.licMuScriptor")}
            </li>
            <li>
              <strong>ADTOF Drum Transcription</strong>：{t("settings.licAdtof")}
            </li>
            <li>
              <strong>FFmpeg (LGPL Build)</strong>：{t("settings.licFfmpeg")}
            </li>
          </ul>
        </Card>
      </div>
    </div>
  );
};
