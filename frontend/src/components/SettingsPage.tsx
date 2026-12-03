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
import { getModelTier, getModelTierRank } from "../constants/modelColors";
import type {
  AdvancedTranscribeParams,
  AppSettings,
  CacheStats,
  SoundfontValidateResult,
  SystemInfo,
  UpdateCheckResult,
} from "../types/api";

export interface SettingsPageProps {
  settings: AppSettings | null;
  systemInfo: SystemInfo | null;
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

  useEffect(() => {
    if (settings) {
      setModelDir(settings.model_dir ?? "");
      setOutputDir(settings.output_dir ?? "");
      setSoundfont(settings.soundfont ?? "");
      setAdv(settings.advanced_transcribe ?? DEFAULT_ADV);
    }
  }, [settings]);

  const handleBrowseModelDir = async () => {
    const dir = await omipClient.pickDirectory("选择模型权重存放目录", modelDir || undefined);
    if (dir) {
      setModelDir(dir);
      await onSaveSettings({ model_dir: dir });
    }
  };

  const handleBrowseOutputDir = async () => {
    const dir = await omipClient.pickDirectory("选择默认导出输出目录", outputDir || undefined);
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
        message: err instanceof Error ? err.message : "SoundFont 校验失败",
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

  const deviceOptions = [
    { value: "auto", label: "自动探测（优先 CUDA GPU）", hint: "推荐 · 不可用时无缝回退 CPU" },
    { value: "cuda", label: "CUDA GPU 加速", hint: "NVIDIA 独立显卡" },
    { value: "cpu", label: "仅 CPU 运算", hint: "低功耗兼容模式" },
  ];

  const sepOptions = [...(systemInfo?.separation_models ?? [])]
    .sort((a, b) => getModelTierRank(a.key) - getModelTierRank(b.key))
    .map((m) => {
      const tier = getModelTier(m.key);
      return {
        value: m.key,
        label: m.label,
        hint: `${tier.meaning} · 最低 ${m.min_tier}`,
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
    .map((t) => {
      const tier = getModelTier(t.key);
      return {
        value: t.key,
        label: t.name,
        hint: tier.meaning,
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
          {/* 卡片 1：计算设备与默认引擎 */}
          <Card className="p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-primary" />
                <h2 className="text-[15px] font-semibold text-ink-primary">
                  计算设备与默认模型
                </h2>
              </div>
            </div>

            <div className="space-y-3">
              <div className="space-y-1.5">
                <span className="text-[12px] font-medium text-ink-primary block">计算设备</span>
                <Select
                  size="md"
                  value={String(settings?.device ?? "auto")}
                  options={deviceOptions}
                  onChange={(v) => void onSaveSettings({ device: v })}
                  ariaLabel="选择计算设备"
                  className="w-full"
                />
                {systemInfo?.gpu?.summary && (
                  <p className="text-[11px] text-ink-secondary">{systemInfo.gpu.summary}</p>
                )}
              </div>

              {sepOptions.length > 0 && (
                <div className="space-y-1.5">
                  <span className="text-[12px] font-medium text-ink-primary block">
                    默认分轨模型
                  </span>
                  <Select
                    size="md"
                    value={settings?.separation_model ?? "bs_roformer_6s"}
                    options={sepOptions}
                    onChange={(v) => void onSaveSettings({ separation_model: v })}
                    ariaLabel="选择默认分轨模型"
                    className="w-full"
                    footer={<ModelTierLegend variant="compact" />}
                  />
                </div>
              )}

              {transOptions.length > 0 && (
                <div className="space-y-1.5">
                  <span className="text-[12px] font-medium text-ink-primary block">
                    默认转写引擎
                  </span>
                  <Select
                    size="md"
                    value={settings?.transcription_engine ?? "ensemble_pro"}
                    options={transOptions}
                    onChange={(v) => void onSaveSettings({ transcription_engine: v })}
                    ariaLabel="选择默认转写引擎"
                    className="w-full"
                    footer={<ModelTierLegend variant="compact" />}
                  />
                </div>
              )}
            </div>
          </Card>

          {/* 卡片 2：软件安全更新（移除 URL 编辑框，仅保留按钮 + 开机自动检查开关） */}
          <Card className="p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-secondary" />
                <h2 className="text-[15px] font-semibold text-ink-primary">软件版本与自动更新</h2>
              </div>
              <Badge tone="primary" className="font-mono">
                当前版本 v{systemInfo?.version ?? "1.0.1"}
              </Badge>
            </div>

            <div className="rounded-[9px] border border-line bg-canvas p-3">
              <Switch
                label="每次启动自动检查更新"
                description="启动工作台后后台静默检查新版本，发现新版时在顶部提示（默认开启）"
                checked={settings?.auto_check_update !== false}
                onChange={(v) => void onSaveSettings({ auto_check_update: v })}
              />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="text-[12px] text-ink-secondary">
                支持 Ed25519 数字签名与 SHA256 校验，无损升级不覆盖模型与环境。
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                {hasUpdateAvailable && !downloadingUpdate && !installingUpdate && (
                  <button
                    type="button"
                    disabled={checkingUpdate}
                    onClick={() => void onCheckUpdate()}
                    title="重新检查版本"
                    aria-label="重新检查版本"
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
                    {installingUpdate ? "正在静默更新..." : "立即更新"}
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
                      ? `下载更新 ${Math.round(updateDownloadProgress * 100)}%`
                      : "下载更新"}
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
                    检查更新
                  </Button>
                )}
              </div>
            </div>

            {downloadingUpdate && (
              <div className="rounded-[8px] border border-primary/35 bg-canvas p-2.5 space-y-1.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-ink-secondary truncate">
                    {updateDownloadStage || "正在下载更新包并校验完整性..."}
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
                当前处于 Git 源码开发目录，请使用 <code className="font-mono">git pull</code> 同步代码。
              </div>
            )}

            {updateCheck?.available && (
              <div className="rounded-[9px] border border-primary/45 bg-canvas p-3.5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-[14px] font-semibold text-ink-primary">
                      发现新版本 v{updateCheck.latest_version}
                    </span>
                    <Badge tone={updateCheck.signature_valid ? "success" : "error"}>
                      {updateCheck.signature_valid ? "Ed25519 验签通过" : "签名异常"}
                    </Badge>
                    {isUpdateDownloaded && <Badge tone="primary">安装包已就绪</Badge>}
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

        {/* 独立卡片：界面与动效偏好 */}
        <Card className="p-5 space-y-3">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-primary" />
            <h2 className="text-[15px] font-semibold text-ink-primary">界面与动效偏好</h2>
          </div>
          <div className="rounded-[9px] border border-line bg-canvas p-3">
            <Switch
              label="关闭动画效果"
              description="默认关闭（保留丝滑过渡与交互动效）；开启后立即禁用全站动画，适合低配电脑或偏好纯静态界面"
              checked={Boolean(settings?.disable_animations)}
              onChange={(v) => void onSaveSettings({ disable_animations: v })}
            />
          </div>
        </Card>

        {/* 卡片 3：存储路径、SoundFont 音色校验与缓存 */}
        <Card className="p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <HardDrive className="w-4 h-4 text-primary" />
              <h2 className="text-[15px] font-semibold text-ink-primary">
                目录路径、SoundFont 音色库与缓存
              </h2>
            </div>
            {cacheStats && (
              <Badge tone="neutral" className="font-mono tabular-nums">
                缓存总计 {cacheStats.total_human}
              </Badge>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* 模型目录 */}
            <div className="space-y-1.5">
              <span className="text-[12px] font-medium text-ink-primary block">
                模型权重根目录
              </span>
              <div className="flex items-center gap-2">
                <div
                  title={modelDir}
                  className="flex-1 h-8 rounded-[7px] border border-line bg-canvas px-2.5 flex items-center font-mono text-[12px] text-ink-secondary truncate"
                >
                  {modelDir || "默认缓存目录"}
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  icon={<FolderOpen className="w-3.5 h-3.5" />}
                  onClick={() => void handleBrowseModelDir()}
                >
                  选择目录
                </Button>
              </div>
            </div>

            {/* 输出目录 */}
            <div className="space-y-1.5">
              <span className="text-[12px] font-medium text-ink-primary block">
                默认输出目录（分轨 WAV / MIDI）
              </span>
              <div className="flex items-center gap-2">
                <div
                  title={outputDir}
                  className="flex-1 h-8 rounded-[7px] border border-line bg-canvas px-2.5 flex items-center font-mono text-[12px] text-ink-secondary truncate"
                >
                  {outputDir || "项目默认 output/"}
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  icon={<FolderOpen className="w-3.5 h-3.5" />}
                  onClick={() => void handleBrowseOutputDir()}
                >
                  选择目录
                </Button>
              </div>
            </div>
          </div>

          {/* SoundFont 音色库 + 校验 */}
          <div className="space-y-1.5 pt-1">
            <span className="text-[12px] font-medium text-ink-primary block">
              SoundFont 试听音色库（.sf2 / .sf3 · 留空使用随包 MuseScore General）
            </span>
            <div className="flex flex-wrap items-center gap-2">
              <div
                title={soundfont || settings?.default_soundfont}
                className="flex-1 min-w-[200px] h-8 rounded-[7px] border border-line bg-canvas px-2.5 flex items-center font-mono text-[12px] text-ink-secondary truncate"
              >
                {soundfont || `默认随包音色 (${settings?.default_soundfont ?? "MuseScore_General.sf3"})`}
              </div>
              <Button
                variant="outline"
                size="sm"
                icon={<FolderOpen className="w-3.5 h-3.5" />}
                onClick={() => void handleBrowseSoundfont()}
              >
                选择音色
              </Button>
              <Button
                variant="secondary"
                size="sm"
                feedback={sfValidating ? "loading" : "idle"}
                onClick={() => void handleValidateSoundfont()}
              >
                校验音色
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
                  恢复默认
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
              <div className="text-[12px] text-ink-secondary">
                可清理临时解码、MIDI 预览渲染缓存与运行日志（详细分类可前往「任务队列」页面查看）。
              </div>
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
                一键清理全部缓存 ({cacheStats.total_human})
              </Button>
            </div>
          )}
        </Card>

        {/* 卡片 4：可折叠高级转写参数（通俗大白话解释） */}
        <Card className="overflow-hidden">
          <button
            type="button"
            onClick={() => setAdvOpen((v) => !v)}
            className="w-full px-5 py-3.5 flex items-center justify-between text-left hover:bg-elevated/40 transition-colors"
          >
            <div className="flex items-center gap-2">
              <Sliders className="w-4 h-4 text-ink-secondary" />
              <span className="text-[14px] font-semibold text-ink-primary">
                进阶微调参数（一般保持默认即可）
              </span>
              <span className="text-[12px] text-ink-disabled">
                按键灵敏度 / 忽略极短碎音 / 长音频分段处理规则
              </span>
            </div>
            {advOpen ? (
              <ChevronUp className="w-4 h-4 text-ink-secondary" />
            ) : (
              <ChevronDown className="w-4 h-4 text-ink-secondary" />
            )}
          </button>

          <div className="ojo-collapse" data-open={advOpen ? "true" : "false"}>
            <div className="ojo-collapse-inner">
              <div className="px-5 pb-5 pt-2 border-t border-line space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5 text-[12px]">
                <label className="rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">按键触发灵敏度</span>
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
                    数值越小越容易识别轻弹的音（但太低会多出杂音），默认 0.50 最平衡。
                  </p>
                </label>

                <label className="rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">按住保持灵敏度</span>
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
                    控制每个音符持续的时长：数值越小音符延得越长，越大越干脆，默认 0.30。
                  </p>
                </label>

                <label className="rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">最短保留音符 (毫秒)</span>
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
                    比这个时长还短的一闪而过杂点直接丢弃（默认 60ms = 0.06 秒）。
                  </p>
                </label>

                <label className="rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">单次识别切片时长 (秒)</span>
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
                    把整首歌切成几秒一段交给 AI 识别（默认 16 秒，太大更耗显存）。
                  </p>
                </label>

                <label className="rounded-[8px] border border-line bg-canvas p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink-primary">切片每次前进长度 (秒)</span>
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
                    建议保持切片长度的一半以对齐 50% 重叠（默认 8 秒）；过小会增加重叠接缝误差并拖慢速度。
                  </p>
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 rounded-[9px] border border-line bg-canvas p-3">
                <Switch
                  label="舍弃切片后半段（更稳重但速度减半）"
                  description="开启后只采用每段前半更可靠的识别结果，减少分段接缝误差"
                  checked={adv.discard_second_half}
                  onChange={(v) => setAdv((p) => ({ ...p, discard_second_half: v }))}
                />
                <Switch
                  label="自动拼接跨段切断的长音"
                  description="当长按音符正好跨越两段切片边界时自动粘回成一个完整长音（建议开启）"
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
                  恢复默认参数
                </Button>
                <Button
                  size="sm"
                  variant="primary"
                  feedback={savingAdv ? "loading" : advSaved ? "success" : "idle"}
                  onClick={() => void handleSaveAdv()}
                >
                  {advSaved ? "已保存参数" : "保存高级参数"}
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
            <h2 className="text-[14px] font-semibold text-ink-primary">第三方开源组件与权重许可</h2>
          </div>
          <ul className="text-[12px] text-ink-secondary space-y-1 leading-relaxed list-disc list-inside">
            <li>
              <strong>Transkun 2.0 / Demucs / BS-RoFormer / uiverse-io/galaxy</strong>：MIT License
            </li>
            <li>
              <strong>Aria-AMT</strong>：Apache-2.0 License
            </li>
            <li>
              <strong>ByteDance High-Res Piano</strong>：代码 MIT / 权重 CC BY 4.0（Qiuqiang Kong et al.）
            </li>
            <li>
              <strong>MuScriptor Medium</strong>：CC BY-NC 4.0（仅限个人学习与非商业用途）
            </li>
          </ul>
        </Card>
      </div>
    </div>
  );
};
