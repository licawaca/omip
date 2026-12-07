import React, { useEffect, useRef, useState } from "react";
import {
  Download,
  Trash2,
  KeyRound,
  XCircle,
  Split,
  Piano,
  FolderOpen,
  Wrench,
  Sparkles,
  ChevronDown,
  ChevronUp,
  Search,
  Check,
  Wand2,
} from "lucide-react";
import { Badge, Button, Card } from "./ui";
import { MuScriptorWizardModal } from "./MuScriptorWizardModal";
import { ModelTierLegend } from "./ModelTierLegend";
import { getModelTier, getModelTierRank } from "../constants/modelColors";
import {
  WORKFLOW_PRESETS,
  evaluateWorkflowPreset,
  type WorkflowPreset,
} from "../constants/workflowPresets";
import {
  localizeApproxSize,
  localizeModelRole,
  localizeModelTitle,
  useI18n,
  type MessageKey,
} from "../i18n";
import type { ModelInfo, MuScriptorGgufStatus, MuScriptorStatus, TaskRecord } from "../types/api";

export interface ModelsPageProps {
  models: ModelInfo[];
  modelDir: string;
  muscriptorStatus: MuScriptorStatus | null;
  ggufStatus?: MuScriptorGgufStatus | null;
  tasks: TaskRecord[];
  activePresetId?: string | null;
  onApplyWorkflowPreset?: (preset: WorkflowPreset) => void;
  highlightModelKey?: string | null;
  onClearHighlight?: () => void;
  onDownloadModel: (key: string) => Promise<void>;
  onCancelModel: (key: string) => Promise<void>;
  onDeleteModel: (key: string) => Promise<void>;
  onInstallMuScriptorRuntime: () => Promise<void>;
  onRefreshModels: () => Promise<void>;
  onRefreshMuScriptor: () => Promise<void>;
}

const SEP_PRIMARY_KEYS = new Set([
  "bs_roformer_hyperace",
  "bs_roformer_6s",
  "bs_roformer_resurrection",
]);

const TRANS_PRIMARY_KEYS = new Set([
  "transkun",
  "muscriptor_gguf_medium",
  "muscriptor_medium",
]);

const MODEL_META: Record<
  string,
  {
    title: string;
    role: string;
    approxSize: string;
    license: string;
    group: "sep" | "preprocess" | "trans";
  }
> = {
  bs_roformer_hyperace: {
    title: "BS-RoFormer HyperACE v2",
    role: "日常主力 2 轨（人声 11.39 / 伴奏 17.70 dB），可单独拆人声/伴奏，也作为「HyperACE 两阶段超净 6 轨」的一阶段引擎。",
    approxSize: "约 275 MB",
    license: "MIT",
    group: "sep",
  },
  bs_roformer_resurrection: {
    title: "BS-RoFormer Resurrection",
    role: "难啃流行混音备选：伴奏提取专精微调版，对厚和声、强压缩流行歌的人声剥离更干脆，可独立拆 2 轨或联合 6 轨运行。",
    approxSize: "约 195 MB",
    license: "MIT",
    group: "sep",
  },
  bs_roformer_revive2: {
    title: "BS-RoFormer Revive 2",
    role: "超低串音去人声备选：Bleedless（抗串音残余）评分极高的版本，专攻难清干净的人声/伴奏分离。",
    approxSize: "约 610 MB",
    license: "MIT",
    group: "sep",
  },
  dereverb_mel_band_roformer: {
    title: "Mel-Band RoFormer 去混响",
    role: "独立「去混响预处理」开关专用模型（anvuew less-aggressive，SDR 18.81 dB），专治 Live / 大厅混响导致的音符粘连与鬼音。",
    approxSize: "约 871 MB",
    license: "GPL-3.0",
    group: "preprocess",
  },
  bs_roformer_6s: {
    title: "BS-RoFormer 6 轨（含钢琴）",
    role: "可将歌曲拆成钢琴、吉他、人声、鼓组、贝斯与其他伴奏共 6 条独立音轨，也是两阶段超净 6 轨的二阶段必装引擎。",
    approxSize: "约 699 MB",
    license: "MIT",
    group: "sep",
  },
  bs_roformer_vocals: {
    title: "BS-RoFormer ViperX 2 轨",
    role: "经典 ViperX-1297 人声/伴奏旗舰（SDR 12.98 dB），可独立拆 2 轨或联合 6 轨跑兼容模式两阶段分离。",
    approxSize: "约 610 MB",
    license: "MIT",
    group: "sep",
  },
  bs_roformer_4s: {
    title: "BS-RoFormer 4 轨",
    role: "MUSDB18 高精度 4 轨超精分离模型（人声 / 鼓组 / 贝斯 / 其他伴奏），信噪比高于传统 Demucs。",
    approxSize: "约 527 MB",
    license: "MIT",
    group: "sep",
  },
  demucs_ft: {
    title: "Demucs htdemucs_ft",
    role: "经典高精度 4 轨分离模型（共 4 个分片权重），适合与 BS-RoFormer 对比人声和伴奏听感。",
    approxSize: "约 320 MB",
    license: "MIT",
    group: "sep",
  },
  demucs: {
    title: "Demucs htdemucs",
    role: "轻量 4 轨省空间版本，适合 4GB 显存或纯 CPU 电脑快速分离兜底。",
    approxSize: "约 80 MB",
    license: "MIT",
    group: "sep",
  },
  transkun: {
    title: "Transkun 2.0",
    role: "速度快、起音准的主力钢琴转写引擎（权重已随软件内置，点击下载即可秒级复制就绪）。",
    approxSize: "约 54 MB",
    license: "MIT",
    group: "trans",
  },
  aria_amt: {
    title: "Aria-AMT",
    role: "擅长大混响录音室、现场实录钢琴，已针对极弱音防漏和长曲防截断专项优化。",
    approxSize: "约 446 MB",
    license: "Apache-2.0",
    group: "trans",
  },
  bytedance_hr: {
    title: "ByteDance High-Res",
    role: "纯钢琴和弦与延音踏板判定稳健；遇到非钢琴混合编曲时易出现偏差，复杂曲目建议优选 S 旗舰或 A+ 次旗舰模型。",
    approxSize: "约 165 MB",
    license: "CC BY 4.0",
    group: "trans",
  },
  muscriptor_medium: {
    title: "MuScriptor Medium (307M)",
    role: "多乐器高精度大模型（约 1.2 GB），内置声学防漏防错双校与低音/时序校准；需绑定免费 HF 密钥后下载。",
    approxSize: "约 1.2 GB",
    license: "CC BY-NC 4.0",
    group: "trans",
  },
  muscriptor_large: {
    title: "MuScriptor Large (1.4B · 旗舰)",
    role: "48 层 1.4B 全参数多乐器旗舰大模型（CUDA BF16 显存约 3.5 GB 适配 8G 显卡），复杂编曲与密度远超 Medium；共用 HF 密钥。",
    approxSize: "约 5.1 GB",
    license: "CC BY-NC 4.0",
    group: "trans",
  },
  muscriptor_gguf_small: {
    title: "MuScriptor GGUF · Small",
    role: "免 Token / 原生极速：muscriptor.cpp 原生量化小模型（约 200 MB），支持 Vulkan A/I/N 全显卡与纯 CPU 实时流式出音。",
    approxSize: "约 200 MB",
    license: "CC BY-NC 4.0",
    group: "trans",
  },
  muscriptor_gguf_medium: {
    title: "MuScriptor GGUF · Medium",
    role: "免 Token / 全显卡主力：muscriptor.cpp 原生量化均衡模型（约 590 MB），支持边转边画音符与断点续跑。",
    approxSize: "约 590 MB",
    license: "CC BY-NC 4.0",
    group: "trans",
  },
  muscriptor_gguf_large: {
    title: "MuScriptor GGUF · Large",
    role: "免 Token / 1.4B 旗舰：muscriptor.cpp 全参数量化大模型（约 2.6 GB），免 PyTorch 享最高多乐器与复杂钢琴细节精度。",
    approxSize: "约 2.6 GB",
    license: "CC BY-NC 4.0",
    group: "trans",
  },
  beat_this: {
    title: "Beat This 节拍模型",
    role: "CPJKU 深度学习节拍、强拍与真实拍号追踪模型，未下载时自动使用 librosa 节拍兜底。",
    approxSize: "约 80 MB",
    license: "MIT",
    group: "trans",
  },
  btc_chord: {
    title: "BTC-ISMIR19 和弦模型",
    role: "170 类双向 Transformer 神经网络和弦识别（约 12 MB），驱动五线谱与瀑布流和弦栏。",
    approxSize: "约 12 MB",
    license: "MIT",
    group: "trans",
  },
  vocal_rmvpe: {
    title: "RMVPE 人声主旋律",
    role: "抗混响、抗伴奏强力人声基频提取引擎，直接输出单声部主旋律 MIDI（建议选分离后的人声轨使用）。",
    approxSize: "约 173 MB",
    license: "MIT",
    group: "trans",
  },
  drum_adtof: {
    title: "ADTOF 架子鼓专精",
    role: "Frame-RNN 鼓组专精引擎，精准识别底鼓/军鼓/踩镲/桶鼓/吊镲并输出标准 GM 10 通道鼓轨。",
    approxSize: "约 4 MB",
    license: "CC BY-NC-SA 4.0",
    group: "trans",
  },
};

function fmtSize(bytes: number, approx?: string): string {
  if (!bytes || bytes <= 0) return approx ?? "--";
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
}

export const ModelsPage: React.FC<ModelsPageProps> = ({
  models,
  modelDir,
  muscriptorStatus,
  ggufStatus = null,
  tasks,
  activePresetId = null,
  onApplyWorkflowPreset,
  highlightModelKey = null,
  onClearHighlight,
  onDownloadModel,
  onCancelModel,
  onDeleteModel,
  onInstallMuScriptorRuntime,
  onRefreshModels,
  onRefreshMuScriptor,
}) => {
  const { locale, t } = useI18n();
  const [wizardOpen, setWizardOpen] = useState(false);
  const [wizardTargetKey, setWizardTargetKey] = useState<string>("muscriptor_medium");
  const [wizardInitialStep, setWizardInitialStep] = useState<1 | 2 | 3 | 4>(1);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [flashingKey, setFlashingKey] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<"all" | "ready" | "missing">("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [sepExpanded, setSepExpanded] = useState(false);
  const [transExpanded, setTransExpanded] = useState(false);
  const cardRefs = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    if (!highlightModelKey) return;
    setStatusFilter("all");
    setSearchQuery("");
    const mappedGroup = MODEL_META[highlightModelKey]?.group;
    if (mappedGroup === "sep" || highlightModelKey.includes("roformer") || highlightModelKey.includes("demucs")) {
      if (!SEP_PRIMARY_KEYS.has(highlightModelKey)) setSepExpanded(true);
    } else if (!TRANS_PRIMARY_KEYS.has(highlightModelKey) && !highlightModelKey.includes("dereverb")) {
      setTransExpanded(true);
    }
    setFlashingKey(highlightModelKey);
    const scrollTimer = window.setTimeout(() => {
      const targetEl = cardRefs.current[highlightModelKey];
      targetEl?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 80);
    const clearTimer = window.setTimeout(() => {
      setFlashingKey(null);
      onClearHighlight?.();
    }, 2600);
    return () => {
      window.clearTimeout(scrollTimer);
      window.clearTimeout(clearTimer);
    };
  }, [highlightModelKey, onClearHighlight]);

  const handleAction = async (key: string, fn: () => Promise<void>) => {
    setBusyKey(key);
    try {
      await fn();
      await onRefreshModels();
    } finally {
      setBusyKey(null);
    }
  };

  const resolveGroup = (m: ModelInfo): "sep" | "preprocess" | "trans" => {
    const mapped = MODEL_META[m.key]?.group;
    if (mapped) return mapped;
    if (m.key.includes("dereverb")) return "preprocess";
    if (m.key.includes("roformer") || m.key.includes("demucs")) return "sep";
    return "trans";
  };

  const matchesFilterAndSearch = (m: ModelInfo): boolean => {
    if (statusFilter === "ready" && !m.ready) return false;
    if (statusFilter === "missing" && m.ready) return false;
    const q = searchQuery.trim().toLowerCase();
    if (!q) return true;
    const meta = MODEL_META[m.key];
    const locTitle = localizeModelTitle(m.key, meta?.title ?? m.label, locale);
    const locRole = localizeModelRole(m.key, meta?.role ?? m.note, locale);
    const hay = `${m.key} ${m.label ?? ""} ${meta?.title ?? ""} ${meta?.role ?? ""} ${locTitle} ${locRole}`.toLowerCase();
    return hay.includes(q);
  };

  const readyTotalCount = models.filter((m) => m.ready).length;
  const missingTotalCount = models.length - readyTotalCount;

  const sepAllSorted = models
    .filter((m) => resolveGroup(m) === "sep")
    .sort((a, b) => getModelTierRank(a.key, a.tier) - getModelTierRank(b.key, b.tier));
  const sepFiltered = sepAllSorted.filter(matchesFilterAndSearch);
  const sepPrimaryList = sepFiltered.filter((m) => SEP_PRIMARY_KEYS.has(m.key));
  const sepSecondaryList = sepFiltered.filter((m) => !SEP_PRIMARY_KEYS.has(m.key));

  const preprocessModels = models
    .filter((m) => resolveGroup(m) === "preprocess")
    .filter(matchesFilterAndSearch)
    .sort((a, b) => getModelTierRank(a.key, a.tier) - getModelTierRank(b.key, b.tier));

  const transAllSorted = models
    .filter((m) => resolveGroup(m) === "trans")
    .sort((a, b) => getModelTierRank(a.key, a.tier) - getModelTierRank(b.key, b.tier));
  const transFiltered = transAllSorted.filter(matchesFilterAndSearch);
  const transPrimaryList = transFiltered.filter((m) => TRANS_PRIMARY_KEYS.has(m.key));
  const transSecondaryList = transFiltered.filter((m) => !TRANS_PRIMARY_KEYS.has(m.key));

  const filteringActive = statusFilter !== "all" || searchQuery.trim().length > 0;
  const showSepSecondary = filteringActive || sepExpanded;
  const showTransSecondary = filteringActive || transExpanded;

  const hyperaceReady = Boolean(models.find((m) => m.key === "bs_roformer_hyperace")?.ready);
  const stem6Ready = Boolean(models.find((m) => m.key === "bs_roformer_6s")?.ready);
  const twoStageReadyCount = (hyperaceReady ? 1 : 0) + (stem6Ready ? 1 : 0);
  const twoStageMissingKeys = [
    ...(hyperaceReady ? [] : ["bs_roformer_hyperace"]),
    ...(stem6Ready ? [] : ["bs_roformer_6s"]),
  ];
  const twoStageTier = getModelTier("bs_roformer_hyperace_2stage", undefined, locale);
  const twoStageDownloading = tasks.some(
    (tk) =>
      tk.kind === "download" &&
      (tk.meta?.model_key === "bs_roformer_hyperace" || tk.meta?.model_key === "bs_roformer_6s") &&
      (tk.status === "queued" || tk.status === "running")
  );

  const ensembleMembersReady = ["transkun", "aria_amt", "bytedance_hr"].filter((k) =>
    models.some((m) => m.key === k && m.ready)
  ).length;
  const ensembleTier = getModelTier("ensemble_pro", undefined, locale);
  const ultraMuscriptorKey = (
    ["muscriptor_large", "muscriptor_medium", "muscriptor_gguf_large", "muscriptor_gguf_medium"].find((mk) => {
      if (mk.startsWith("muscriptor_gguf_")) {
        return Boolean(ggufStatus?.binary_found) && models.some((m) => m.key === mk && m.ready);
      }
      return (
        models.some((m) => m.key === mk && m.ready && m.package_installed !== false) &&
        muscriptorStatus?.package_installed !== false
      );
    }) ?? null
  );
  const ultraReady = ensembleMembersReady >= 2 && ultraMuscriptorKey !== null;
  const ultraTier = getModelTier("ensemble_ultra", undefined, locale);

  const handleBatchDownloadMissing = async (preset: WorkflowPreset, missingKeys: string[]) => {
    const gated = missingKeys.find(
      (k) => (k === "muscriptor_medium" || k === "muscriptor_large") && !muscriptorStatus?.has_token
    );
    const directKeys = missingKeys.filter(
      (k) => !((k === "muscriptor_medium" || k === "muscriptor_large") && !muscriptorStatus?.has_token)
    );
    setBusyKey(`preset:${preset.id}`);
    try {
      await Promise.all(directKeys.map((k) => onDownloadModel(k)));
      if (gated) {
        setWizardTargetKey(gated);
        setWizardInitialStep(1);
        setWizardOpen(true);
      }
      await onRefreshModels();
    } finally {
      setBusyKey(null);
    }
  };

  const renderModelCard = (m: ModelInfo) => {
    const rawMeta = MODEL_META[m.key] ?? {
      title: m.label || m.key,
      role: m.note || "",
      approxSize: "--",
      license: m.license || "",
      group: "trans" as const,
    };
    const meta = {
      ...rawMeta,
      title: localizeModelTitle(m.key, rawMeta.title, locale),
      role: localizeModelRole(m.key, rawMeta.role, locale),
      approxSize: localizeApproxSize(rawMeta.approxSize, locale),
    };
    const licenseText = (m.license || meta.license || "").trim();
    const isMuscriptor =
      m.key === "muscriptor_medium" || m.key === "muscriptor_large" || Boolean(m.requires_token);
    const missingRuntime =
      isMuscriptor &&
      m.ready &&
      (m.package_installed === false || muscriptorStatus?.package_installed === false);

    const activeTask = tasks.find(
      (tk) =>
        (tk.kind === "download" || tk.kind === "muscriptor_runtime") &&
        (tk.meta?.model_key === m.key || tk.key === `model:${m.key}:download`) &&
        (tk.status === "queued" || tk.status === "running")
    );
    const failedTask =
      !activeTask && !m.ready
        ? [...tasks]
            .reverse()
            .find(
              (tk) =>
                tk.kind === "download" &&
                (tk.meta?.model_key === m.key || tk.key === `model:${m.key}:download`) &&
                tk.status === "failed" &&
                Boolean(tk.error)
            )
        : undefined;
    const isLicense403Error =
      isMuscriptor &&
      Boolean(failedTask?.error) &&
      (failedTask!.error!.includes("403") ||
        failedTask!.error!.includes("协议") ||
        failedTask!.error!.includes("Agree"));
    const livePct = activeTask
      ? Math.min(100, Math.max(2, Math.round((activeTask.progress ?? 0) * 100)))
      : 0;
    const partialPct =
      m.total_bytes > 0
        ? Math.min(100, Math.round((m.partial_bytes / m.total_bytes) * 100))
        : m.ready
          ? 100
          : 0;

    const tier = getModelTier(m.key, m.tier, locale);
    const isHighlighted = flashingKey === m.key;
    const isGgufModel = m.key.startsWith("muscriptor_gguf_");
    const missingGgufBinary =
      isGgufModel && m.ready && ggufStatus !== null && !ggufStatus.binary_found;

    return (
      <div
        key={m.key}
        ref={(el) => {
          cardRefs.current[m.key] = el;
        }}
        className={[
          "rounded-[12px] transition-all duration-300 flex",
          isHighlighted ? "ring-2 ring-primary ring-offset-2 ring-offset-canvas" : "",
        ].join(" ")}
      >
      <Card className="w-full p-4 flex flex-col justify-between gap-3 ojo-card-hover hover:border-line-strong">
        <div className="space-y-2.5">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <h3 className="text-[14px] font-semibold text-ink-primary flex items-center gap-2 min-w-0">
                <span
                  className="h-2.5 w-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: tier.color }}
                />
                <span className="truncate">{meta.title}</span>
                <span
                  className="rounded px-1.5 py-px text-[10px] font-semibold leading-tight shrink-0"
                  style={{
                    color: tier.color,
                    backgroundColor: tier.bg,
                    border: `1px solid ${tier.border}`,
                  }}
                >
                  {tier.badge}
                </span>
              </h3>
              <p className="mt-0.5 text-[12px] text-ink-secondary leading-relaxed">{meta.role}</p>
            </div>
            {activeTask ? (
              <Badge tone="primary" dot className="font-mono tabular-nums shrink-0">
                {activeTask.status === "queued"
                  ? t("common.queued")
                  : t("models.downloadingPct", { pct: livePct })}
              </Badge>
            ) : missingRuntime ? (
              <Badge tone="warning" className="shrink-0">
                {t("models.missingPkg")}
              </Badge>
            ) : missingGgufBinary ? (
              <Badge tone="warning" dot className="shrink-0">
                {t("models.ggufNeedBin")}
              </Badge>
            ) : m.ready ? (
              <Badge tone="success" dot className="shrink-0">
                {t("common.ready")}
              </Badge>
            ) : isMuscriptor ? (
              <Badge tone="warning" className="shrink-0">
                {muscriptorStatus?.has_token ? t("models.tokenReady") : t("models.needToken")}
              </Badge>
            ) : (
              <Badge tone="neutral" className="shrink-0">
                {t("common.missing")}
              </Badge>
            )}
          </div>

          <div className="flex items-center flex-wrap gap-1.5 text-[11px]">
            {licenseText && (
              <Badge tone={licenseText.includes("NC") ? "warning" : "secondary"}>
                {licenseText}
              </Badge>
            )}
            <Badge tone="neutral" className="font-mono tabular-nums">
              {m.ready
                ? t("models.sizeUsed", { size: fmtSize(m.total_bytes, meta.approxSize) })
                : t("models.sizeEst", { size: fmtSize(m.total_bytes, meta.approxSize) })}
            </Badge>
            <Badge tone="neutral" className="font-mono">
              {t("models.minVram", { tier: m.min_tier })}
            </Badge>
          </div>

          {activeTask ? (
            <div className="space-y-1.5 pt-0.5">
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="text-primary font-medium truncate">
                  {activeTask.stage ||
                    (activeTask.status === "queued"
                      ? t("models.waitingDownload")
                      : t("models.downloading"))}
                </span>
                <span className="font-mono tabular-nums text-primary font-semibold shrink-0">
                  {livePct}%
                </span>
              </div>
              <div className="h-2 rounded-full bg-canvas border border-line overflow-hidden">
                <div
                  className="h-full rounded-full bg-primary ojo-progress-sheen transition-all duration-200 ease-spring"
                  style={{ width: `${livePct}%` }}
                />
              </div>
            </div>
          ) : (
            !m.ready &&
            m.partial_bytes > 0 &&
            m.total_bytes > 0 && (
              <div className="space-y-1">
                <div className="flex justify-between text-[11px] font-mono tabular-nums text-ink-secondary">
                  <span>{t("models.partialResume")}</span>
                  <span>{partialPct}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-canvas overflow-hidden">
                  <div
                    className="h-full bg-secondary transition-all duration-200 ease-spring"
                    style={{ width: `${partialPct}%` }}
                  />
                </div>
              </div>
            )
          )}

          {missingRuntime && !activeTask && (
            <div className="rounded-[7px] border border-status-warning/40 bg-status-warning/10 px-2.5 py-2 text-[11px] text-status-warning leading-relaxed">
              {t("models.missingRuntimeHint")}
            </div>
          )}

          {missingGgufBinary && !activeTask && (
            <div className="rounded-[7px] border border-status-warning/40 bg-status-warning/10 px-2.5 py-2 text-[11px] text-status-warning leading-relaxed">
              {t("models.ggufCardBinHint")}
            </div>
          )}

          {failedTask?.error && !activeTask && !m.ready && (
            <div className="rounded-[7px] border border-status-error/45 bg-status-error/10 px-2.5 py-2 text-[11px] text-status-error leading-relaxed space-y-1.5">
              <p className="break-words">{failedTask.error}</p>
              {isLicense403Error && (
                <button
                  type="button"
                  onClick={() => {
                    setWizardTargetKey(m.key);
                    setWizardInitialStep(2);
                    setWizardOpen(true);
                  }}
                  className="text-primary underline hover:text-primary-hover font-medium cursor-pointer text-left"
                >
                  {t("models.downloadFailedOpenWiz")}
                </button>
              )}
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 pt-2.5 border-t border-line/70">
          {isMuscriptor && (
            <Button
              size="sm"
              variant="outline"
              icon={<KeyRound className="w-3.5 h-3.5 text-primary" />}
              onClick={() => {
                setWizardTargetKey(m.key);
                setWizardInitialStep(muscriptorStatus?.has_token ? 2 : 1);
                setWizardOpen(true);
              }}
            >
              {muscriptorStatus?.has_token ? t("models.manageToken") : t("models.configToken")}
            </Button>
          )}

          {activeTask ? (
            <Button
              size="sm"
              variant="ghost"
              icon={<XCircle className="w-3.5 h-3.5 text-status-error" />}
              onClick={() => void handleAction(m.key, () => onCancelModel(m.key))}
            >
              {t("models.cancelDownload")}
            </Button>
          ) : !m.ready ? (
            <>
              <Button
                size="sm"
                variant="primary"
                icon={<Download className="w-3.5 h-3.5" />}
                feedback={busyKey === m.key ? "loading" : "idle"}
                onClick={() => {
                  if (isMuscriptor && !muscriptorStatus?.has_token) {
                    setWizardTargetKey(m.key);
                    setWizardInitialStep(1);
                    setWizardOpen(true);
                    return;
                  }
                  void handleAction(m.key, () => onDownloadModel(m.key));
                }}
              >
                {m.partial_bytes > 0 ? t("common.resumeDownload") : t("common.download")}
              </Button>
              {m.partial_bytes > 0 && (
                <Button
                  size="sm"
                  variant="ghost"
                  icon={<Trash2 className="w-3.5 h-3.5" />}
                  onClick={() => void handleAction(m.key, () => onDeleteModel(m.key))}
                >
                  {t("common.clearPartial")}
                </Button>
              )}
            </>
          ) : (
            <>
              {missingRuntime && (
                <Button
                  size="sm"
                  variant="primary"
                  icon={<Wrench className="w-3.5 h-3.5" />}
                  feedback={busyKey === "__runtime__" ? "loading" : "idle"}
                  onClick={() => void handleAction("__runtime__", onInstallMuScriptorRuntime)}
                >
                  {t("models.installRuntime")}
                </Button>
              )}
              <Button
                size="sm"
                variant="danger"
                icon={<Trash2 className="w-3.5 h-3.5" />}
                feedback={busyKey === m.key ? "loading" : "idle"}
                onClick={() => void handleAction(m.key, () => onDeleteModel(m.key))}
              >
                {t("models.deleteModel")}
              </Button>
            </>
          )}
        </div>
      </Card>
      </div>
    );
  };

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto space-y-6">
        <div className="rounded-[9px] border border-line bg-surface px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px]">
          <div className="flex items-center gap-2 min-w-0">
            <FolderOpen className="w-4 h-4 text-primary shrink-0" />
            <span className="text-ink-secondary shrink-0">{t("models.dirLabel")}</span>
            <span className="font-mono text-ink-primary truncate" title={modelDir}>
              {modelDir || "--"}
            </span>
          </div>
          <span className="text-ink-disabled text-[11px]">{t("models.dirHint")}</span>
        </div>

        <ModelTierLegend variant="bar" />

        {/* 顶部 6 套一键场景方案 */}
        <section className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 flex-wrap">
              <Wand2 className="w-4 h-4 text-primary shrink-0" />
              <h3 className="text-[14px] font-semibold text-ink-primary">
                {t("models.presetsTitle")}
              </h3>
              <span className="text-[12px] text-ink-secondary">{t("models.presetsDesc")}</span>
            </div>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {WORKFLOW_PRESETS.map((preset) => {
              const ev = evaluateWorkflowPreset(preset, models, muscriptorStatus, ggufStatus);
              const isCurrent = activePresetId === preset.id;
              const isPresetBusy = busyKey === `preset:${preset.id}`;
              const titleText = t(`preset.${preset.id}.title` as MessageKey);
              const badgeText = t(`preset.${preset.id}.badge` as MessageKey);
              const subText = t(`preset.${preset.id}.sub` as MessageKey);
              return (
                <Card
                  key={preset.id}
                  className={[
                    "p-3.5 flex flex-col justify-between gap-2.5 transition-colors",
                    isCurrent ? "border-primary/70 bg-elevated/90" : "hover:border-line-strong",
                  ].join(" ")}
                >
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="inline-flex items-center gap-1.5 min-w-0 text-[13px] font-semibold text-ink-primary">
                        <span
                          className="h-2.5 w-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: preset.dotColor }}
                        />
                        <span className="truncate">{titleText}</span>
                      </span>
                      <Badge
                        tone={ev.allReady ? "success" : "warning"}
                        className="shrink-0 font-mono tabular-nums"
                      >
                        {ev.allReady ? t("common.ready") : `${ev.readyCount}/${ev.totalCount}`}
                      </Badge>
                    </div>
                    <p className="text-[11px] text-ink-secondary leading-relaxed line-clamp-2">
                      {subText}
                    </p>
                    <div className="flex items-center flex-wrap gap-1 text-[10px]">
                      <Badge tone="secondary">{badgeText}</Badge>
                      <Badge tone="neutral">
                        {preset.workflowMode === "direct_orig"
                          ? t("models.tagDirect")
                          : t("models.tagStemFirst")}
                      </Badge>
                      {preset.dereverb && <Badge tone="primary">{t("models.tagDereverb")}</Badge>}
                      <Badge tone="neutral" className="font-mono">
                        {preset.recommendedVram}
                      </Badge>
                    </div>
                  </div>
                  <div className="pt-2 border-t border-line/60 flex items-center justify-end gap-1.5">
                    {!ev.allReady && (
                      <Button
                        size="sm"
                        variant="outline"
                        icon={<Download className="w-3 h-3" />}
                        feedback={isPresetBusy ? "loading" : "idle"}
                        onClick={() => void handleBatchDownloadMissing(preset, ev.missingModels)}
                      >
                        {t("models.fillMissing", { count: ev.missingModels.length })}
                      </Button>
                    )}
                    {onApplyWorkflowPreset && (
                      <Button
                        size="sm"
                        variant={isCurrent ? "secondary" : "primary"}
                        icon={isCurrent ? <Check className="w-3 h-3" /> : <Sparkles className="w-3 h-3" />}
                        onClick={() => onApplyWorkflowPreset(preset)}
                      >
                        {isCurrent ? t("models.currentPreset") : t("models.applyPreset")}
                      </Button>
                    )}
                  </div>
                </Card>
              );
            })}
          </div>
        </section>

        {/* 模型中心筛选与搜索条 */}
        <div className="flex flex-wrap items-center justify-between gap-2.5 rounded-[9px] border border-line bg-surface px-3 py-2">
          <div className="flex items-center gap-1.5 text-[11px]">
            {(
              [
                ["all", t("models.filterAll", { count: models.length })],
                ["ready", t("models.filterReady", { count: readyTotalCount })],
                ["missing", t("models.filterMissing", { count: missingTotalCount })],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setStatusFilter(k)}
                className={[
                  "h-6 px-2.5 rounded-[6px] font-medium transition-colors",
                  statusFilter === k
                    ? "bg-primary/20 text-primary border border-primary/50"
                    : "bg-canvas text-ink-secondary hover:text-ink-primary border border-line",
                ].join(" ")}
              >
                {lbl}
              </button>
            ))}
          </div>
          <div className="relative flex-1 min-w-[180px] max-w-xs">
            <Search className="w-3.5 h-3.5 text-ink-disabled absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder={t("models.searchPlaceholder")}
              className="w-full h-7 pl-7 pr-2.5 rounded-[6px] border border-line bg-canvas text-[11px] text-ink-primary placeholder:text-ink-disabled focus:outline-none focus:border-primary"
            />
          </div>
        </div>

        {/* 分组 1：音轨分离模型 */}
        <section className="space-y-3">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-2 min-w-0">
              <Split className="w-4 h-4 text-audio-stem shrink-0" />
              <h3 className="text-[14px] font-semibold text-ink-primary">
                {t("models.secSepTitle")}
              </h3>
              <span className="text-[12px] text-ink-secondary truncate">
                {t("models.secSepDesc")}
              </span>
            </div>
            {sepSecondaryList.length > 0 && !filteringActive && (
              <button
                type="button"
                onClick={() => setSepExpanded((v) => !v)}
                className="h-6 px-2.5 rounded-[6px] border border-line bg-surface text-[11px] text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 transition-colors shrink-0"
              >
                {sepExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                {sepExpanded
                  ? t("models.collapseSep")
                  : t("models.expandSep", { count: sepSecondaryList.length })}
              </button>
            )}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {!filteringActive && (
            <Card className="p-4 flex flex-col justify-between gap-3 ojo-card-hover hover:border-line-strong">
              <div className="space-y-2.5">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <h3 className="text-[14px] font-semibold text-ink-primary flex items-center gap-2 min-w-0">
                      <span
                        className="h-2.5 w-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: twoStageTier.color }}
                      />
                      <span className="truncate">{t("models.twoStageTitle")}</span>
                      <span
                        className="rounded px-1.5 py-px text-[10px] font-semibold leading-tight shrink-0"
                        style={{
                          color: twoStageTier.color,
                          backgroundColor: twoStageTier.bg,
                          border: `1px solid ${twoStageTier.border}`,
                        }}
                      >
                        {twoStageTier.badge}
                      </span>
                    </h3>
                    <p className="mt-0.5 text-[12px] text-ink-secondary leading-relaxed">
                      {t("models.twoStageDesc")}
                    </p>
                  </div>
                  <Badge
                    tone={twoStageReadyCount === 2 ? "success" : "warning"}
                    dot={twoStageReadyCount === 2}
                    className="shrink-0"
                  >
                    {twoStageReadyCount === 2 ? t("common.ready") : t("models.needMissingPrefix")}
                  </Badge>
                </div>

                <div className="flex items-center flex-wrap gap-1.5 text-[11px]">
                  <Badge tone="secondary">{t("models.twoStagePipe")}</Badge>
                  <Badge tone="neutral" className="font-mono tabular-nums">
                    {t("models.twoStageMembers", { done: twoStageReadyCount })}
                  </Badge>
                  <Badge tone={hyperaceReady ? "success" : "warning"}>
                    HyperACE v2 {hyperaceReady ? "✓" : t("models.missingDownShort")}
                  </Badge>
                  <Badge tone={stem6Ready ? "success" : "warning"}>
                    6-Stem {stem6Ready ? "✓" : t("models.missingDownShort")}
                  </Badge>
                </div>
              </div>

              <div className="pt-2.5 border-t border-line/70 flex items-center justify-between gap-2 text-[11px] text-ink-disabled">
                <span className="truncate">
                  {twoStageReadyCount === 2
                    ? t("models.twoStageReadyHint")
                    : t("models.twoStageMissingHint")}
                </span>
                {twoStageMissingKeys.length > 0 && (
                  <Button
                    size="sm"
                    variant="primary"
                    icon={<Download className="w-3.5 h-3.5" />}
                    disabled={twoStageDownloading}
                    feedback={twoStageDownloading ? "loading" : "idle"}
                    onClick={() =>
                      void Promise.all(twoStageMissingKeys.map((k) => onDownloadModel(k)))
                    }
                    className="shrink-0"
                  >
                    {twoStageDownloading ? t("common.saving") : t("common.oneClickFill")}
                  </Button>
                )}
              </div>
            </Card>
            )}

            {sepPrimaryList.map(renderModelCard)}
            {showSepSecondary && sepSecondaryList.map(renderModelCard)}
          </div>
        </section>

        {/* 分组 2：独立预处理模型 */}
        {preprocessModels.length > 0 && (
          <section className="space-y-3">
            <div className="flex items-center gap-2 flex-wrap">
              <Sparkles className="w-4 h-4 text-secondary shrink-0" />
              <h3 className="text-[14px] font-semibold text-ink-primary">
                {t("models.secPreTitle")}
              </h3>
              <span className="text-[12px] text-ink-secondary">{t("models.secPreDesc")}</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {preprocessModels.map(renderModelCard)}
            </div>
          </section>
        )}

        {/* 分组 3：钢琴 / 多乐器转写引擎 */}
        <section className="space-y-3">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-2 min-w-0">
              <Piano className="w-4 h-4 text-audio-midi shrink-0" />
              <h3 className="text-[14px] font-semibold text-ink-primary">
                {t("models.secTransTitle")}
              </h3>
              <span className="text-[12px] text-ink-secondary truncate">
                {t("models.secTransDesc")}
              </span>
            </div>
            {transSecondaryList.length > 0 && !filteringActive && (
              <button
                type="button"
                onClick={() => setTransExpanded((v) => !v)}
                className="h-6 px-2.5 rounded-[6px] border border-line bg-surface text-[11px] text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 transition-colors shrink-0"
              >
                {transExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                {transExpanded
                  ? t("models.collapseTrans")
                  : t("models.expandTrans", { count: transSecondaryList.length })}
              </button>
            )}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {!filteringActive && (
              <Card className="p-4 flex flex-col justify-between gap-3 ojo-card-hover hover:border-line-strong">
                <div className="space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3 className="text-[14px] font-semibold text-ink-primary flex items-center gap-2 min-w-0">
                        <span
                          className="h-2.5 w-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: ultraTier.color }}
                        />
                        <span className="truncate">{t("models.ultraTitle")}</span>
                        <span
                          className="rounded px-1.5 py-px text-[10px] font-semibold leading-tight shrink-0"
                          style={{
                            color: ultraTier.color,
                            backgroundColor: ultraTier.bg,
                            border: `1px solid ${ultraTier.border}`,
                          }}
                        >
                          {t("models.ultraBadge")}
                        </span>
                      </h3>
                      <p className="mt-0.5 text-[12px] text-ink-secondary leading-relaxed">
                        {t("models.ultraDesc")}
                      </p>
                    </div>
                    <Badge tone={ultraReady ? "success" : "warning"} dot={ultraReady} className="shrink-0">
                      {ultraReady ? t("common.ready") : t("models.needMembers")}
                    </Badge>
                  </div>

                  <div className="flex items-center flex-wrap gap-1.5 text-[11px]">
                    <Badge tone="secondary">{t("models.ultraFourModel")}</Badge>
                    <Badge tone="neutral" className="font-mono tabular-nums">
                      {t("models.ultraBaseCount", { done: ensembleMembersReady })}
                    </Badge>
                    <Badge tone={ultraMuscriptorKey ? "success" : "warning"}>
                      {ultraMuscriptorKey
                        ? t("models.ultraEnhTag", {
                            name: localizeModelTitle(ultraMuscriptorKey, ultraMuscriptorKey, locale),
                          })
                        : t("models.ultraEnhMissing")}
                    </Badge>
                  </div>
                </div>

                <div className="pt-2.5 border-t border-line/70 text-[11px] text-ink-disabled">
                  {ultraReady
                    ? t("models.ultraReadyHint", {
                        name: localizeModelTitle(ultraMuscriptorKey!, ultraMuscriptorKey!, locale),
                      })
                    : t("models.ultraMissingHint")}
                </div>
              </Card>
            )}

            {!filteringActive && (
            <Card className="p-4 flex flex-col justify-between gap-3 ojo-card-hover hover:border-line-strong">
              <div className="space-y-2.5">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <h3 className="text-[14px] font-semibold text-ink-primary flex items-center gap-2 min-w-0">
                      <span
                        className="h-2.5 w-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: ensembleTier.color }}
                      />
                      <span className="truncate">{t("models.proTitle")}</span>
                      <span
                        className="rounded px-1.5 py-px text-[10px] font-semibold leading-tight shrink-0"
                        style={{
                          color: ensembleTier.color,
                          backgroundColor: ensembleTier.bg,
                          border: `1px solid ${ensembleTier.border}`,
                        }}
                      >
                        {ensembleTier.badge}
                      </span>
                    </h3>
                    <p className="mt-0.5 text-[12px] text-ink-secondary leading-relaxed">
                      {t("models.proDesc")}
                    </p>
                  </div>
                  <Badge tone={ensembleMembersReady >= 2 ? "success" : "warning"} dot={ensembleMembersReady >= 2} className="shrink-0">
                    {ensembleMembersReady >= 2 ? t("common.ready") : t("models.needMembers")}
                  </Badge>
                </div>

                <div className="flex items-center flex-wrap gap-1.5 text-[11px]">
                  <Badge tone="secondary">{t("models.proNoSeparateDl")}</Badge>
                  <Badge tone="neutral" className="font-mono tabular-nums">
                    {t("models.proMembersCount", { done: ensembleMembersReady })}
                  </Badge>
                  <Badge tone="neutral" className="font-mono">
                    {t("models.minVram", { tier: "4g" })}
                  </Badge>
                </div>
              </div>

              <div className="pt-2.5 border-t border-line/70 text-[11px] text-ink-disabled">
                {ensembleMembersReady >= 2
                  ? t("models.proReadyHint")
                  : t("models.proMissingHint")}
              </div>
            </Card>
            )}

            {transPrimaryList.map(renderModelCard)}
            {showTransSecondary && transSecondaryList.map(renderModelCard)}
          </div>
        </section>

        {/* 分组 4：GGUF + Vulkan 原生 Sidecar 环境状态卡 */}
        <section className="space-y-3">
          <Card className="p-4 flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-[13px] font-semibold text-ink-primary">
                {t("models.ggufEnvTitle")}
              </div>
              <div className="flex items-center gap-1.5">
                <Badge tone={ggufStatus?.vulkan_available ? "success" : "neutral"}>
                  {ggufStatus?.vulkan_available ? t("models.ggufVulkanOk") : t("models.ggufCpuSimd")}
                </Badge>
                <Badge tone={ggufStatus?.binary_found ? "success" : "warning"} dot={Boolean(ggufStatus?.binary_found)}>
                  {ggufStatus?.binary_found ? t("models.ggufBinOk") : t("models.ggufBinMissing")}
                </Badge>
              </div>
            </div>
            <p className="text-[12px] text-ink-secondary leading-relaxed">
              {ggufStatus?.binary_found
                ? t("models.ggufReadyDesc", { path: ggufStatus.binary_path ?? "" })
                : t("models.ggufMissingDesc")}
            </p>
          </Card>
        </section>
      </div>

      <MuScriptorWizardModal
        open={wizardOpen}
        status={muscriptorStatus}
        targetModelKey={wizardTargetKey}
        initialStep={wizardInitialStep}
        onClose={() => setWizardOpen(false)}
        onRefreshStatus={onRefreshMuScriptor}
        onSuccessDownload={() =>
          void handleAction(wizardTargetKey, () => onDownloadModel(wizardTargetKey))
        }
      />
    </div>
  );
};
