import React, { useState } from "react";
import {
  Download,
  Trash2,
  KeyRound,
  XCircle,
  Split,
  Piano,
  FolderOpen,
  Wrench,
} from "lucide-react";
import { Badge, Button, Card } from "./ui";
import { MuScriptorWizardModal } from "./MuScriptorWizardModal";
import { ModelTierLegend } from "./ModelTierLegend";
import { getModelTier, getModelTierRank } from "../constants/modelColors";
import type { ModelInfo, MuScriptorStatus, TaskRecord } from "../types/api";

export interface ModelsPageProps {
  models: ModelInfo[];
  modelDir: string;
  muscriptorStatus: MuScriptorStatus | null;
  tasks: TaskRecord[];
  onDownloadModel: (key: string) => Promise<void>;
  onCancelModel: (key: string) => Promise<void>;
  onDeleteModel: (key: string) => Promise<void>;
  onInstallMuScriptorRuntime: () => Promise<void>;
  onRefreshModels: () => Promise<void>;
  onRefreshMuScriptor: () => Promise<void>;
}

const MODEL_META: Record<
  string,
  { title: string; role: string; approxSize: string; license: string; group: "sep" | "trans" }
> = {
  bs_roformer_6s: {
    title: "BS-RoFormer 6 轨（含钢琴）",
    role: "可将歌曲拆成钢琴、吉他、人声、鼓组、贝斯与其他伴奏共 6 条独立音轨，混奏扒谱极干净。",
    approxSize: "约 699 MB",
    license: "MIT",
    group: "sep",
  },
  bs_roformer_4s: {
    title: "BS-RoFormer 4 轨（超精分离）",
    role: "MUSDB18 高精度 4 轨模型（人声 / 鼓组 / 贝斯 / 其他伴奏），信噪比高于传统 Demucs。",
    approxSize: "约 527 MB",
    license: "MIT",
    group: "sep",
  },
  demucs_ft: {
    title: "Demucs htdemucs_ft（经典 4 轨）",
    role: "经典高精度 4 轨分离模型（共 4 个分片权重），适合与 BS-RoFormer 对比人声和伴奏听感。",
    approxSize: "约 320 MB",
    license: "MIT",
    group: "sep",
  },
  demucs: {
    title: "Demucs htdemucs（轻量 4 轨）",
    role: "轻量省空间版本，适合 4GB 显存或纯 CPU 电脑快速分离兜底。",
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
    title: "MuScriptor Medium",
    role: "多乐器高精度大模型（约 1.2 GB），内置声学防漏防错双校与低音/时序校准；需绑定免费 HF 密钥后下载。",
    approxSize: "约 1.2 GB",
    license: "CC BY-NC 4.0",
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
  tasks,
  onDownloadModel,
  onCancelModel,
  onDeleteModel,
  onInstallMuScriptorRuntime,
  onRefreshModels,
  onRefreshMuScriptor,
}) => {
  const [wizardOpen, setWizardOpen] = useState(false);
  const [busyKey, setBusyKey] = useState<string | null>(null);

  const handleAction = async (key: string, fn: () => Promise<void>) => {
    setBusyKey(key);
    try {
      await fn();
      await onRefreshModels();
    } finally {
      setBusyKey(null);
    }
  };

  const sepModels = models
    .filter(
      (m) =>
        (MODEL_META[m.key]?.group ?? (m.key.includes("roformer") || m.key.includes("demucs") ? "sep" : "trans")) ===
        "sep"
    )
    .sort((a, b) => getModelTierRank(a.key) - getModelTierRank(b.key));
  const transModels = models
    .filter((m) => !sepModels.includes(m))
    .sort((a, b) => getModelTierRank(a.key) - getModelTierRank(b.key));

  const ensembleMembersReady = ["transkun", "aria_amt", "bytedance_hr"].filter((k) =>
    models.some((m) => m.key === k && m.ready)
  ).length;
  const ensembleTier = getModelTier("ensemble_pro");

  const renderModelCard = (m: ModelInfo) => {
    const meta = MODEL_META[m.key] ?? {
      title: m.label || m.key,
      role: m.note || "本地 AI 模型权重",
      approxSize: "--",
      license: m.license || "",
      group: "trans" as const,
    };
    const licenseText = (m.license || meta.license || "").trim();
    const isMuscriptor = m.key === "muscriptor_medium" || Boolean(m.requires_token);
    const missingRuntime =
      isMuscriptor &&
      m.ready &&
      (m.package_installed === false || muscriptorStatus?.package_installed === false);

    const activeTask = tasks.find(
      (t) =>
        (t.kind === "download" || t.kind === "muscriptor_runtime") &&
        (t.meta?.model_key === m.key || t.key === `model:${m.key}:download`) &&
        (t.status === "queued" || t.status === "running")
    );
    const livePct = activeTask
      ? Math.min(100, Math.max(2, Math.round((activeTask.progress ?? 0) * 100)))
      : 0;
    const partialPct =
      m.total_bytes > 0
        ? Math.min(100, Math.round((m.partial_bytes / m.total_bytes) * 100))
        : m.ready
          ? 100
          : 0;

    const tier = getModelTier(m.key);

    return (
      <Card key={m.key} className="p-4 flex flex-col justify-between gap-3 ojo-card-hover hover:border-line-strong">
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
                {activeTask.status === "queued" ? "排队中" : `下载中 ${livePct}%`}
              </Badge>
            ) : missingRuntime ? (
              <Badge tone="warning" className="shrink-0">
                缺运行包
              </Badge>
            ) : m.ready ? (
              <Badge tone="success" dot className="shrink-0">
                已就绪
              </Badge>
            ) : isMuscriptor ? (
              <Badge tone={muscriptorStatus?.has_token ? "primary" : "warning"} className="shrink-0">
                {muscriptorStatus?.has_token ? "密钥已配置" : "需 HF 密钥"}
              </Badge>
            ) : (
              <Badge tone="neutral" className="shrink-0">
                未下载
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
              {m.ready ? "已占" : "预估"} {fmtSize(m.total_bytes, meta.approxSize)}
            </Badge>
            <Badge tone="neutral" className="font-mono">
              最低显存 {m.min_tier}
            </Badge>
          </div>

          {activeTask ? (
            <div className="space-y-1.5 pt-0.5">
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="text-primary font-medium truncate">
                  {activeTask.stage || (activeTask.status === "queued" ? "等待开始下载..." : "正在下载模型...")}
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
                  <span>已缓存断点（可续传）</span>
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
              模型权重已就绪，但 Python 运行包 <code className="font-mono">muscriptor</code> 尚未安装，点击下方「补装运行组件」即可直接启用。
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 pt-2.5 border-t border-line/70">
          {isMuscriptor && (
            <Button
              size="sm"
              variant="outline"
              icon={<KeyRound className="w-3.5 h-3.5 text-primary" />}
              onClick={() => setWizardOpen(true)}
            >
              {muscriptorStatus?.has_token ? "管理 HF 密钥" : "4 步配置密钥"}
            </Button>
          )}

          {activeTask ? (
            <Button
              size="sm"
              variant="ghost"
              icon={<XCircle className="w-3.5 h-3.5 text-status-error" />}
              onClick={() => void handleAction(m.key, () => onCancelModel(m.key))}
            >
              取消下载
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
                    setWizardOpen(true);
                    return;
                  }
                  void handleAction(m.key, () => onDownloadModel(m.key));
                }}
              >
                {m.partial_bytes > 0 ? "继续下载" : "下载"}
              </Button>
              {m.partial_bytes > 0 && (
                <Button
                  size="sm"
                  variant="ghost"
                  icon={<Trash2 className="w-3.5 h-3.5" />}
                  onClick={() => void handleAction(m.key, () => onDeleteModel(m.key))}
                >
                  清理断点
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
                  补装运行组件
                </Button>
              )}
              <Button
                size="sm"
                variant="danger"
                icon={<Trash2 className="w-3.5 h-3.5" />}
                feedback={busyKey === m.key ? "loading" : "idle"}
                onClick={() => void handleAction(m.key, () => onDeleteModel(m.key))}
              >
                删除模型
              </Button>
            </>
          )}
        </div>
      </Card>
    );
  };

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto space-y-6">
        <div className="rounded-[9px] border border-line bg-surface px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px]">
          <div className="flex items-center gap-2 min-w-0">
            <FolderOpen className="w-4 h-4 text-primary shrink-0" />
            <span className="text-ink-secondary shrink-0">模型存放目录：</span>
            <span className="font-mono text-ink-primary truncate" title={modelDir}>
              {modelDir || "--"}
            </span>
          </div>
          <span className="text-ink-disabled text-[11px]">
            按需单独下载所需模型，工作区会自动匹配已就绪引擎
          </span>
        </div>

        <ModelTierLegend variant="bar" />

        {/* 分组 1：音轨分离模型 */}
        <section className="space-y-3">
          <div className="flex items-center gap-2">
            <Split className="w-4 h-4 text-audio-stem" />
            <h3 className="text-[14px] font-semibold text-ink-primary">音源分轨模型</h3>
            <span className="text-[12px] text-ink-secondary">（将歌曲按乐器拆分为独立音轨）</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {sepModels.map(renderModelCard)}
          </div>
        </section>

        {/* 分组 2：钢琴 / 多乐器转写引擎 */}
        <section className="space-y-3">
          <div className="flex items-center gap-2">
            <Piano className="w-4 h-4 text-audio-midi" />
            <h3 className="text-[14px] font-semibold text-ink-primary">音频转 MIDI 转写模型</h3>
            <span className="text-[12px] text-ink-secondary">
              （支持单模型独立运行或 Ensemble Pro 多模型融合）
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* S 级旗舰融合引擎状态卡（复用底层单模型，无需独立下载） */}
            <Card className="p-4 flex flex-col justify-between gap-3 ojo-card-hover hover:border-line-strong">
              <div className="space-y-2.5">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <h3 className="text-[14px] font-semibold text-ink-primary flex items-center gap-2 min-w-0">
                      <span
                        className="h-2.5 w-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: ensembleTier.color }}
                      />
                      <span className="truncate">Ensemble Pro（极精融合）</span>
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
                      串行融合 Transkun 2.0 + Aria-AMT + ByteDance High-Res，带高频鬼影抑制与踏板多数决，免单独下载。
                    </p>
                  </div>
                  <Badge tone={ensembleMembersReady >= 2 ? "success" : "warning"} dot={ensembleMembersReady >= 2} className="shrink-0">
                    {ensembleMembersReady >= 2 ? "已就绪" : "待补成员"}
                  </Badge>
                </div>

                <div className="flex items-center flex-wrap gap-1.5 text-[11px]">
                  <Badge tone="secondary">免单独下载</Badge>
                  <Badge tone="neutral" className="font-mono tabular-nums">
                    已就绪成员 {ensembleMembersReady}/3
                  </Badge>
                  <Badge tone="neutral" className="font-mono">
                    最低显存 4g
                  </Badge>
                </div>
              </div>

              <div className="pt-2.5 border-t border-line/70 text-[11px] text-ink-disabled">
                {ensembleMembersReady >= 2
                  ? "已满足融合条件（≥2 个底层模型就绪），可在工作台直接选用。"
                  : "至少下载本页中的 2 个底层单模型（Transkun / Aria-AMT / ByteDance）即可启用。"}
              </div>
            </Card>

            {transModels.map(renderModelCard)}
          </div>
        </section>
      </div>

      <MuScriptorWizardModal
        open={wizardOpen}
        status={muscriptorStatus}
        onClose={() => setWizardOpen(false)}
        onRefreshStatus={onRefreshMuScriptor}
        onSuccessDownload={() =>
          void handleAction("muscriptor_medium", () => onDownloadModel("muscriptor_medium"))
        }
      />
    </div>
  );
};
