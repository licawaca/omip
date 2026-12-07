// 后台任务队列、实时日志与缓存统计清理页（恢复原版 v0.1.0 tasks_page.py 缓存管理 + 12 栅格 Bento 布局）。
import React, { useState } from "react";
import {
  Activity,
  Trash2,
  XCircle,
  Square,
  Terminal,
  ChevronDown,
  ChevronUp,
  HardDrive,
  RefreshCw,
  Cpu,
  Copy,
  Check,
} from "lucide-react";
import { Badge, Button, Card, WaveLoader } from "./ui";
import { localizeCacheCategoryLabel, useI18n } from "../i18n";
import type { CacheStats, SystemInfo, TaskRecord } from "../types/api";

export interface TasksPageProps {
  tasks: TaskRecord[];
  logs: string[];
  cacheStats: CacheStats | null;
  systemInfo: SystemInfo | null;
  onCancelTask: (taskId: string) => Promise<void>;
  onClearFinished: () => Promise<void>;
  onForceKillBackend: () => Promise<void>;
  onRefreshCache: () => Promise<void>;
  onCleanCache: (
    categories?: string[]
  ) => Promise<{ removed_human?: string; removed_count?: number }>;
}

export const TasksPage: React.FC<TasksPageProps> = ({
  tasks,
  logs,
  cacheStats,
  systemInfo,
  onCancelTask,
  onClearFinished,
  onForceKillBackend,
  onRefreshCache,
  onCleanCache,
}) => {
  const { locale, t } = useI18n();
  const [logsOpen, setLogsOpen] = useState(true);
  const [killing, setKilling] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [confirmCleanAll, setConfirmCleanAll] = useState(false);
  const [cleanMsg, setCleanMsg] = useState<string | null>(null);
  const [copiedLogs, setCopiedLogs] = useState(false);

  const statusBadges: Record<
    TaskRecord["status"],
    { label: string; tone: "neutral" | "primary" | "success" | "error" | "warning" }
  > = {
    queued: { label: t("common.queued"), tone: "neutral" },
    running: { label: t("common.running"), tone: "primary" },
    succeeded: { label: t("common.done"), tone: "success" },
    failed: { label: t("common.failed"), tone: "error" },
    cancelled: { label: t("tasks.statusCancelled"), tone: "warning" },
  };

  const handleForceKill = async () => {
    setKilling(true);
    try {
      await onForceKillBackend();
    } finally {
      setKilling(false);
    }
  };

  const handleDoClean = async (cats?: string[]) => {
    setCleaning(true);
    setCleanMsg(null);
    try {
      const res = await onCleanCache(cats);
      setConfirmCleanAll(false);
      setCleanMsg(
        t("tasks.cacheCleanDone", {
          count: res.removed_count ?? 0,
          size: res.removed_human ?? "0 B",
        })
      );
    } finally {
      setCleaning(false);
    }
  };

  const handleCopyLogs = async () => {
    if (logs.length === 0) return;
    try {
      await navigator.clipboard.writeText(logs.join("\n"));
      setCopiedLogs(true);
      window.setTimeout(() => setCopiedLogs(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* 顶部控制条 */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Activity className="w-5 h-5 text-primary shrink-0" />
            <h2 className="text-[18px] font-semibold text-ink-primary">
              {t("tasks.headerTitle")}
            </h2>
            <Badge tone="neutral" className="font-mono tabular-nums">
              {t("tasks.queueCount", { count: tasks.length })}
            </Badge>
          </div>

          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="outline"
              icon={<Trash2 className="w-3.5 h-3.5" />}
              onClick={() => void onClearFinished()}
            >
              {t("tasks.clearFinished")}
            </Button>
            <Button
              size="sm"
              variant="danger"
              icon={<Square className="w-3.5 h-3.5" />}
              feedback={killing ? "loading" : "idle"}
              onClick={() => void handleForceKill()}
              title={t("tasks.forceStopTip")}
            >
              {t("tasks.forceStop")}
            </Button>
          </div>
        </div>

        {/* 12 栅格双列 Bento 主区 */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* 左列：任务队列 + 实时运行日志 */}
          <div className="lg:col-span-7 space-y-4">
            <div className="space-y-2.5">
              {tasks.length === 0 ? (
                <Card className="p-6 text-center text-[13px] text-ink-secondary">
                  {t("tasks.emptyLong")}
                </Card>
              ) : (
                tasks.map((task) => {
                  const badge = statusBadges[task.status] ?? statusBadges.queued;
                  const pct = Math.min(100, Math.max(0, Math.round((task.progress ?? 0) * 100)));
                  return (
                    <Card key={task.id} className="p-4 space-y-2.5">
                      <div className="flex items-center justify-between gap-3">
                        <div className="flex items-center gap-2 min-w-0">
                          {task.status === "running" && <WaveLoader size="sm" tone="primary" />}
                          <span className="text-[14px] font-semibold text-ink-primary truncate">
                            {task.title}
                          </span>
                          <Badge tone={badge.tone} className="shrink-0">{badge.label}</Badge>
                          {(task.status === "running" || task.status === "queued") &&
                            task.stage &&
                            task.stage.trim() !== badge.label && (
                              <Badge tone="secondary" className="font-mono text-[10px] shrink-0">
                                {task.stage}
                              </Badge>
                            )}
                        </div>
                        <div className="flex items-center gap-2.5 shrink-0">
                          <span className="font-mono text-[13px] tabular-nums text-ink-primary">
                            {pct}%
                          </span>
                          {(task.status === "queued" || task.status === "running") && (
                            <Button
                              size="sm"
                              variant="ghost"
                              icon={<XCircle className="w-3.5 h-3.5" />}
                              onClick={() => void onCancelTask(task.id)}
                            >
                              {t("common.cancel")}
                            </Button>
                          )}
                        </div>
                      </div>

                      <div className="h-1.5 rounded-full bg-canvas overflow-hidden">
                        <div
                          className={`h-full transition-all duration-200 ease-spring ${
                            task.status === "failed"
                              ? "bg-status-error"
                              : task.status === "succeeded"
                                ? "bg-status-success"
                                : "bg-primary"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>

                      <div className="text-[12px] text-ink-secondary truncate">
                        {task.error ? (
                          <span className="text-status-error">{task.error}</span>
                        ) : task.message ? (
                          task.message
                        ) : task.status === "succeeded" ? (
                          task.duration != null
                            ? t("tasks.finishedAt", { sec: task.duration.toFixed(1) })
                            : t("tasks.finishedOk")
                        ) : task.status === "cancelled" ? (
                          t("tasks.cancelled")
                        ) : task.status === "queued" ? (
                          t("tasks.waiting")
                        ) : (
                          task.stage || t("tasks.runningDefault")
                        )}
                      </div>
                    </Card>
                  );
                })
              )}
            </div>

            {/* 可折叠实时日志 */}
            <Card className="overflow-hidden">
              <div className="px-4 py-2.5 border-b border-line bg-elevated/55 flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => setLogsOpen(!logsOpen)}
                  className="inline-flex items-center gap-2 text-[13px] font-medium text-ink-primary hover:text-primary transition-colors min-w-0"
                >
                  <Terminal className="w-4 h-4 text-secondary shrink-0" />
                  <span className="truncate">{t("tasks.logsTitle")}</span>
                  {logsOpen ? (
                    <ChevronUp className="w-3.5 h-3.5 text-ink-secondary shrink-0" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5 text-ink-secondary shrink-0" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => void handleCopyLogs()}
                  disabled={logs.length === 0}
                  className="inline-flex items-center gap-1 text-[11px] text-ink-secondary hover:text-ink-primary disabled:opacity-40 shrink-0"
                >
                  {copiedLogs ? (
                    <>
                      <Check className="w-3 h-3 text-status-success" /> {t("tasks.copied")}
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" /> {t("tasks.copyAll")}
                    </>
                  )}
                </button>
              </div>
              {logsOpen && (
                <div
                  data-selectable="true"
                  className="p-3 bg-canvas h-72 overflow-y-auto font-mono text-[12px] leading-relaxed text-ink-secondary space-y-0.5 select-text"
                >
                  {logs.length === 0 ? (
                    <div className="text-ink-disabled">{t("tasks.logsEmpty")}</div>
                  ) : (
                    logs.map((line, idx) => (
                      <div key={idx} className="break-all">
                        {line}
                      </div>
                    ))
                  )}
                </div>
              )}
            </Card>
          </div>

          {/* 右列：缓存统计与清理 + 硬件加速卡片 */}
          <div className="lg:col-span-5 space-y-4">
            <Card className="p-4 space-y-3.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <HardDrive className="w-4 h-4 text-primary shrink-0" />
                  <h3 className="text-[15px] font-semibold text-ink-primary truncate">
                    {t("tasks.cacheTitle")}
                  </h3>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {cacheStats && (
                    <Badge tone="neutral" className="font-mono tabular-nums">
                      {t("tasks.cacheTotal", { size: cacheStats.total_human })}
                    </Badge>
                  )}
                  <Button
                    size="sm"
                    variant="ghost"
                    icon={<RefreshCw className="w-3.5 h-3.5" />}
                    onClick={() => void onRefreshCache()}
                  >
                    {t("common.refresh")}
                  </Button>
                </div>
              </div>

              <p className="text-[12px] text-ink-secondary leading-relaxed">
                {t("tasks.cacheHint")}
              </p>

              {cacheStats ? (
                <div className="space-y-2">
                  {cacheStats.categories.map((cat) => (
                    <div
                      key={cat.key}
                      className="rounded-[8px] border border-line bg-canvas px-3 py-2 flex items-center justify-between gap-2 text-[12px]"
                    >
                      <span className="font-medium text-ink-primary truncate">
                        {localizeCacheCategoryLabel(cat.key, cat.label, locale)}{" "}
                        <span className="text-ink-disabled font-mono tabular-nums">
                          {t("tasks.cacheItems", { count: cat.count })}
                        </span>
                      </span>
                      <div className="flex items-center gap-3 shrink-0">
                        <span className="font-mono tabular-nums text-ink-secondary">
                          {cat.human}
                        </span>
                        <button
                          type="button"
                          disabled={cleaning || cat.size === 0}
                          onClick={() => void handleDoClean([cat.key])}
                          className="text-[11px] text-ink-secondary hover:text-status-error disabled:opacity-35 transition-colors"
                        >
                          {t("tasks.cleanBtn")}
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="rounded-[8px] border border-line bg-canvas p-4 text-[12px] text-ink-secondary">
                  {t("tasks.cacheLoading")}
                </div>
              )}

              {cleanMsg && (
                <div className="rounded-[7px] border border-status-success/40 bg-status-success/10 px-3 py-1.5 text-[12px] text-status-success">
                  {cleanMsg}
                </div>
              )}

              <div className="pt-1 flex items-center justify-end gap-2">
                {!confirmCleanAll ? (
                  <Button
                    size="sm"
                    variant="outline"
                    icon={<Trash2 className="w-3.5 h-3.5" />}
                    disabled={!cacheStats || cacheStats.total_bytes === 0}
                    onClick={() => setConfirmCleanAll(true)}
                  >
                    {t("tasks.cleanAllBtn")}
                  </Button>
                ) : (
                  <div className="w-full rounded-[8px] border border-status-warning/45 bg-status-warning/10 p-2.5 flex items-center justify-between gap-2">
                    <span className="text-[12px] text-status-warning">
                      {t("tasks.cleanConfirmPrompt")}
                    </span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => setConfirmCleanAll(false)}
                      >
                        {t("common.cancel")}
                      </Button>
                      <Button
                        size="sm"
                        variant="danger"
                        feedback={cleaning ? "loading" : "idle"}
                        onClick={() => void handleDoClean()}
                      >
                        {t("tasks.cleanConfirmBtn")}
                      </Button>
                    </div>
                  </div>
                )}
              </div>
            </Card>

            {/* 计算硬件状态 */}
            <Card className="p-4 space-y-2.5">
              <div className="flex items-center gap-2">
                <Cpu className="w-4 h-4 text-audio-orig" />
                <h3 className="text-[14px] font-semibold text-ink-primary">{t("tasks.hwTitle")}</h3>
              </div>
              {systemInfo ? (
                <div className="rounded-[8px] border border-line bg-canvas p-3 space-y-2 text-[12px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-ink-secondary">{t("tasks.hwModel")}</span>
                    <span className="font-mono text-ink-primary truncate">
                      {systemInfo.gpu.available
                        ? systemInfo.gpu.name
                        : systemInfo.cpu_name || t("tasks.hwCpuOnly")}
                    </span>
                  </div>
                  {systemInfo.gpu.available && (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-ink-secondary">{t("tasks.hwVramTotal")}</span>
                      <span className="font-mono tabular-nums text-ink-primary">
                        {t("tasks.hwVramValue", {
                          total: Math.round(systemInfo.gpu.total_mib),
                          used: Math.round(systemInfo.gpu.used_mib),
                        })}
                      </span>
                    </div>
                  )}
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-ink-secondary">{t("tasks.hwTier")}</span>
                    <Badge tone="secondary" className="font-mono">
                      {typeof systemInfo.gpu.tier === "object" && systemInfo.gpu.tier !== null
                        ? String(systemInfo.gpu.tier.label || systemInfo.gpu.tier.tier || "auto")
                        : String(systemInfo.gpu.tier ?? "auto")}
                    </Badge>
                  </div>
                  {systemInfo.gpu.summary && (
                    <p className="text-[11px] text-ink-disabled pt-1 border-t border-line/60 leading-relaxed">
                      {systemInfo.gpu.summary}
                    </p>
                  )}
                </div>
              ) : null}
            </Card>
          </div>
        </div>
      </div>
    </div>
  );
};
