// 后台任务队列、实时日志与缓存统计清理页（恢复原版 v0.1.0 tasks_page.py 缓存管理 + 12 栅格 Bento 布局）。
import React, { useState } from "react";
import {
  Activity,
  Trash2,
  XCircle,
  Skull,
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

const STATUS_BADGE: Record<
  TaskRecord["status"],
  { label: string; tone: "neutral" | "primary" | "success" | "error" | "warning" }
> = {
  queued: { label: "排队中", tone: "neutral" },
  running: { label: "运行中", tone: "primary" },
  succeeded: { label: "已完成", tone: "success" },
  failed: { label: "失败", tone: "error" },
  cancelled: { label: "已取消", tone: "warning" },
};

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
  const [logsOpen, setLogsOpen] = useState(true);
  const [killing, setKilling] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [confirmCleanAll, setConfirmCleanAll] = useState(false);
  const [cleanMsg, setCleanMsg] = useState<string | null>(null);
  const [copiedLogs, setCopiedLogs] = useState(false);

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
        `已清理 ${res.removed_count ?? 0} 个缓存项，释放 ${res.removed_human ?? "0 B"}`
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
            <Activity className="w-5 h-5 text-primary" />
            <h2 className="text-[18px] font-semibold text-ink-primary">
              后台队列、日志与缓存空间
            </h2>
            <Badge tone="neutral" className="font-mono tabular-nums">
              队列 {tasks.length} 项
            </Badge>
          </div>

          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="outline"
              icon={<Trash2 className="w-3.5 h-3.5" />}
              onClick={() => void onClearFinished()}
            >
              清理已结束任务
            </Button>
            <Button
              size="sm"
              variant="danger"
              icon={<Skull className="w-3.5 h-3.5" />}
              feedback={killing ? "loading" : "idle"}
              onClick={() => void handleForceKill()}
              title="立即强杀 Python AI 后端释放全部 CUDA 显存，并自动拉起新后端进程无感重连"
            >
              强制取消并释放显存
            </Button>
          </div>
        </div>

        {/* 12 栅格双列 Bento 主区（彻底告别大片空洞） */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* 左列：任务队列 + 实时运行日志 */}
          <div className="lg:col-span-7 space-y-4">
            <div className="space-y-2.5">
              {tasks.length === 0 ? (
                <Card className="p-6 text-center text-[13px] text-ink-secondary">
                  当前暂无后台任务。发起分轨、转写、音频渲染或模型下载后，阶段进度会在此实时更新。
                </Card>
              ) : (
                tasks.map((t) => {
                  const badge = STATUS_BADGE[t.status] ?? STATUS_BADGE.queued;
                  const pct = Math.min(100, Math.max(0, Math.round((t.progress ?? 0) * 100)));
                  return (
                    <Card key={t.id} className="p-4 space-y-2.5">
                      <div className="flex items-center justify-between gap-3">
                        <div className="flex items-center gap-2 min-w-0">
                          {t.status === "running" && <WaveLoader size="sm" tone="primary" />}
                          <span className="text-[14px] font-semibold text-ink-primary truncate">
                            {t.title}
                          </span>
                          <Badge tone={badge.tone}>{badge.label}</Badge>
                          {(t.status === "running" || t.status === "queued") &&
                            t.stage &&
                            t.stage.trim() !== badge.label && (
                              <Badge tone="secondary" className="font-mono text-[10px]">
                                {t.stage}
                              </Badge>
                            )}
                        </div>
                        <div className="flex items-center gap-2.5 shrink-0">
                          <span className="font-mono text-[13px] tabular-nums text-ink-primary">
                            {pct}%
                          </span>
                          {(t.status === "queued" || t.status === "running") && (
                            <Button
                              size="sm"
                              variant="ghost"
                              icon={<XCircle className="w-3.5 h-3.5" />}
                              onClick={() => void onCancelTask(t.id)}
                            >
                              取消
                            </Button>
                          )}
                        </div>
                      </div>

                      <div className="h-1.5 rounded-full bg-canvas overflow-hidden">
                        <div
                          className={`h-full transition-all duration-200 ease-spring ${
                            t.status === "failed"
                              ? "bg-status-error"
                              : t.status === "succeeded"
                                ? "bg-status-success"
                                : "bg-primary"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>

                      <div className="text-[12px] text-ink-secondary truncate">
                        {t.error ? (
                          <span className="text-status-error">{t.error}</span>
                        ) : t.message ? (
                          t.message
                        ) : t.status === "succeeded" ? (
                          t.duration != null
                            ? `已完成 · 用时 ${t.duration.toFixed(1)} 秒`
                            : "任务已顺利完成"
                        ) : t.status === "cancelled" ? (
                          "任务已取消"
                        ) : t.status === "queued" ? (
                          "正在等待队列执行..."
                        ) : (
                          t.stage || "正在执行..."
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
                  className="inline-flex items-center gap-2 text-[13px] font-medium text-ink-primary hover:text-primary transition-colors"
                >
                  <Terminal className="w-4 h-4 text-secondary" />
                  <span>后端实时运行日志（已自动隐藏密钥）</span>
                  {logsOpen ? (
                    <ChevronUp className="w-3.5 h-3.5 text-ink-secondary" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5 text-ink-secondary" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => void handleCopyLogs()}
                  disabled={logs.length === 0}
                  className="inline-flex items-center gap-1 text-[11px] text-ink-secondary hover:text-ink-primary disabled:opacity-40"
                >
                  {copiedLogs ? (
                    <>
                      <Check className="w-3 h-3 text-status-success" /> 已复制
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" /> 复制全部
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
                    <div className="text-ink-disabled">暂无日志输出...</div>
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

          {/* 右列：缓存统计与清理（恢复原版功能）+ 硬件加速卡片 */}
          <div className="lg:col-span-5 space-y-4">
            <Card className="p-4 space-y-3.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <HardDrive className="w-4 h-4 text-primary" />
                  <h3 className="text-[15px] font-semibold text-ink-primary">缓存统计与清理</h3>
                </div>
                <div className="flex items-center gap-2">
                  {cacheStats && (
                    <Badge tone="neutral" className="font-mono tabular-nums">
                      总计 {cacheStats.total_human}
                    </Badge>
                  )}
                  <Button
                    size="sm"
                    variant="ghost"
                    icon={<RefreshCw className="w-3.5 h-3.5" />}
                    onClick={() => void onRefreshCache()}
                  >
                    刷新统计
                  </Button>
                </div>
              </div>

              <p className="text-[12px] text-ink-secondary leading-relaxed">
                清理临时解码音频、MIDI 试听渲染缓存与旧运行日志；不会删除您已下载的 AI 模型权重或正在打开的任务文件。
              </p>

              {cacheStats ? (
                <div className="space-y-2">
                  {cacheStats.categories.map((cat) => (
                    <div
                      key={cat.key}
                      className="rounded-[8px] border border-line bg-canvas px-3 py-2 flex items-center justify-between gap-2 text-[12px]"
                    >
                      <span className="font-medium text-ink-primary truncate">
                        {cat.label}{" "}
                        <span className="text-ink-disabled font-mono tabular-nums">
                          ({cat.count} 项)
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
                          清理
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="rounded-[8px] border border-line bg-canvas p-4 text-[12px] text-ink-secondary">
                  正在统计缓存体积...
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
                    清理全部可释放缓存
                  </Button>
                ) : (
                  <div className="w-full rounded-[8px] border border-status-warning/45 bg-status-warning/10 p-2.5 flex items-center justify-between gap-2">
                    <span className="text-[12px] text-status-warning">
                      确认删除全部临时缓存与旧日志？
                    </span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => setConfirmCleanAll(false)}
                      >
                        取消
                      </Button>
                      <Button
                        size="sm"
                        variant="danger"
                        feedback={cleaning ? "loading" : "idle"}
                        onClick={() => void handleDoClean()}
                      >
                        确认清理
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
                <h3 className="text-[14px] font-semibold text-ink-primary">硬件与显存监测</h3>
              </div>
              {systemInfo ? (
                <div className="rounded-[8px] border border-line bg-canvas p-3 space-y-2 text-[12px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-ink-secondary">计算型号</span>
                    <span className="font-mono text-ink-primary truncate">
                      {systemInfo.gpu.available
                        ? systemInfo.gpu.name
                        : systemInfo.cpu_name || "纯 CPU 模式"}
                    </span>
                  </div>
                  {systemInfo.gpu.available && (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-ink-secondary">整机显存总容量</span>
                      <span className="font-mono tabular-nums text-ink-primary">
                        {Math.round(systemInfo.gpu.total_mib)} MiB (已占 {Math.round(systemInfo.gpu.used_mib)} MiB)
                      </span>
                    </div>
                  )}
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-ink-secondary">推荐挡位</span>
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
