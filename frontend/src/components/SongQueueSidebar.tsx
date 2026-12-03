// 方案 B 左侧合一控制台：曲目队列 + 流程/模型操作（先分轨禁止直转）+ 单/多轨同步混音试听。
import React from "react";
import {
  Music,
  Plus,
  Trash2,
  CheckCircle2,
  Disc3,
  Play,
  Pause,
  AudioLines,
  Split,
  Wand2,
} from "lucide-react";
import {
  Button,
  Dropzone,
  SegmentedControl,
  Select,
  Slider,
} from "./ui";
import { StemAuditionDeck } from "./StemAuditionDeck";
import { ModelTierLegend } from "./ModelTierLegend";
import {
  getModelReadinessInfo,
  getModelTier,
  getModelTierRank,
} from "../constants/modelColors";
import type { StemMixerState } from "./TransportBar";
import type {
  ModelInfo,
  MuScriptorStatus,
  SeparationModelOption,
  SongSummary,
  StemPianoDiagnosis,
  TaskRecord,
  TranscriberOption,
} from "../types/api";

export type WorkflowMode = "stem_first" | "direct_orig";

const STEM_META: Record<string, { label: string; color: string }> = {
  piano: { label: "钢琴", color: "var(--color-stem-piano)" },
  vocals: { label: "人声", color: "var(--color-stem-vocals)" },
  drums: { label: "鼓组", color: "var(--color-stem-drums)" },
  bass: { label: "贝斯", color: "var(--color-stem-bass)" },
  guitar: { label: "吉他", color: "var(--color-stem-guitar)" },
  other: { label: "其他伴奏", color: "var(--color-stem-other)" },
};

const SOURCE_LABEL_MAP: Record<string, string> = {
  original: "原曲直转 (float32)",
  piano: "钢琴 (piano)",
  vocals: "人声 (vocals)",
  drums: "鼓组 (drums)",
  bass: "贝斯 (bass)",
  guitar: "吉他 (guitar)",
  other: "其他伴奏 (other)",
  "piano+other": "钢琴 + 其他伴奏 (piano+other)",
};

const SOURCE_COLOR_MAP: Record<string, string> = {
  original: "var(--color-audio-orig)",
  piano: "var(--color-stem-piano)",
  vocals: "var(--color-stem-vocals)",
  drums: "var(--color-stem-drums)",
  bass: "var(--color-stem-bass)",
  guitar: "var(--color-stem-guitar)",
  other: "var(--color-stem-other)",
};

function formatDuration(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export interface SongQueueSidebarProps {
  songs: SongSummary[];
  selectedSongId: string | null;
  onSelectSong: (songId: string) => void;
  onPickFiles: () => void;
  onRemoveSong: (songId: string) => void;
  isDragging: boolean;
  importing: boolean;
  importError: string | null;

  // 工作流操作与模型选择
  workflowMode: WorkflowMode;
  onChangeWorkflowMode: (mode: WorkflowMode) => void;
  separationModels: SeparationModelOption[];
  sepModelKey: string;
  onChangeSepModelKey: (key: string) => void;
  onSeparate: () => void;

  allowedSources: string[];
  sourceDiagnosis?: StemPianoDiagnosis | null;
  transcribeSource: string;
  onSelectTranscribeSource: (sourceKey: string) => void;
  transcribers: TranscriberOption[];
  transcribeEngine: string;
  onChangeTranscribeEngine: (key: string) => void;
  onTranscribe: () => void;
  activeSongTask: TaskRecord | null;
  models?: ModelInfo[];
  muscriptorStatus?: MuScriptorStatus | null;

  // 独立分离音轨单/多轨同步试听与波形播放
  stemPlaying: boolean;
  onStemPlayingChange: (playing: boolean) => void;
  stemPauseNonce: number;
  stemMixerMap: Record<string, StemMixerState>;
  onToggleStemSelected: (stemKey: string) => void;
  onSelectAllStems: (selected: boolean) => void;
  onPatchStemMixer: (stemKey: string, patch: Partial<StemMixerState>) => void;
  onSingleStemPlay: (stemKey: string) => void;
  onPlaySelectedStems: () => void;
}

export const SongQueueSidebar: React.FC<SongQueueSidebarProps> = ({
  songs,
  selectedSongId,
  onSelectSong,
  onPickFiles,
  onRemoveSong,
  isDragging,
  importing,
  importError,

  workflowMode,
  onChangeWorkflowMode,
  separationModels,
  sepModelKey,
  onChangeSepModelKey,
  onSeparate,

  allowedSources,
  sourceDiagnosis,
  transcribeSource,
  onSelectTranscribeSource,
  transcribers,
  transcribeEngine,
  onChangeTranscribeEngine,
  onTranscribe,
  activeSongTask,
  models,
  muscriptorStatus,

  stemPlaying,
  onStemPlayingChange,
  stemPauseNonce,
  stemMixerMap,
  onToggleStemSelected,
  onSelectAllStems,
  onPatchStemMixer,
  onSingleStemPlay,
  onPlaySelectedStems,
}) => {
  const selectedSong = songs.find((s) => s.id === selectedSongId) ?? null;
  const stems = selectedSong?.stems ?? [];
  const hasStems = stems.length > 0;

  // 严格守卫：「先分轨再转写」模式下绝对不允许选择 "original" 原曲直转
  const stemSourcesOnly = allowedSources.filter((src) => src !== "original");
  const canTranscribeInStemFirst = workflowMode === "stem_first" && hasStems && stemSourcesOnly.length > 0;
  const canTranscribe =
    Boolean(selectedSong) &&
    (workflowMode === "direct_orig" || canTranscribeInStemFirst);

  const effectiveSourceValue =
    workflowMode === "direct_orig"
      ? "original"
      : stemSourcesOnly.includes(transcribeSource)
        ? transcribeSource
        : stemSourcesOnly[0] ?? "";

  const sepSelectOptions = [...separationModels]
    .sort((a, b) => getModelTierRank(a.key) - getModelTierRank(b.key))
    .map((m) => {
      const tier = getModelTier(m.key);
      const readiness = getModelReadinessInfo("sep", m.key, models, muscriptorStatus);
      return {
        value: m.key,
        label: readiness.ready ? m.label : `${m.label}（${readiness.statusTag ?? "未下载"}）`,
        hint: readiness.ready
          ? `${tier.meaning} · 最低 ${m.min_tier}`
          : `需先前往模型中心下载 · 最低 ${m.min_tier}`,
        dotColor: tier.color,
        badge: tier.badge,
        shortBadge: tier.tier,
        badgeColor: tier.color,
        badgeBg: tier.bg,
        badgeBorder: tier.border,
      };
    });

  const sourceSelectOptions =
    stemSourcesOnly.length > 0
      ? stemSourcesOnly.map((src) => ({
          value: src,
          label: SOURCE_LABEL_MAP[src] ?? `分轨: ${src}`,
          dotColor: SOURCE_COLOR_MAP[src.toLowerCase()] ?? "var(--color-audio-stem)",
        }))
      : [{ value: "__none__", label: "请先完成第 1 步音轨分离", disabled: true }];

  const engineSelectOptions = [...transcribers]
    .sort((a, b) => getModelTierRank(a.key) - getModelTierRank(b.key))
    .map((t) => {
      const tier = getModelTier(t.key);
      const readiness = getModelReadinessInfo("trans", t.key, models, muscriptorStatus);
      return {
        value: t.key,
        label: readiness.ready ? t.name : `${t.name}（${readiness.statusTag ?? "未下载"}）`,
        hint: readiness.ready
          ? tier.meaning
          : `未就绪（${readiness.statusTag ?? "未下载"}）· 请先前往模型中心配置/下载`,
        dotColor: tier.color,
        badge: tier.badge,
        shortBadge: tier.tier,
        badgeColor: tier.color,
        badgeBg: tier.bg,
        badgeBorder: tier.border,
      };
    });

  const isSeparating = activeSongTask?.kind === "separate";
  const isTranscribing = activeSongTask?.kind === "transcribe";

  const selectedCount = stems.filter((st) => stemMixerMap[st.key]?.selected ?? true).length;
  const allSelected = hasStems && selectedCount === stems.length;
  const anySolo = stems.some(
    (st) => (stemMixerMap[st.key]?.selected ?? true) && stemMixerMap[st.key]?.solo
  );

  return (
    <aside className="w-[310px] shrink-0 border-r border-line bg-surface flex flex-col min-h-0">
      {/* 1. 顶部导入与曲目队列 */}
      <div className="p-2.5 border-b border-line flex flex-col gap-2 shrink-0">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-[13px] font-semibold text-ink-primary flex items-center gap-1.5">
            <Music className="w-3.5 h-3.5 text-primary" />
            <span>曲目队列</span>
            <span className="px-1.5 py-px rounded-[5px] bg-canvas border border-line font-mono tabular-nums text-[11px] text-ink-secondary">
              {songs.length}
            </span>
          </h2>
          <Button
            size="sm"
            variant="outline"
            icon={<Plus className="w-3.5 h-3.5" />}
            onClick={onPickFiles}
            disabled={importing}
          >
            导入音频
          </Button>
        </div>

        <Dropzone
          compact
          onPickFiles={onPickFiles}
          isDragging={isDragging}
          loading={importing}
          errorMessage={importError}
          title="拖拽 MP3 / WAV / FLAC 至此"
        />

        <div className="max-h-[144px] overflow-y-auto space-y-1 pr-0.5">
          {songs.length === 0 ? (
            <div className="px-2 py-4 text-center text-[11px] text-ink-disabled leading-relaxed">
              暂无曲目，请从桌面拖入音频或点击右上「导入音频」
            </div>
          ) : (
            songs.map((song) => {
              const selected = song.id === selectedSongId;
              return (
                <div
                  key={song.id}
                  role="button"
                  tabIndex={0}
                  onClick={() => onSelectSong(song.id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelectSong(song.id);
                    }
                  }}
                  className={[
                    "relative group rounded-[7px] border px-2.5 py-1.5 flex flex-col gap-1 cursor-pointer transition-all duration-150 ease-spring",
                    "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary",
                    selected
                      ? "bg-elevated border-line-strong border-l-2 border-l-primary shadow-sm"
                      : "bg-canvas/55 border-transparent hover:bg-elevated/70 hover:border-line",
                  ].join(" ")}
                >
                  <div className="flex items-center justify-between gap-1.5 min-w-0">
                    <span className="text-[12px] font-medium text-ink-primary truncate min-w-0">
                      {song.name}
                    </span>
                    <button
                      type="button"
                      aria-label={`移除 ${song.name}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        onRemoveSong(song.id);
                      }}
                      className="opacity-0 group-hover:opacity-100 focus-visible:opacity-100 p-0.5 rounded-[4px] text-ink-secondary hover:text-status-error hover:bg-status-error/10 transition-all shrink-0"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>

                  <div className="flex items-center justify-between gap-1.5 text-[10px] text-ink-secondary tabular-nums font-mono">
                    <div className="flex items-center gap-1 flex-wrap">
                      <span>{formatDuration(song.duration)}</span>
                      <span className="text-ink-disabled">·</span>
                      <span>{(song.sample_rate / 1000).toFixed(1).replace(/\.0$/, "")}kHz</span>
                      {song.stems.length > 0 && (
                        <span className="inline-flex items-center gap-0.5 rounded px-1 py-px bg-audio-stem/15 text-audio-stem">
                          <Disc3 className="w-2.5 h-2.5" />
                          {song.stems.length}轨
                        </span>
                      )}
                    </div>
                    {song.has_midi ? (
                      <span className="inline-flex items-center gap-0.5 text-primary font-medium">
                        <CheckCircle2 className="w-2.5 h-2.5" />
                        {song.note_count}音符
                      </span>
                    ) : (
                      <span className="text-ink-disabled">待转写</span>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* 2. 中部：方案 B 分轨与转写控制台 */}
      <div className="p-2.5 border-b border-line bg-canvas/35 space-y-2.5 shrink-0">
        <SegmentedControl<WorkflowMode>
          value={workflowMode}
          size="xs"
          ariaLabel="音频处理模式"
          className="w-full"
          items={[
            {
              id: "stem_first",
              label: "先分轨再转写",
              dotColor: "var(--color-audio-stem)",
            },
            {
              id: "direct_orig",
              label: "原曲直转 (纯钢琴)",
              dotColor: "var(--color-audio-orig)",
            },
          ]}
          onChange={onChangeWorkflowMode}
        />

        <ModelTierLegend variant="collapsible" />

        {workflowMode === "stem_first" ? (
          <div className="space-y-2">
            {/* 第 1 步：先分轨 */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-medium text-ink-secondary">第 1 步 · 选择分轨模型</span>
                {hasStems && (
                  <span className="text-status-success font-mono text-[10px]">
                    已分出 {stems.length} 轨
                  </span>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                <Select
                  value={sepModelKey}
                  options={sepSelectOptions}
                  onChange={onChangeSepModelKey}
                  ariaLabel="选择分轨模型"
                  className="flex-1 min-w-0"
                  menuMinWidth={290}
                  footer={<ModelTierLegend variant="compact" />}
                />
                <Button
                  size="sm"
                  variant="outline"
                  disabled={!selectedSong || Boolean(activeSongTask)}
                  feedback={isSeparating ? "loading" : "idle"}
                  icon={<Split className="w-3.5 h-3.5 text-audio-stem" />}
                  onClick={onSeparate}
                >
                  {hasStems ? "重分轨" : "开始分轨"}
                </Button>
              </div>
            </div>

            {/* 第 2 步：从分轨中选择再转写（不允许原曲直转） */}
            <div className="space-y-1 pt-1 border-t border-line/60">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-medium text-ink-secondary">第 2 步 · 选择转写音轨与模型</span>
              </div>
              <Select
                value={effectiveSourceValue || "__none__"}
                options={sourceSelectOptions}
                onChange={(v) => {
                  if (v !== "__none__") onSelectTranscribeSource(v);
                }}
                disabled={!hasStems}
                ariaLabel="选择待转写分轨"
                className="w-full"
                menuMinWidth={260}
              />
              <div className="flex items-center gap-1.5">
                <Select
                  value={transcribeEngine}
                  options={engineSelectOptions}
                  onChange={onChangeTranscribeEngine}
                  ariaLabel="选择转写模型"
                  className="flex-1 min-w-0"
                  menuMinWidth={290}
                  footer={<ModelTierLegend variant="compact" />}
                />
                <Button
                  size="sm"
                  variant="primary"
                  disabled={!canTranscribe || Boolean(activeSongTask)}
                  feedback={isTranscribing ? "loading" : "idle"}
                  icon={<Wand2 className="w-3.5 h-3.5" />}
                  onClick={onTranscribe}
                  title={
                    !hasStems
                      ? "先分轨再转写模式下，需先完成第 1 步音轨分离"
                      : "开始 AI 转写为 MIDI"
                  }
                >
                  开始转写
                </Button>
              </div>
              {!hasStems && selectedSong && (
                <div className="text-[10px] text-audio-stem/90 leading-snug">
                  当前为「先分轨再转写」，禁止原曲直转；请先点击「开始分轨」。
                </div>
              )}
              {hasStems &&
                sourceDiagnosis &&
                (sourceDiagnosis.kind === "solo_piano" || sourceDiagnosis.kind === "piano_empty") && (
                  <div className="rounded-[6px] border border-primary/40 bg-primary/10 px-2 py-1.5 text-[10px] text-ink-secondary leading-snug space-y-1">
                    <div>
                      {effectiveSourceValue === "piano"
                        ? "检测到这是纯钢琴/少伴奏曲目，单「钢琴」轨已有音符分流到「其他伴奏」，直接转写易漏音。"
                        : "纯钢琴曲已自动选用「钢琴 + 其他伴奏」防漏音；追求零分轨损耗也可改用原曲直转。"}
                    </div>
                    <div className="flex items-center gap-1.5">
                      {effectiveSourceValue === "piano" &&
                        stemSourcesOnly.includes("piano+other") && (
                          <button
                            type="button"
                            onClick={() => onSelectTranscribeSource("piano+other")}
                            className="px-1.5 py-0.5 rounded bg-primary/20 text-primary hover:bg-primary/30 font-medium transition-colors"
                          >
                            改用「钢琴+其他」防漏
                          </button>
                        )}
                      <button
                        type="button"
                        onClick={() => onChangeWorkflowMode("direct_orig")}
                        className="px-1.5 py-0.5 rounded border border-primary/45 text-primary hover:bg-primary/20 font-medium transition-colors"
                      >
                        改用原曲直转
                      </button>
                    </div>
                  </div>
                )}
              {hasStems &&
                sourceDiagnosis?.kind === "piano_leaked_mixed" &&
                effectiveSourceValue === "piano" && (
                  <div className="text-[10px] text-audio-stem/90 leading-snug">
                    若试听发现单「钢琴」轨有弱音漏音，可改选「钢琴 + 其他伴奏」或使用 Ensemble Pro。
                  </div>
                )}
            </div>
          </div>
        ) : (
          <div className="space-y-1.5">
            <div className="text-[11px] text-ink-secondary leading-snug">
              直取原曲 float32 高动态音频直接转写，适合纯钢琴独奏（不会经过分轨损耗）。
            </div>
            <div className="flex items-center gap-1.5">
              <Select
                value={transcribeEngine}
                options={engineSelectOptions}
                onChange={onChangeTranscribeEngine}
                ariaLabel="选择转写模型"
                className="flex-1 min-w-0"
                menuMinWidth={290}
                footer={<ModelTierLegend variant="compact" />}
              />
              <Button
                size="sm"
                variant="primary"
                disabled={!canTranscribe || Boolean(activeSongTask)}
                feedback={isTranscribing ? "loading" : "idle"}
                icon={<Wand2 className="w-3.5 h-3.5" />}
                onClick={onTranscribe}
              >
                开始转写
              </Button>
            </div>
          </div>
        )}
      </div>

      {/* 3. 下部：分离音轨多轨同步混音试听区 */}
      <div className="flex-1 min-h-0 flex flex-col bg-canvas/45">
        <div className="px-2.5 py-2 border-b border-line/80 flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <AudioLines className="w-3.5 h-3.5 text-audio-stem shrink-0" />
            <span className="text-[12px] font-semibold text-ink-primary truncate">
              分轨试听与混音 {hasStems ? `(${selectedCount}/${stems.length})` : ""}
            </span>
          </div>

          {hasStems && (
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                aria-pressed={allSelected}
                onClick={() => onSelectAllStems(!allSelected)}
                className={[
                  "px-2 py-0.5 rounded-[5px] border text-[10px] font-medium transition-all duration-150",
                  allSelected
                    ? "border-primary bg-primary/15 text-primary ring-1 ring-primary/50"
                    : "border-line bg-surface text-ink-secondary hover:text-ink-primary hover:border-line-strong",
                ].join(" ")}
                title={allSelected ? "已全选（点击取消全选）" : "全部分轨一起试听"}
              >
                全选
              </button>
              <button
                type="button"
                onClick={onPlaySelectedStems}
                className={[
                  "px-2 py-0.5 rounded-[5px] border text-[10px] font-medium inline-flex items-center gap-1 transition-all duration-150 active:scale-95",
                  stemPlaying
                    ? "border-primary/60 bg-primary/18 text-primary"
                    : "border-line bg-surface text-ink-primary hover:border-line-strong",
                ].join(" ")}
                title="在下方分轨独立播放器中同步试听所选分轨（与顶部原曲/MIDI 互不混用）"
              >
                {stemPlaying ? (
                  <Pause className="w-2.5 h-2.5" />
                ) : (
                  <Play className="w-2.5 h-2.5" />
                )}
                {stemPlaying ? "暂停所选轨" : "播所选轨"}
              </button>
            </div>
          )}
        </div>

        <div className="flex-1 overflow-y-auto p-1.5 space-y-1.5">
          {!hasStems ? (
            <div className="px-3 py-6 text-center text-[11px] text-ink-disabled leading-relaxed">
              {selectedSong
                ? "完成第 1 步「开始分轨」后，这里会列出各乐器分轨，支持单轨或勾选多轨试听、M 静音 / S 独奏、调节音量与多格式导出。"
                : "导入并选择一首曲目后可在此查看和试听各分离音轨。"}
            </div>
          ) : (
            stems.map((st) => {
              const keyLower = st.key.toLowerCase();
              const meta = STEM_META[keyLower] ?? {
                label: st.name,
                color: "var(--color-stem-other)",
              };
              const mixState = stemMixerMap[st.key] ?? {
                selected: true,
                volume: 0.9,
                muted: false,
                solo: false,
              };
              const isSoloPlayingThis =
                stemPlaying &&
                selectedCount === 1 &&
                mixState.selected &&
                !mixState.muted &&
                (!anySolo || mixState.solo);
              const isSourceSelected = workflowMode === "stem_first" && transcribeSource === st.key;
              const volPct = Math.round((mixState.muted ? 0 : mixState.volume) * 100);

              return (
                <div
                  key={st.key}
                  className={[
                    "rounded-[8px] border p-2 space-y-1.5 transition-all duration-150 ease-spring",
                    isSourceSelected
                      ? "bg-elevated border-primary/55 shadow-sm"
                      : mixState.selected
                        ? "bg-surface/95 border-line-strong/80"
                        : "bg-surface/55 border-line opacity-75",
                  ].join(" ")}
                >
                  {/* 第一行：分轨名 + 转写源徽标 | 右侧区域：小圆点选中 + M + S + ▶ */}
                  <div className="flex items-center justify-between gap-1.5">
                    <button
                      type="button"
                      onClick={() => onSelectTranscribeSource(st.key)}
                      className="flex items-center gap-1.5 min-w-0 flex-1 text-left focus-visible:outline-none"
                      title={`点击将 ${meta.label} (${st.key}) 设为转写来源`}
                    >
                      <span
                        className="h-2.5 w-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: meta.color }}
                      />
                      <span className="text-[12px] font-medium text-ink-primary truncate">
                        {meta.label}
                      </span>
                      {isSourceSelected && (
                        <span className="px-1 py-px rounded bg-primary/18 text-primary text-[9px] font-medium shrink-0">
                          转写源
                        </span>
                      )}
                    </button>

                    {/* 右侧控制区：小圆点选中 + M + S + ▶ */}
                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        aria-pressed={mixState.selected}
                        onClick={() => onToggleStemSelected(st.key)}
                        aria-label={mixState.selected ? `取消选中 ${meta.label}` : `选中试听 ${meta.label}`}
                        title={mixState.selected ? "点击取消选中此分轨" : "点击选中此分轨加入多轨同步试听"}
                        className={[
                          "h-5 w-5 rounded-full inline-flex items-center justify-center transition-colors shrink-0",
                          mixState.selected ? "hover:bg-primary/15" : "hover:bg-canvas",
                        ].join(" ")}
                      >
                        <span
                          className={[
                            "h-3.5 w-3.5 rounded-full border inline-flex items-center justify-center transition-all duration-150",
                            mixState.selected
                              ? "border-primary bg-primary/18"
                              : "border-line-strong bg-transparent",
                          ].join(" ")}
                        >
                          {mixState.selected && (
                            <span className="h-1.5 w-1.5 rounded-full bg-primary" />
                          )}
                        </span>
                      </button>

                      <button
                        type="button"
                        aria-pressed={mixState.muted}
                        onClick={() =>
                          onPatchStemMixer(
                            st.key,
                            mixState.muted ? { muted: false } : { muted: true, solo: false }
                          )
                        }
                        title="静音此轨 (Mute，开启时自动关闭独奏)"
                        className={[
                          "h-5 w-5 rounded-[4px] border text-[10px] font-mono font-bold transition-colors shrink-0",
                          mixState.muted
                            ? "border-status-error bg-status-error/20 text-status-error"
                            : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
                        ].join(" ")}
                      >
                        M
                      </button>

                      <button
                        type="button"
                        aria-pressed={mixState.solo}
                        onClick={() =>
                          onPatchStemMixer(
                            st.key,
                            mixState.solo
                              ? { solo: false }
                              : { solo: true, muted: false, selected: true }
                          )
                        }
                        title="独奏此轨 (Solo，开启时自动解除静音)"
                        className={[
                          "h-5 w-5 rounded-[4px] border text-[10px] font-mono font-bold transition-colors shrink-0",
                          mixState.solo
                            ? "border-audio-stem bg-audio-stem/20 text-audio-stem"
                            : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
                        ].join(" ")}
                      >
                        S
                      </button>

                      <button
                        type="button"
                        onClick={() => onSingleStemPlay(st.key)}
                        aria-label={isSoloPlayingThis ? `暂停 ${meta.label}` : `单独试听 ${meta.label}`}
                        title={
                          isSoloPlayingThis
                            ? "暂停试听"
                            : "单独试听此分轨（将在下方独立播放器播放）"
                        }
                        className={[
                          "h-6 w-6 rounded-[6px] border inline-flex items-center justify-center transition-all duration-150 active:scale-95",
                          isSoloPlayingThis
                            ? "border-primary/70 bg-primary/20 text-primary"
                            : "border-line bg-canvas text-ink-secondary hover:text-ink-primary hover:border-line-strong",
                        ].join(" ")}
                      >
                        {isSoloPlayingThis ? (
                          <Pause className="w-3 h-3" />
                        ) : (
                          <Play className="w-3 h-3" />
                        )}
                      </button>
                    </div>
                  </div>

                  {/* 第二行：清爽整行音量滑块 + 百分比（已移除静态 RMS 小条） */}
                  <div className="flex items-center gap-2">
                    <div className="flex-1 min-w-0">
                      <Slider
                        value={mixState.muted ? 0 : mixState.volume}
                        min={0}
                        max={1}
                        step={0.02}
                        size="sm"
                        accentColor={meta.color}
                        ariaLabel={`${meta.label} 音量`}
                        onChange={(v) =>
                          onPatchStemMixer(st.key, { volume: v, muted: false, selected: true })
                        }
                      />
                    </div>
                    <span className="w-8 text-right font-mono text-[10px] tabular-nums text-ink-disabled shrink-0">
                      {mixState.muted ? "静音" : `${volPct}%`}
                    </span>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {/* 底部独立分轨波形与可拖动播放栏（图 14 蓝框） */}
        <StemAuditionDeck
          song={selectedSong}
          stems={stems}
          stemMixerMap={stemMixerMap}
          playing={stemPlaying}
          onPlayingChange={onStemPlayingChange}
          pauseNonce={stemPauseNonce}
          stemLabelMap={STEM_META}
        />
      </div>
    </aside>
  );
};
