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
  CheckSquare,
  Square,
  Layers,
  Sparkles,
} from "lucide-react";
import {
  Button,
  Dropzone,
  SegmentedControl,
  Select,
  Slider,
  Switch,
} from "./ui";
import { StemAuditionDeck } from "./StemAuditionDeck";
import { ModelTierLegend } from "./ModelTierLegend";
import {
  getModelReadinessInfo,
  getModelTier,
  getModelTierRank,
} from "../constants/modelColors";
import {
  WORKFLOW_PRESETS,
  evaluateWorkflowPreset,
  type WorkflowPreset,
} from "../constants/workflowPresets";
import {
  localizeInstrumentLabel,
  localizeModelTitle,
  localizeStemLabel,
  useI18n,
  type MessageKey,
} from "../i18n";
import {
  estimateBatchEta,
  estimateSeparationEta,
  estimateTranscriptionEta,
  formatEtaRange,
} from "../utils/etaEstimator";
import type { StemMixerState } from "./TransportBar";
import type {
  ModelInfo,
  MuScriptorGgufStatus,
  MuScriptorInstrumentOption,
  MuScriptorStatus,
  SeparationModelOption,
  SongSummary,
  StemPianoDiagnosis,
  SystemInfo,
  TaskRecord,
  TranscriberOption,
} from "../types/api";

export type WorkflowMode = "stem_first" | "direct_orig";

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
  activePresetId?: string | null;
  onApplyWorkflowPreset?: (preset: WorkflowPreset) => void;
  workflowMode: WorkflowMode;
  onChangeWorkflowMode: (mode: WorkflowMode) => void;
  separationModels: SeparationModelOption[];
  sepModelKey: string;
  onChangeSepModelKey: (key: string) => void;
  onSeparate: () => void;
  onSeparateWithModel?: (modelKey: string) => void;
  dereverbEnabled?: boolean;
  onToggleDereverb?: (enabled: boolean) => void;
  onOpenModelsPage?: (focusModelKey?: string) => void;

  allowedSources: string[];
  sourceDiagnosis?: StemPianoDiagnosis | null;
  transcribeSource: string;
  onSelectTranscribeSource: (sourceKey: string) => void;
  transcribers: TranscriberOption[];
  transcribeEngine: string;
  onChangeTranscribeEngine: (key: string) => void;
  onTranscribe: () => void;
  activeSongTask: TaskRecord | null;
  systemInfo?: SystemInfo | null;
  models?: ModelInfo[];
  muscriptorStatus?: MuScriptorStatus | null;
  ggufStatus?: MuScriptorGgufStatus | null;

  // M3 多乐器、GGUF 规格与批量队列
  muscriptorInstruments?: MuScriptorInstrumentOption[];
  instrumentMode?: "piano" | "auto" | "custom";
  onChangeInstrumentMode?: (mode: "piano" | "auto" | "custom") => void;
  selectedInstruments?: string[];
  onToggleInstrument?: (key: string) => void;
  ggufVariant?: "small" | "medium" | "large";
  onChangeGgufVariant?: (v: "small" | "medium" | "large") => void;
  batchBusy?: boolean;
  batchAutoPerSong?: boolean;
  onChangeBatchAutoPerSong?: (v: boolean) => void;
  onBatchProcess?: (
    songIds: string[],
    mode: "separate" | "transcribe" | "separate_and_transcribe"
  ) => void;

  // 独立分离音轨单/多轨同步试听与波形播放
  stemPlaying: boolean;
  onStemPlayingChange: (playing: boolean) => void;
  stemPauseNonce: number;
  stemSpaceBound?: boolean;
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

  activePresetId = null,
  onApplyWorkflowPreset,
  workflowMode,
  onChangeWorkflowMode,
  separationModels,
  sepModelKey,
  onChangeSepModelKey,
  onSeparate,
  onSeparateWithModel,
  dereverbEnabled = false,
  onToggleDereverb,
  onOpenModelsPage,

  allowedSources,
  sourceDiagnosis,
  transcribeSource,
  onSelectTranscribeSource,
  transcribers,
  transcribeEngine,
  onChangeTranscribeEngine,
  onTranscribe,
  activeSongTask,
  systemInfo = null,
  models,
  muscriptorStatus,
  ggufStatus,

  muscriptorInstruments = [],
  instrumentMode = "piano",
  onChangeInstrumentMode,
  selectedInstruments = ["acoustic_piano"],
  onToggleInstrument,
  ggufVariant = "medium",
  onChangeGgufVariant,
  batchBusy = false,
  batchAutoPerSong = false,
  onChangeBatchAutoPerSong,
  onBatchProcess,

  stemPlaying,
  onStemPlayingChange,
  stemPauseNonce,
  stemSpaceBound = false,
  stemMixerMap,
  onToggleStemSelected,
  onSelectAllStems,
  onPatchStemMixer,
  onSingleStemPlay,
  onPlaySelectedStems,
}) => {
  const { locale, t } = useI18n();
  const [batchMode, setBatchMode] = React.useState(false);

  const localizedStemMeta = React.useMemo(
    () => ({
      piano: { label: localizeStemLabel("piano", t), color: "var(--color-stem-piano)" },
      vocals: { label: localizeStemLabel("vocals", t), color: "var(--color-stem-vocals)" },
      drums: { label: localizeStemLabel("drums", t), color: "var(--color-stem-drums)" },
      bass: { label: localizeStemLabel("bass", t), color: "var(--color-stem-bass)" },
      guitar: { label: localizeStemLabel("guitar", t), color: "var(--color-stem-guitar)" },
      other: { label: localizeStemLabel("other", t), color: "var(--color-stem-other)" },
    }),
    [t]
  );

  const sourceLabelForKey = (src: string): string => {
    if (src === "original") return t("sidebar.sourceOrig");
    const known = ["piano", "vocals", "drums", "bass", "guitar", "other", "piano+other", "noreverb"];
    if (known.includes(src)) return localizeStemLabel(src, t);
    return t("sidebar.sourcePrefix", { src });
  };
  const [batchSelectedIds, setBatchSelectedIds] = React.useState<Set<string>>(() => new Set());

  const audioSongs = React.useMemo(() => songs.filter((s) => !s.is_midi_only), [songs]);
  const toggleBatchSong = (id: string) => {
    setBatchSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };
  const activeBatchIds = React.useMemo(
    () => audioSongs.filter((s) => batchSelectedIds.has(s.id)).map((s) => s.id),
    [audioSongs, batchSelectedIds]
  );
  const batchDurations = React.useMemo(
    () =>
      audioSongs
        .filter((s) => batchSelectedIds.has(s.id))
        .map((s) => Number(s.duration || 0)),
    [audioSongs, batchSelectedIds]
  );

  const selectedSong = songs.find((s) => s.id === selectedSongId) ?? null;
  const stems = selectedSong?.stems ?? [];
  const hasStems = stems.length > 0;
  const sepEta = selectedSong && !selectedSong.is_midi_only
    ? estimateSeparationEta(sepModelKey, selectedSong.duration, systemInfo, dereverbEnabled)
    : null;
  const transEta = selectedSong && !selectedSong.is_midi_only
    ? estimateTranscriptionEta(transcribeEngine, selectedSong.duration, systemInfo, {
        ggufVariant,
        dereverb: workflowMode === "direct_orig" ? dereverbEnabled : false,
      })
    : null;
  const batchAllEta =
    batchDurations.length > 0
      ? estimateBatchEta(
          batchDurations,
          workflowMode === "direct_orig" ? "transcribe" : "separate_and_transcribe",
          sepModelKey,
          transcribeEngine,
          systemInfo,
          { dereverb: dereverbEnabled, ggufVariant }
        )
      : null;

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
    .sort((a, b) => getModelTierRank(a.key, a.tier) - getModelTierRank(b.key, b.tier))
    .map((m) => {
      const tier = getModelTier(m.key, m.tier, locale);
      const readiness = getModelReadinessInfo("sep", m.key, models, muscriptorStatus, ggufStatus, locale);
      const locLabel = localizeModelTitle(m.key, m.label, locale);
      return {
        value: m.key,
        label: locLabel,
        shortLabel: localizeModelTitle(m.key, m.short_label || m.label, locale),
        statusBadge: readiness.ready ? undefined : (readiness.statusTag ?? t("common.missing")),
        hint: readiness.ready
          ? `${tier.meaning} · ${m.min_tier}`
          : `${readiness.statusTag ?? t("common.missing")} · ${m.min_tier}`,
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
          label: sourceLabelForKey(src),
          dotColor: SOURCE_COLOR_MAP[src.toLowerCase()] ?? "var(--color-audio-stem)",
        }))
      : [{ value: "__none__", label: t("sidebar.needStep1Option"), disabled: true }];

  const engineSelectOptions = [...transcribers]
    .sort((a, b) => getModelTierRank(a.key, a.tier) - getModelTierRank(b.key, b.tier))
    .map((tr) => {
      const tier = getModelTier(tr.key, tr.tier, locale);
      const readiness = getModelReadinessInfo("trans", tr.key, models, muscriptorStatus, ggufStatus, locale);
      const locName = localizeModelTitle(tr.key, tr.name, locale);
      const shortEngineLabel = locName.replace(/（[^）]*）|\([^)]*\)/g, "").trim() || locName;
      return {
        value: tr.key,
        label: locName,
        shortLabel: shortEngineLabel,
        statusBadge: readiness.ready ? undefined : (readiness.statusTag ?? t("common.missing")),
        hint: readiness.ready
          ? tier.meaning
          : `${t("common.notReady")} (${readiness.statusTag ?? t("common.missing")})`,
        dotColor: tier.color,
        badge: tier.badge,
        shortBadge: tier.tier,
        badgeColor: tier.color,
        badgeBg: tier.bg,
        badgeBorder: tier.border,
      };
    });

  const sepReadiness = getModelReadinessInfo("sep", sepModelKey, models, muscriptorStatus, ggufStatus, locale);
  const histSepModelKey = selectedSong?.sep_model ?? "";
  const histSepSpec = separationModels.find((m) => m.key === histSepModelKey);
  const histSepLabel = histSepSpec
    ? localizeModelTitle(histSepModelKey, histSepSpec.short_label || histSepSpec.label, locale)
    : histSepModelKey;
  const histSepReadiness = histSepModelKey
    ? getModelReadinessInfo("sep", histSepModelKey, models, muscriptorStatus, ggufStatus, locale)
    : { ready: false };

  const isSeparating = activeSongTask?.kind === "separate";
  const isTranscribing = activeSongTask?.kind === "transcribe";
  const isBlockingSepOrTrans = Boolean(
    activeSongTask &&
      (activeSongTask.kind === "separate" ||
        activeSongTask.kind === "transcribe" ||
        activeSongTask.kind === "batch")
  );
  const dereverbTier = getModelTier("dereverb_mel_band_roformer", undefined, locale);
  const dereverbReadiness = getModelReadinessInfo(
    "sep",
    "dereverb_mel_band_roformer",
    models,
    muscriptorStatus,
    ggufStatus,
    locale
  );

  const selectedCount = stems.filter((st) => stemMixerMap[st.key]?.selected ?? true).length;
  const allSelected = hasStems && selectedCount === stems.length;
  const anySolo = stems.some(
    (st) => (stemMixerMap[st.key]?.selected ?? true) && stemMixerMap[st.key]?.solo
  );

  return (
    <aside className="w-[310px] shrink-0 border-r border-line bg-surface flex flex-col min-h-0">
      {/* 1. 顶部导入与曲目队列 */}
      <div className="p-2.5 border-b border-line flex flex-col gap-2 shrink-0">
        <div className="flex items-center justify-between gap-2 min-w-0">
          <h2 className="text-[13px] font-semibold text-ink-primary flex items-center gap-1.5 min-w-0">
            <Music className="w-3.5 h-3.5 text-primary shrink-0" />
            <span className="truncate">{t("sidebar.queueTitle")}</span>
            <span className="px-1.5 py-px rounded-[5px] bg-canvas border border-line font-mono tabular-nums text-[11px] text-ink-secondary shrink-0">
              {songs.length}
            </span>
          </h2>
          <div className="flex items-center gap-1 shrink-0">
            {onBatchProcess && audioSongs.length > 0 && (
              <button
                type="button"
                aria-pressed={batchMode}
                onClick={() => {
                  setBatchMode((v) => {
                    const next = !v;
                    if (next && batchSelectedIds.size === 0) {
                      setBatchSelectedIds(new Set(audioSongs.map((s) => s.id)));
                    }
                    return next;
                  });
                }}
                className={[
                  "h-6 px-2 rounded-[6px] border text-[10px] font-medium inline-flex items-center gap-1 transition-colors whitespace-nowrap",
                  batchMode
                    ? "border-primary bg-primary/15 text-primary"
                    : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
                ].join(" ")}
                title={t("sidebar.batchTip")}
              >
                <Layers className="w-3 h-3 shrink-0" />
                {t("sidebar.batch")}
              </button>
            )}
            <Button
              size="sm"
              variant="outline"
              icon={<Plus className="w-3.5 h-3.5" />}
              onClick={onPickFiles}
              disabled={importing}
              className="whitespace-nowrap"
            >
              {t("common.importFile")}
            </Button>
          </div>
        </div>

        <Dropzone
          compact
          onPickFiles={onPickFiles}
          isDragging={isDragging}
          loading={importing}
          errorMessage={importError}
          title={t("sidebar.dropTitle")}
        />

        <div className="max-h-[128px] overflow-y-auto space-y-1 pr-0.5">
          {songs.length === 0 ? (
            <div className="px-2 py-4 text-center text-[11px] text-ink-disabled leading-relaxed">
              {t("sidebar.dropEmpty")}
            </div>
          ) : (
            songs.map((song) => {
              const selected = song.id === selectedSongId;
              return (
                <div
                  key={song.id}
                  role="button"
                  tabIndex={0}
                  onClick={() => {
                    if (batchMode && !song.is_midi_only) {
                      toggleBatchSong(song.id);
                    } else {
                      onSelectSong(song.id);
                    }
                  }}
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
                    <div className="flex items-center gap-1.5 min-w-0">
                      {batchMode && !song.is_midi_only && (
                        <span className="text-primary shrink-0">
                          {batchSelectedIds.has(song.id) ? (
                            <CheckSquare className="w-3.5 h-3.5" />
                          ) : (
                            <Square className="w-3.5 h-3.5 text-ink-disabled" />
                          )}
                        </span>
                      )}
                      <span className="text-[12px] font-medium text-ink-primary truncate min-w-0">
                        {song.name}
                      </span>
                    </div>
                    <button
                      type="button"
                      aria-label={`${t("common.delete")} ${song.name}`}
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
                      {song.is_midi_only ? (
                        <>
                          <span className="text-ink-disabled">·</span>
                          <span className="px-1 py-px rounded bg-primary/15 text-primary text-[9px] font-semibold">
                            MIDI
                          </span>
                        </>
                      ) : (
                        <>
                          <span className="text-ink-disabled">·</span>
                          <span>{(song.sample_rate / 1000).toFixed(1).replace(/\.0$/, "")}kHz</span>
                        </>
                      )}
                      {song.has_manual_edits && (
                        <span className="px-1 py-px rounded bg-status-warning/15 text-status-warning text-[9px] font-semibold">
                          {t("sidebar.manualEditedTag")}
                        </span>
                      )}
                      {song.stems.length > 0 && (
                        <span className="inline-flex items-center gap-0.5 rounded px-1 py-px bg-audio-stem/15 text-audio-stem">
                          <Disc3 className="w-2.5 h-2.5" />
                          {t("sidebar.stemsTag", { count: song.stems.length })}
                        </span>
                      )}
                    </div>
                    {song.has_midi ? (
                      <span className="inline-flex items-center gap-0.5 text-primary font-medium shrink-0">
                        <CheckCircle2 className="w-2.5 h-2.5" />
                        {t("sidebar.notesTag", { count: song.note_count })}
                      </span>
                    ) : (
                      <span className="text-ink-disabled shrink-0">{t("sidebar.pendingTrans")}</span>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>

        {batchMode && onBatchProcess && audioSongs.length > 0 && (
          <div className="rounded-[7px] border border-primary/35 bg-canvas p-2 space-y-1.5 text-[10px]">
            <div className="flex items-center justify-between gap-1">
              <span className="text-ink-secondary font-medium">
                {t("sidebar.batchSelected", { done: activeBatchIds.length, total: audioSongs.length })}
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() =>
                    setBatchSelectedIds(
                      activeBatchIds.length === audioSongs.length
                        ? new Set()
                        : new Set(audioSongs.map((s) => s.id))
                    )
                  }
                  className="text-primary hover:underline"
                >
                  {activeBatchIds.length === audioSongs.length
                    ? t("sidebar.clearSel")
                    : t("sidebar.selectAll")}
                </button>
              </div>
            </div>
            {onChangeBatchAutoPerSong && (
              <div className="flex items-center justify-between gap-2 text-[10px]">
                <span className="text-ink-secondary truncate">{t("sidebar.batchAutoPerSong")}</span>
                <Switch
                  checked={batchAutoPerSong}
                  onChange={onChangeBatchAutoPerSong}
                  disabled={batchBusy}
                  tone="primary"
                />
              </div>
            )}
            <div className="grid grid-cols-3 gap-1">
              <button
                type="button"
                disabled={batchBusy || activeBatchIds.length === 0}
                onClick={() => onBatchProcess(activeBatchIds, "separate")}
                className="h-6 rounded-[5px] border border-line bg-surface hover:border-line-strong text-ink-primary disabled:opacity-45 font-medium truncate px-1"
              >
                {t("sidebar.batchSep")}
              </button>
              <button
                type="button"
                disabled={batchBusy || activeBatchIds.length === 0}
                onClick={() => onBatchProcess(activeBatchIds, "transcribe")}
                className="h-6 rounded-[5px] border border-line bg-surface hover:border-line-strong text-ink-primary disabled:opacity-45 font-medium truncate px-1"
              >
                {t("sidebar.batchTrans")}
              </button>
              <button
                type="button"
                disabled={batchBusy || activeBatchIds.length === 0}
                onClick={() => onBatchProcess(activeBatchIds, "separate_and_transcribe")}
                className="h-6 rounded-[5px] bg-primary text-canvas hover:opacity-90 disabled:opacity-45 font-semibold truncate px-1"
              >
                {batchBusy ? t("common.running") : t("sidebar.batchAll")}
              </button>
            </div>
            {batchAllEta && (
              <div className="text-[9px] font-mono tabular-nums text-ink-disabled">
                {t("sidebar.batchEta", { eta: formatEtaRange(batchAllEta.minSec, batchAllEta.maxSec, locale) })}
              </div>
            )}
          </div>
        )}
      </div>

      {/* 2. 中部：方案 B 分轨与转写控制台 */}
      <div className="p-2.5 border-b border-line bg-canvas/35 space-y-2 shrink-0 max-h-[44vh] overflow-y-auto">
        {selectedSong?.is_midi_only ? (
          <div className="rounded-[8px] border border-primary/35 bg-primary/10 px-2.5 py-2 text-[11px] text-ink-secondary leading-relaxed">
            <div className="font-semibold text-primary mb-0.5">{t("sidebar.midiImportedTitle")}</div>
            {t("sidebar.midiImportedDesc")}
          </div>
        ) : (
        <>
        <div className="rounded-[7px] border border-line bg-surface px-2 py-1.5 space-y-1">
          <div className="flex items-center justify-between gap-1.5 text-[10px]">
            <span className="font-semibold text-primary inline-flex items-center gap-1 shrink-0">
              <Sparkles className="w-3 h-3" /> {t("sidebar.presetTitle")}
            </span>
            {onOpenModelsPage && (
              <button
                type="button"
                onClick={() => onOpenModelsPage()}
                className="text-ink-disabled hover:text-primary transition-colors truncate"
              >
                {t("sidebar.presetConfig")}
              </button>
            )}
          </div>
          {onApplyWorkflowPreset && (
            <Select
              size="sm"
              ariaLabel={t("sidebar.presetTitle")}
              placeholder={t("sidebar.presetPlaceholder")}
              value={activePresetId ?? ""}
              menuMinWidth={260}
              options={WORKFLOW_PRESETS.map((preset) => {
                const ev = evaluateWorkflowPreset(preset, models ?? [], muscriptorStatus, ggufStatus);
                return {
                  value: preset.id,
                  label: t(`preset.${preset.id}.title` as MessageKey),
                  hint: t(`preset.${preset.id}.sub` as MessageKey),
                  badge: ev.allReady ? "✓" : `${ev.readyCount}/${ev.totalCount}`,
                  badgeColor: ev.allReady ? "var(--color-status-success)" : "var(--color-status-warning)",
                  badgeBg: ev.allReady ? "rgba(52, 211, 153, 0.14)" : "rgba(245, 196, 81, 0.14)",
                  badgeBorder: ev.allReady ? "rgba(52, 211, 153, 0.35)" : "rgba(245, 196, 81, 0.35)",
                };
              })}
              onChange={(val) => {
                const chosen = WORKFLOW_PRESETS.find((p) => p.id === val);
                if (chosen) onApplyWorkflowPreset(chosen);
              }}
              className="w-full"
            />
          )}
        </div>

        <SegmentedControl<WorkflowMode>
          value={workflowMode}
          size="xs"
          ariaLabel={t("sidebar.modeAria")}
          className="w-full"
          items={[
            {
              id: "stem_first",
              label: t("sidebar.modeStemFirst"),
              dotColor: "var(--color-audio-stem)",
            },
            {
              id: "direct_orig",
              label: t("sidebar.modeDirectOrig"),
              dotColor: "var(--color-audio-orig)",
            },
          ]}
          onChange={onChangeWorkflowMode}
        />

        <ModelTierLegend variant="collapsible" />

        {onToggleDereverb && (
          <div className="rounded-[7px] border border-line bg-surface px-2.5 py-2 space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0 flex items-center gap-1.5">
                <span className="text-[11px] font-medium text-ink-primary truncate">
                  {t("sidebar.dereverbTitle")}
                </span>
                <span
                  className="rounded px-1 text-[9px] font-semibold leading-tight shrink-0"
                  style={{
                    color: dereverbTier.color,
                    backgroundColor: dereverbTier.bg,
                    border: `1px solid ${dereverbTier.border}`,
                  }}
                >
                  {dereverbTier.tier}
                </span>
              </div>
              <Switch
                checked={dereverbEnabled}
                onChange={onToggleDereverb}
                disabled={isBlockingSepOrTrans}
                tone="secondary"
              />
            </div>
            <div className="flex items-center justify-between gap-2 text-[10px] text-ink-secondary leading-snug">
              <span className="min-w-0">
                {dereverbEnabled ? t("sidebar.dereverbOnDesc") : t("sidebar.dereverbOffDesc")}
              </span>
              {!dereverbReadiness.ready && onOpenModelsPage && (
                <button
                  type="button"
                  onClick={() => onOpenModelsPage("dereverb_mel_band_roformer")}
                  className="px-1.5 py-0.5 rounded border border-status-warning/45 bg-status-warning/10 text-status-warning hover:bg-status-warning/20 shrink-0 font-medium transition-colors"
                >
                  {t("common.goDownload")}
                </button>
              )}
            </div>
          </div>
        )}

        {workflowMode === "stem_first" ? (
          <div className="space-y-2">
            {/* 第 1 步：先分轨 */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px] gap-1">
                <span className="font-medium text-ink-secondary truncate">{t("sidebar.step1Title")}</span>
                {hasStems && (
                  <span className="text-status-success font-mono text-[10px] shrink-0">
                    {t("sidebar.stemsCount", { count: stems.length })}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                <Select
                  value={sepModelKey}
                  options={sepSelectOptions}
                  onChange={onChangeSepModelKey}
                  ariaLabel={t("sidebar.step1Title")}
                  className="flex-1 min-w-0"
                  menuMinWidth={290}
                  footer={<ModelTierLegend variant="compact" />}
                />
                <Button
                  size="sm"
                  variant="outline"
                  disabled={!selectedSong || isBlockingSepOrTrans}
                  feedback={isSeparating ? "loading" : "idle"}
                  icon={<Split className="w-3.5 h-3.5 text-audio-stem" />}
                  onClick={onSeparate}
                  className="shrink-0 whitespace-nowrap"
                >
                  {hasStems ? t("sidebar.btnReseparate") : t("sidebar.btnSeparate")}
                </Button>
              </div>
              {sepEta && (
                <div className="text-[10px] font-mono tabular-nums text-ink-disabled">
                  {t(sepEta.calibrated ? "sidebar.etaCalibrated" : "sidebar.etaLine", {
                    eta: formatEtaRange(sepEta.minSec, sepEta.maxSec, locale),
                  })}
                </div>
              )}
              {!sepReadiness.ready && (
                <div className="flex items-center justify-between gap-2 rounded-[5px] border border-status-warning/35 bg-status-warning/10 px-2 py-1 text-[10px] text-status-warning">
                  <span className="truncate">
                    {t("sidebar.sepModelNotReady", { tag: sepReadiness.statusTag ?? t("common.missing") })}
                  </span>
                  {onOpenModelsPage && (
                    <button
                      type="button"
                      onClick={() => onOpenModelsPage(sepReadiness.focusModelKey ?? sepModelKey)}
                      className="shrink-0 font-semibold underline hover:text-ink-primary"
                    >
                      {t("sidebar.btnDownload")}
                    </button>
                  )}
                </div>
              )}
            </div>

            {/* 第 2 步：从分轨中选择再转写 */}
            <div className="space-y-1 pt-1 border-t border-line/60">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-medium text-ink-secondary truncate">{t("sidebar.step2Title")}</span>
              </div>
              <Select
                value={effectiveSourceValue || "__none__"}
                options={sourceSelectOptions}
                onChange={(v) => {
                  if (v !== "__none__") onSelectTranscribeSource(v);
                }}
                disabled={!hasStems}
                ariaLabel={t("sidebar.step2Title")}
                className="w-full"
                menuMinWidth={260}
              />
              <div className="flex items-center gap-1.5">
                <Select
                  value={transcribeEngine}
                  options={engineSelectOptions}
                  onChange={onChangeTranscribeEngine}
                  ariaLabel={t("sidebar.step2Title")}
                  className="flex-1 min-w-0"
                  menuMinWidth={290}
                  footer={<ModelTierLegend variant="compact" />}
                />
                <Button
                  size="sm"
                  variant="primary"
                  disabled={!canTranscribe || isBlockingSepOrTrans}
                  feedback={isTranscribing ? "loading" : "idle"}
                  icon={<Wand2 className="w-3.5 h-3.5" />}
                  onClick={onTranscribe}
                  title={!hasStems ? t("sidebar.stemFirstGuard") : t("sidebar.btnTranscribe")}
                  className="shrink-0 whitespace-nowrap"
                >
                  {selectedSong?.has_midi ? t("sidebar.btnRetranscribe") : t("sidebar.btnTranscribe")}
                </Button>
              </div>
              {transEta && (
                <div className="text-[10px] font-mono tabular-nums text-ink-disabled">
                  {t(transEta.calibrated ? "sidebar.etaCalibrated" : "sidebar.etaLine", {
                    eta: formatEtaRange(transEta.minSec, transEta.maxSec, locale),
                  })}
                </div>
              )}
              {!hasStems && selectedSong && (
                <div className="text-[10px] text-audio-stem/90 leading-snug">
                  {t("sidebar.stemFirstGuard")}
                </div>
              )}
              {hasStems &&
                sourceDiagnosis &&
                (sourceDiagnosis.kind === "solo_piano" || sourceDiagnosis.kind === "piano_empty") && (
                  <div className="rounded-[6px] border border-primary/40 bg-primary/10 px-2 py-1.5 text-[10px] text-ink-secondary leading-snug space-y-1">
                    <div>
                      {effectiveSourceValue === "piano"
                        ? t("sidebar.soloDiagLeak")
                        : t("sidebar.soloDiagAuto")}
                    </div>
                    <div className="flex items-center gap-1.5 flex-wrap">
                      {effectiveSourceValue === "piano" &&
                        stemSourcesOnly.includes("piano+other") && (
                          <button
                            type="button"
                            onClick={() => onSelectTranscribeSource("piano+other")}
                            className="px-1.5 py-0.5 rounded bg-primary/20 text-primary hover:bg-primary/30 font-medium transition-colors"
                          >
                            {t("sidebar.usePianoOther")}
                          </button>
                        )}
                      <button
                        type="button"
                        onClick={() => onChangeWorkflowMode("direct_orig")}
                        className="px-1.5 py-0.5 rounded border border-primary/45 text-primary hover:bg-primary/20 font-medium transition-colors"
                      >
                        {t("sidebar.useDirect")}
                      </button>
                    </div>
                  </div>
                )}
              {hasStems &&
                sourceDiagnosis?.kind === "piano_leaked_mixed" &&
                effectiveSourceValue === "piano" && (
                  <div className="text-[10px] text-audio-stem/90 leading-snug">
                    {t("sidebar.leakTip")}
                  </div>
                )}
            </div>
          </div>
        ) : (
          <div className="space-y-1.5">
            <div className="text-[11px] text-ink-secondary leading-snug">
              {t("sidebar.directLongDesc")}
            </div>
            <div className="flex items-center gap-1.5">
              <Select
                value={transcribeEngine}
                options={engineSelectOptions}
                onChange={onChangeTranscribeEngine}
                ariaLabel={t("sidebar.step2Title")}
                className="flex-1 min-w-0"
                menuMinWidth={290}
                footer={<ModelTierLegend variant="compact" />}
              />
                <Button
                  size="sm"
                  variant="primary"
                  disabled={!canTranscribe || isBlockingSepOrTrans}
                  feedback={isTranscribing ? "loading" : "idle"}
                  icon={<Wand2 className="w-3.5 h-3.5" />}
                  onClick={onTranscribe}
                  className="shrink-0 whitespace-nowrap"
                >
                  {selectedSong?.has_midi ? t("sidebar.btnRetranscribe") : t("sidebar.btnTranscribe")}
                </Button>
              </div>
              {transEta && (
                <div className="text-[10px] font-mono tabular-nums text-ink-disabled">
                  {t(transEta.calibrated ? "sidebar.etaCalibrated" : "sidebar.etaLine", {
                    eta: formatEtaRange(transEta.minSec, transEta.maxSec, locale),
                  })}
                </div>
              )}
          </div>
        )}
        {(transcribeEngine === "muscriptor_medium" ||
          transcribeEngine === "muscriptor_large" ||
          transcribeEngine === "muscriptor_gguf") && (
          <div className="rounded-[7px] border border-line bg-surface px-2 py-2 space-y-1.5 text-[10px]">
            {transcribeEngine === "muscriptor_gguf" && onChangeGgufVariant && (
              <div className="flex items-center justify-between gap-1.5">
                <span className="text-ink-secondary font-medium shrink-0">{t("sidebar.ggufSize")}</span>
                <div className="flex items-center gap-1">
                  {(["small", "medium", "large"] as const).map((v) => {
                    const gTier = getModelTier(`muscriptor_gguf_${v}`, undefined, locale);
                    return (
                      <button
                        key={v}
                        type="button"
                        onClick={() => onChangeGgufVariant(v)}
                        className={[
                          "px-1.5 py-0.5 rounded border font-mono uppercase inline-flex items-center gap-1 transition-colors",
                          ggufVariant === v
                            ? "border-primary bg-primary/15 text-primary font-semibold"
                            : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
                        ].join(" ")}
                        title={`GGUF ${v} · ${gTier.badge}`}
                      >
                        <span>{v}</span>
                        <span
                          className="rounded px-1 text-[9px] font-bold leading-tight"
                          style={{ color: gTier.color, backgroundColor: gTier.bg }}
                        >
                          {gTier.tier}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
            {onChangeInstrumentMode && (
              <>
                <div className="flex items-center justify-between gap-1.5">
                  <span className="text-ink-secondary font-medium shrink-0">{t("sidebar.instMode")}</span>
                  <div className="flex items-center gap-1">
                    {(
                      [
                        { id: "piano", label: t("sidebar.instPiano") },
                        { id: "auto", label: t("sidebar.instAuto") },
                        { id: "custom", label: t("sidebar.instCustomBtn") },
                      ] as const
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => onChangeInstrumentMode(m.id)}
                        className={[
                          "px-1.5 py-0.5 rounded border transition-colors",
                          instrumentMode === m.id
                            ? "border-primary bg-primary/15 text-primary font-semibold"
                            : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
                        ].join(" ")}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>
                {instrumentMode === "custom" && muscriptorInstruments.length > 0 && onToggleInstrument && (
                  <div className="flex flex-wrap gap-1 pt-1 border-t border-line/60 max-h-24 overflow-y-auto">
                    {muscriptorInstruments.map((inst) => {
                      const active = selectedInstruments.includes(inst.key);
                      return (
                        <button
                          key={inst.key}
                          type="button"
                          onClick={() => onToggleInstrument(inst.key)}
                          className={[
                            "px-1.5 py-0.5 rounded-[4px] border text-[10px] transition-colors",
                            active
                              ? "border-primary bg-primary/15 text-primary font-medium"
                              : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
                          ].join(" ")}
                        >
                          {localizeInstrumentLabel(inst.key, inst.label, locale)}
                        </button>
                      );
                    })}
                  </div>
                )}
              </>
            )}
          </div>
        )}
        </>
        )}
      </div>

      {/* 3. 下部：分离音轨多轨同步混音试听区 */}
      <div className="flex-1 min-h-[150px] flex flex-col bg-canvas/45">
        <div className="px-2.5 py-2 border-b border-line/80 flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <AudioLines className="w-3.5 h-3.5 text-audio-stem shrink-0" />
            <span className="text-[12px] font-semibold text-ink-primary truncate">
              {t("sidebar.auditionTitle")} {hasStems ? `(${selectedCount}/${stems.length})` : ""}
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
              >
                {t("sidebar.auditionAll")}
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
              >
                {stemPlaying ? (
                  <Pause className="w-2.5 h-2.5" />
                ) : (
                  <Play className="w-2.5 h-2.5" />
                )}
                {stemPlaying ? t("sidebar.pauseSel") : t("sidebar.playSel")}
              </button>
            </div>
          )}
        </div>

        <div className="flex-1 overflow-y-auto p-1.5 space-y-1.5">
          {!hasStems ? (
            selectedSong?.sep_model ? (
              <div className="mx-1 my-2 rounded-[8px] border border-status-warning/40 bg-status-warning/10 p-3 text-center space-y-2">
                <div className="text-[11px] font-medium text-status-warning">
                  {t("sidebar.histMissing", { model: histSepLabel })}
                </div>
                <div className="text-[10px] text-ink-secondary leading-relaxed">
                  {t("sidebar.histMissingDesc")}
                </div>
                <div className="flex flex-wrap items-center justify-center gap-1.5">
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={isBlockingSepOrTrans}
                    feedback={isSeparating ? "loading" : "idle"}
                    icon={<Split className="w-3.5 h-3.5 text-audio-stem" />}
                    onClick={onSeparate}
                  >
                    {t("sidebar.btnReseparate")}
                  </Button>
                  {!sepReadiness.ready &&
                    histSepModelKey &&
                    histSepModelKey !== sepModelKey &&
                    histSepReadiness.ready &&
                    onSeparateWithModel && (
                      <Button
                        size="sm"
                        variant="primary"
                        disabled={isBlockingSepOrTrans}
                        feedback={isSeparating ? "loading" : "idle"}
                        icon={<Split className="w-3.5 h-3.5" />}
                        onClick={() => onSeparateWithModel(histSepModelKey)}
                      >
                        {t("sidebar.histOldBtn", { model: histSepLabel })}
                      </Button>
                    )}
                </div>
              </div>
            ) : (
              <div className="px-3 py-6 text-center text-[11px] text-ink-disabled leading-relaxed">
                {selectedSong ? t("sidebar.auditionEmpty") : t("sidebar.emptyNoSong")}
              </div>
            )
          ) : (
            stems.map((st) => {
              const keyLower = st.key.toLowerCase();
              const meta =
                localizedStemMeta[keyLower as keyof typeof localizedStemMeta] ?? {
                  label: localizeStemLabel(st.key, t) || st.name,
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
                  <div className="flex items-center justify-between gap-1.5">
                    <button
                      type="button"
                      onClick={() => onSelectTranscribeSource(st.key)}
                      className="flex items-center gap-1.5 min-w-0 flex-1 text-left focus-visible:outline-none"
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
                          {t("sidebar.sourceBadge")}
                        </span>
                      )}
                    </button>

                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        aria-pressed={mixState.selected}
                        onClick={() => onToggleStemSelected(st.key)}
                        aria-label={meta.label}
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
                        title="Mute (M)"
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
                        title="Solo (S)"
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
                        aria-label={isSoloPlayingThis ? t("transport.pause") : t("transport.play")}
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

                  <div className="flex items-center gap-2">
                    <div className="flex-1 min-w-0">
                      <Slider
                        value={mixState.muted ? 0 : mixState.volume}
                        min={0}
                        max={1}
                        step={0.02}
                        size="sm"
                        accentColor={meta.color}
                        ariaLabel={meta.label}
                        onChange={(v) =>
                          onPatchStemMixer(st.key, { volume: v, muted: false, selected: true })
                        }
                      />
                    </div>
                    <span className="w-8 text-right font-mono text-[10px] tabular-nums text-ink-disabled shrink-0">
                      {mixState.muted ? t("sidebar.muteShort") : `${volPct}%`}
                    </span>
                  </div>
                </div>
              );
            })
          )}
        </div>

        <StemAuditionDeck
          song={selectedSong}
          stems={stems}
          stemMixerMap={stemMixerMap}
          playing={stemPlaying}
          onPlayingChange={onStemPlayingChange}
          pauseNonce={stemPauseNonce}
          spaceBound={stemSpaceBound}
          stemLabelMap={localizedStemMeta}
        />
      </div>
    </aside>
  );
};
