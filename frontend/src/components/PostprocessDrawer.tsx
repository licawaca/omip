// 右侧「修音 · 练琴适配 · 谱面导出」工作台抽屉：三页签紧凑切换，默认只露必要控制项。
import React, { useState, useEffect } from "react";
import {
  ChevronRight,
  ChevronLeft,
  ChevronDown,
  SlidersHorizontal,
  Download,
  RotateCcw,
  Sparkles,
  FileText,
  Gamepad2,
} from "lucide-react";
import { Button, Switch, Badge, Select, NumericInput } from "./ui";
import { StemExportMenu, type StemExportExt } from "./StemExportMenu";
import { localizeModelTitle, localizeStemLabel, useI18n, type MessageKey } from "../i18n";
import { formatEtaRange } from "../utils/etaEstimator";
import type {
  MidiProject,
  PlayableArrangeParams,
  PlayableArrangeStats,
  PostprocessParams,
  RecommendationPlan,
  SongRecommendation,
  StemSummary,
  SystemInfo,
} from "../types/api";

export const DEFAULT_POSTPROCESS_PARAMS: PostprocessParams = {
  remove_short: true,
  min_note_duration: 0.010,
  merge_overlaps: true,
  merge_gap: 0.0,
  normalize_velocity: false,
  target_velocity: 88,
  velocity_floor: 24,
  quantize: false,
  quantize_grid: "1/16",
  min_pitch: 21,
  max_pitch: 108,
  prune_ghost_tracks: true,
};

const BEGINNER_PRESETS: { id: string; label: string; desc: string; patch: Partial<PostprocessParams> }[] = [
  {
    id: "balanced",
    label: "推荐修整",
    desc: "去杂音 · 接断音",
    patch: {
      remove_short: true,
      min_note_duration: 0.010,
      merge_overlaps: true,
      merge_gap: 0.0,
      normalize_velocity: false,
      quantize: false,
      prune_ghost_tracks: true,
    },
  },
  {
    id: "natural",
    label: "保留原味",
    desc: "尽量保留原演奏",
    patch: {
      remove_short: false,
      merge_overlaps: true,
      merge_gap: 0.0,
      normalize_velocity: false,
      quantize: false,
      prune_ghost_tracks: true,
    },
  },
  {
    id: "tidy",
    label: "强力规整",
    desc: "去碎音 · 匀音 · 齐拍",
    patch: {
      remove_short: true,
      min_note_duration: 0.025,
      merge_overlaps: true,
      merge_gap: 0.015,
      normalize_velocity: true,
      target_velocity: 88,
      velocity_floor: 28,
      quantize: true,
      quantize_grid: "1/16",
      prune_ghost_tracks: true,
    },
  },
];

const ARRANGE_PRESETS: { id: string; label: string; desc: string; params: PlayableArrangeParams }[] = [
  {
    id: "comfort_88",
    label: "练琴舒适 (88键)",
    desc: "跨度压至八度内，保留完整和声",
    params: {
      preset: "comfort_88",
      min_pitch: 21,
      max_pitch: 108,
      max_hand_span: 12,
      max_polyphony_per_hand: 4,
      keep_melody_bass_skeleton: false,
      simplify_trills_ms: 0,
      preserve_pedal: true,
      split_hands_tracks: false,
    },
  },
  {
    id: "roblox_61",
    label: "61键游戏适配",
    desc: "C2–C7(36-96) · 虚拟琴/自动弹奏",
    params: {
      preset: "roblox_61",
      min_pitch: 36,
      max_pitch: 96,
      max_hand_span: 12,
      max_polyphony_per_hand: 3,
      keep_melody_bass_skeleton: false,
      simplify_trills_ms: 45,
      preserve_pedal: false,
      split_hands_tracks: false,
    },
  },
  {
    id: "melody_bass",
    label: "主旋律 + 低音骨架",
    desc: "只留清晰旋律与低音根音",
    params: {
      preset: "melody_bass",
      min_pitch: 36,
      max_pitch: 96,
      max_hand_span: 12,
      max_polyphony_per_hand: 2,
      keep_melody_bass_skeleton: true,
      simplify_trills_ms: 50,
      preserve_pedal: true,
      split_hands_tracks: false,
    },
  },
  {
    id: "beginner_hands",
    label: "双手入门简版",
    desc: "常用音域 + 每手最多3键",
    params: {
      preset: "beginner_hands",
      min_pitch: 28,
      max_pitch: 100,
      max_hand_span: 14,
      max_polyphony_per_hand: 3,
      keep_melody_bass_skeleton: false,
      simplify_trills_ms: 35,
      preserve_pedal: true,
      split_hands_tracks: false,
    },
  },
];

const STEM_DOT_COLOR: Record<string, string> = {
  piano: "var(--color-stem-piano)",
  vocals: "var(--color-stem-vocals)",
  drums: "var(--color-stem-drums)",
  bass: "var(--color-stem-bass)",
  guitar: "var(--color-stem-guitar)",
  other: "var(--color-stem-other)",
};

const QUANTIZE_OPTIONS = [
  { value: "1/4", label: "按 1/4 拍（宽松）" },
  { value: "1/8", label: "按 1/8 拍（常用）" },
  { value: "1/16", label: "按 1/16 拍（标准 · 推荐）" },
  { value: "1/32", label: "按 1/32 拍（细腻）" },
  { value: "1/12", label: "按 1/12 拍（三连音）" },
  { value: "1/24", label: "按 1/24 拍（六连音）" },
];

function normalizeQuantizeGrid(val: unknown): string {
  if (typeof val === "string" && QUANTIZE_OPTIONS.some((o) => o.value === val)) {
    return val;
  }
  if (typeof val === "number" && Number.isFinite(val)) {
    if (Math.abs(val - 0.5) < 0.05) return "1/4";
    if (Math.abs(val - 0.25) < 0.04) return "1/8";
    if (Math.abs(val - 0.125) < 0.03) return "1/16";
    if (Math.abs(val - 0.0625) < 0.015) return "1/32";
  }
  return "1/16";
}

type DrawerTab = "cleanup" | "arrange" | "export";

export interface PostprocessDrawerProps {
  open: boolean;
  onToggleOpen: () => void;
  params: PostprocessParams;
  project: MidiProject | null;
  stems: StemSummary[];
  applying: boolean;
  hasManualEdits?: boolean;
  onResetManualEdits?: () => void;
  onApply: (next: PostprocessParams, base?: "raw" | "edited") => void;
  onExportMidi: (merged: boolean) => void;
  onExportStem: (stemKey: string, ext?: StemExportExt) => void;

  // AI 智能推荐方案、可弹奏化适配与谱面导出
  isMidiOnlySong?: boolean;
  recommendation?: SongRecommendation | null;
  recommendationLoading?: boolean;
  systemInfo?: SystemInfo | null;
  onApplyRecommendationPlan?: (plan: RecommendationPlan, kind: "hardware_match" | "best_quality") => void;
  arrangePreviewStats?: PlayableArrangeStats | null;
  arrangeBusy?: boolean;
  onPreviewArrange?: (params: PlayableArrangeParams) => void;
  onClearArrangePreview?: () => void;
  onExportArrange?: (params: PlayableArrangeParams) => void;
  onExportMusicXml?: () => void;
}

export const PostprocessDrawer: React.FC<PostprocessDrawerProps> = ({
  open,
  onToggleOpen,
  params,
  project,
  stems,
  applying,
  hasManualEdits = false,
  onResetManualEdits,
  onApply,
  onExportMidi,
  onExportStem,
  isMidiOnlySong = false,
  recommendation = null,
  recommendationLoading = false,
  systemInfo = null,
  onApplyRecommendationPlan,
  arrangePreviewStats = null,
  arrangeBusy = false,
  onPreviewArrange,
  onClearArrangePreview,
  onExportArrange,
  onExportMusicXml,
}) => {
  const { locale, t } = useI18n();
  const [tab, setTab] = useState<DrawerTab>("cleanup");
  const [draft, setDraft] = useState<PostprocessParams>(() => ({
    ...params,
    quantize_grid: normalizeQuantizeGrid(params.quantize_grid),
  }));
  const [showFineTune, setShowFineTune] = useState(false);
  const [conflictConfirmOpen, setConflictConfirmOpen] = useState(false);

  const [arrangeDraft, setArrangeDraft] = useState<PlayableArrangeParams>(ARRANGE_PRESETS[0].params);

  useEffect(() => {
    setDraft({
      ...params,
      quantize_grid: normalizeQuantizeGrid(params.quantize_grid),
    });
  }, [params]);

  const update = <K extends keyof PostprocessParams>(key: K, val: PostprocessParams[K]) => {
    setDraft((prev) => ({ ...prev, [key]: val }));
  };

  const trackCount = project?.tracks.length ?? 0;

  const beginnerPresets = [
    { ...BEGINNER_PRESETS[0], label: t("drawer.planRec"), desc: t("drawer.planRecDesc") },
    { ...BEGINNER_PRESETS[1], label: t("drawer.planRaw"), desc: t("drawer.planRawDesc") },
    { ...BEGINNER_PRESETS[2], label: t("drawer.planTight"), desc: t("drawer.planTightDesc") },
  ];

  const arrangePresets = [
    { ...ARRANGE_PRESETS[0], label: t("drawer.presetComfort88"), desc: t("drawer.presetComfort88Desc") },
    { ...ARRANGE_PRESETS[1], label: t("drawer.presetGame61"), desc: t("drawer.presetGame61Desc") },
    { ...ARRANGE_PRESETS[2], label: t("drawer.presetMelodyBass"), desc: t("drawer.presetMelodyBassDesc") },
    { ...ARRANGE_PRESETS[3], label: t("drawer.presetBeginner"), desc: t("drawer.presetBeginnerDesc") },
  ];

  const quantizeOptions = [
    { value: "1/4", label: t("drawer.q4") },
    { value: "1/8", label: t("drawer.q8") },
    { value: "1/16", label: t("drawer.q16") },
    { value: "1/32", label: t("drawer.q32") },
    { value: "1/12", label: t("drawer.q12") },
    { value: "1/24", label: t("drawer.q24") },
  ];

  return (
    <aside
      aria-label={t("drawer.title")}
      className={[
        "relative shrink-0 border-l border-line bg-surface flex flex-col min-h-0 overflow-hidden",
        "transition-[width] duration-300 ease-spring",
        open ? "w-[292px]" : "w-8",
      ].join(" ")}
    >
      {/* 收起态竖向弹出按钮 */}
      <div
        className={[
          "absolute inset-0 flex flex-col items-center py-2.5 select-none transition-all duration-200 ease-spring",
          open ? "opacity-0 pointer-events-none translate-x-3" : "opacity-100 translate-x-0",
        ].join(" ")}
      >
        <button
          type="button"
          onClick={onToggleOpen}
          tabIndex={open ? -1 : 0}
          title={t("drawer.title")}
          aria-label={t("drawer.title")}
          className="w-6 py-3 rounded-[7px] border border-line bg-elevated hover:border-primary/60 hover:bg-active text-ink-secondary hover:text-ink-primary flex flex-col items-center gap-2 transition-all duration-150 ease-spring active:scale-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
        >
          <ChevronLeft className="w-3.5 h-3.5 text-primary shrink-0" />
          <SlidersHorizontal className="w-3 h-3 shrink-0" />
          <span
            className="text-[11px] font-medium tracking-wider"
            style={{ writingMode: "vertical-rl" }}
          >
            {t("drawer.collapsedLabel")}
          </span>
        </button>
      </div>

      {/* 展开态内容层 */}
      <div
        aria-hidden={!open}
        className={[
          "w-[292px] flex-1 flex flex-col min-h-0 transition-all duration-300 ease-spring",
          open ? "opacity-100 translate-x-0" : "opacity-0 translate-x-4 pointer-events-none",
        ].join(" ")}
      >
        <div className="h-9 px-3 border-b border-line flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <SlidersHorizontal className="w-3.5 h-3.5 text-primary shrink-0" />
            <h3 className="text-[13px] font-semibold text-ink-primary truncate">{t("drawer.title")}</h3>
          </div>
          <button
            type="button"
            onClick={onToggleOpen}
            tabIndex={open ? 0 : -1}
            title={t("drawer.collapseBtn")}
            className="h-6 px-1.5 rounded-[6px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary hover:border-line-strong flex items-center gap-0.5 text-[11px] transition-colors shrink-0"
          >
            <span>{t("drawer.collapseBtn")}</span>
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* 紧凑 3 页签 */}
        <div className="px-3 pt-2 pb-1.5 border-b border-line/70 grid grid-cols-3 gap-1 shrink-0">
          {(
            [
              ["cleanup", t("drawer.tabClean")],
              ["arrange", t("drawer.tabArrange")],
              ["export", t("drawer.tabExport")],
            ] as const
          ).map(([k, label]) => (
            <button
              key={k}
              type="button"
              onClick={() => setTab(k)}
              className={[
                "h-6 rounded-[6px] text-[11px] font-medium transition-colors truncate px-1",
                tab === k
                  ? "bg-primary text-canvas font-semibold"
                  : "bg-canvas border border-line text-ink-secondary hover:text-ink-primary",
              ].join(" ")}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex-1 overflow-y-auto p-3 space-y-4">
          {hasManualEdits && (
            <div className="rounded-[8px] border border-status-warning/45 bg-status-warning/10 p-2.5 flex items-center justify-between gap-2 text-[11px]">
              <div className="min-w-0">
                <div className="font-semibold text-status-warning truncate">{t("drawer.manualWarnTitle")}</div>
                <div className="text-[10px] text-ink-secondary truncate">{t("drawer.manualWarnDesc")}</div>
              </div>
              {onResetManualEdits && (
                <Button
                  size="sm"
                  variant="outline"
                  disabled={applying}
                  onClick={onResetManualEdits}
                  title={t("drawer.resetManual")}
                  className="shrink-0"
                >
                  {t("drawer.manualResetBtn")}
                </Button>
              )}
            </div>
          )}

          {tab === "cleanup" && (
            <>
              <section className="space-y-2">
                <div className="rounded-[10px] border border-primary/35 bg-canvas p-2.5 space-y-2">
                  <div className="flex items-center justify-between text-[11px] gap-1">
                    <span className="font-semibold text-primary inline-flex items-center gap-1 truncate">
                      <Sparkles className="w-3.5 h-3.5 shrink-0" />
                      {t("advisor.cardTitle")}
                    </span>
                    {!isMidiOnlySong && recommendation?.scene && (
                      <Badge tone="neutral" className="text-[10px] shrink-0">
                        {t(`advisor.scene.${recommendation.scene}` as MessageKey)}
                      </Badge>
                    )}
                  </div>
                  {isMidiOnlySong ? (
                    <div className="text-[10px] text-ink-secondary leading-snug">
                      {t("sidebar.midiImportedDesc")}
                    </div>
                  ) : recommendationLoading ? (
                    <div className="text-[11px] text-ink-secondary py-1">{t("advisor.analyzing")}</div>
                  ) : recommendation && recommendation.hardware_match && recommendation.best_quality ? (
                    <div className="space-y-2">
                      {recommendation.reason_code && (
                        <div className="text-[10px] text-ink-secondary leading-snug">
                          {t(`advisor.reason.${recommendation.reason_code}` as MessageKey)}
                        </div>
                      )}
                      {systemInfo?.gpu?.summary && (
                        <div className="text-[10px] text-ink-disabled truncate" title={systemInfo.gpu.summary}>
                          {systemInfo.gpu.summary}
                        </div>
                      )}
                      <div className="space-y-1.5">
                        <button
                          type="button"
                          onClick={() =>
                            recommendation.hardware_match &&
                            onApplyRecommendationPlan?.(recommendation.hardware_match, "hardware_match")
                          }
                          className="w-full rounded-[7px] border border-primary/45 bg-primary/12 hover:bg-primary/20 px-2.5 py-1.5 text-left transition-colors space-y-0.5"
                        >
                          <div className="flex items-center justify-between gap-1 text-[11px]">
                            <span className="font-semibold text-primary truncate">
                              {t("advisor.btnHardwareMatch")}
                            </span>
                            <span className="text-[9px] px-1 py-px rounded bg-primary/15 text-primary shrink-0">
                              {recommendation.hardware_match.missing_models.length > 0
                                ? t("advisor.missingBadge", {
                                    count: recommendation.hardware_match.missing_models.length,
                                  })
                                : t("advisor.readyBadge")}
                            </span>
                          </div>
                          <div className="text-[10px] text-ink-primary truncate">
                            {recommendation.hardware_match.workflow_mode === "direct_orig"
                              ? t("sidebar.modeDirectOrig")
                              : localizeModelTitle(
                                  recommendation.hardware_match.sep_model,
                                  recommendation.hardware_match.sep_model,
                                  locale
                                )}{" "}
                            →{" "}
                            {localizeModelTitle(
                              recommendation.hardware_match.transcribe_engine,
                              recommendation.hardware_match.transcribe_engine,
                              locale
                            )}
                          </div>
                          {recommendation.hardware_match.eta && (
                            <div className="text-[9px] font-mono text-ink-secondary tabular-nums">
                              {t("sidebar.etaLine", {
                                eta: formatEtaRange(
                                  recommendation.hardware_match.eta.min_sec,
                                  recommendation.hardware_match.eta.max_sec,
                                  locale
                                ),
                              })}
                            </div>
                          )}
                        </button>

                        <button
                          type="button"
                          onClick={() =>
                            recommendation.best_quality &&
                            onApplyRecommendationPlan?.(recommendation.best_quality, "best_quality")
                          }
                          className="w-full rounded-[7px] border border-line bg-elevated/60 hover:border-line-strong hover:bg-elevated px-2.5 py-1.5 text-left transition-colors space-y-0.5"
                        >
                          <div className="flex items-center justify-between gap-1 text-[11px]">
                            <span className="font-semibold text-ink-primary truncate">
                              {t("advisor.btnBestQuality")}
                            </span>
                            <span
                              className={[
                                "text-[9px] px-1 py-px rounded shrink-0",
                                recommendation.best_quality.missing_models.length > 0
                                  ? "bg-status-warning/15 text-status-warning"
                                  : recommendation.best_quality.is_overloaded
                                    ? "bg-status-warning/15 text-status-warning"
                                    : "bg-status-success/15 text-status-success",
                              ].join(" ")}
                            >
                              {recommendation.best_quality.missing_models.length > 0
                                ? t("advisor.missingBadge", {
                                    count: recommendation.best_quality.missing_models.length,
                                  })
                                : recommendation.best_quality.is_overloaded
                                  ? t("advisor.overloadBadge")
                                  : t("advisor.readyBadge")}
                            </span>
                          </div>
                          <div className="text-[10px] text-ink-secondary truncate">
                            {recommendation.best_quality.workflow_mode === "direct_orig"
                              ? t("sidebar.modeDirectOrig")
                              : localizeModelTitle(
                                  recommendation.best_quality.sep_model,
                                  recommendation.best_quality.sep_model,
                                  locale
                                )}{" "}
                            →{" "}
                            {localizeModelTitle(
                              recommendation.best_quality.transcribe_engine,
                              recommendation.best_quality.transcribe_engine,
                              locale
                            )}
                          </div>
                          {recommendation.best_quality.eta && (
                            <div className="text-[9px] font-mono text-ink-secondary tabular-nums">
                              {t("sidebar.etaLine", {
                                eta: formatEtaRange(
                                  recommendation.best_quality.eta.min_sec,
                                  recommendation.best_quality.eta.max_sec,
                                  locale
                                ),
                              })}
                            </div>
                          )}
                        </button>
                      </div>
                      <div className="text-[9px] text-ink-disabled leading-snug">
                        {t("advisor.manualFreedomTip")}
                      </div>
                    </div>
                  ) : (
                    <div className="text-[10px] text-ink-disabled leading-snug">
                      {t("advisor.manualFreedomTip")}
                    </div>
                  )}
                </div>
              </section>

              <section className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold text-ink-secondary flex items-center gap-1">
                    <Sparkles className="w-3 h-3 text-primary" /> {t("drawer.quickPlans")}
                  </span>
                  <button
                    type="button"
                    onClick={() => setDraft(DEFAULT_POSTPROCESS_PARAMS)}
                    className="text-[11px] text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 transition-colors"
                  >
                    <RotateCcw className="w-3 h-3" /> {t("common.reset")}
                  </button>
                </div>

                <div className="grid grid-cols-3 gap-1.5">
                  {beginnerPresets.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => setDraft((prev) => ({ ...prev, ...preset.patch }))}
                      title={preset.desc}
                      className="rounded-[7px] border border-line bg-canvas hover:bg-elevated hover:border-line-strong px-2 py-1.5 text-left transition-colors"
                    >
                      <div className="text-[11px] font-semibold text-ink-primary truncate">{preset.label}</div>
                      <div className="text-[10px] text-ink-disabled leading-tight line-clamp-2">{preset.desc}</div>
                    </button>
                  ))}
                </div>
              </section>

              <section className="space-y-2">
                <span className="text-[11px] font-semibold text-ink-secondary">
                  {t("drawer.tabClean")}
                </span>

                <div className="rounded-[10px] border border-line bg-canvas p-3 space-y-3">
                  <Switch
                    label={t("drawer.cleanShort")}
                    description={t("drawer.cleanShortDesc")}
                    checked={draft.remove_short}
                    onChange={(v) => update("remove_short", v)}
                  />

                  <Switch
                    label={t("drawer.cleanMerge")}
                    description={t("drawer.cleanMergeDesc")}
                    checked={draft.merge_overlaps}
                    onChange={(v) => update("merge_overlaps", v)}
                  />

                  <Switch
                    label={t("drawer.cleanVel")}
                    description={t("drawer.cleanVelDesc")}
                    checked={draft.normalize_velocity}
                    onChange={(v) => update("normalize_velocity", v)}
                  />

                  <Switch
                    label={t("drawer.cleanQuant")}
                    description={t("drawer.cleanQuantDesc")}
                    checked={draft.quantize}
                    onChange={(v) => update("quantize", v)}
                  />
                  {draft.quantize && (
                    <div className="flex items-center justify-between gap-2 pl-2 border-l-2 border-primary/40 text-[12px] text-ink-secondary">
                      <span className="truncate">{t("drawer.quantGrid")}</span>
                      <Select
                        value={normalizeQuantizeGrid(draft.quantize_grid)}
                        options={quantizeOptions}
                        onChange={(v) => update("quantize_grid", v)}
                        ariaLabel={t("drawer.quantGrid")}
                        className="w-40"
                      />
                    </div>
                  )}

                  <Switch
                    label={t("drawer.cleanGhost")}
                    description={t("drawer.cleanGhostDesc")}
                    checked={draft.prune_ghost_tracks}
                    onChange={(v) => update("prune_ghost_tracks", v)}
                  />

                  <div className="pt-1 border-t border-line/70">
                    <button
                      type="button"
                      onClick={() => setShowFineTune((v) => !v)}
                      className="w-full flex items-center justify-between text-[11px] text-ink-secondary hover:text-ink-primary py-1"
                    >
                      <span className="truncate">{t("drawer.advTweak")}</span>
                      <ChevronDown
                        className={[
                          "w-3.5 h-3.5 shrink-0 transition-transform duration-150",
                          showFineTune ? "rotate-180" : "",
                        ].join(" ")}
                      />
                    </button>

                    <div className="ojo-collapse" data-open={showFineTune ? "true" : "false"}>
                      <div className="ojo-collapse-inner">
                        <div className="pt-2 space-y-2.5 text-[11px] text-ink-secondary">
                          {draft.remove_short && (
                            <div className="flex items-center justify-between gap-2">
                              <span>{t("drawer.ftShortDur")}</span>
                              <NumericInput
                                step={0.005}
                                min={0.005}
                                max={0.5}
                                value={draft.min_note_duration}
                                onChangeValue={(v) => update("min_note_duration", v)}
                                className="w-16 h-6 rounded-[6px] border border-line bg-surface px-2 text-right font-mono tabular-nums text-ink-primary focus:outline-none focus:ring-1 focus:ring-primary"
                              />
                            </div>
                          )}

                          {draft.merge_overlaps && (
                            <div className="flex items-center justify-between gap-2">
                              <span>{t("drawer.ftMergeGap")}</span>
                              <NumericInput
                                step={0.01}
                                min={0}
                                max={0.2}
                                value={draft.merge_gap}
                                onChangeValue={(v) => update("merge_gap", v)}
                                className="w-16 h-6 rounded-[6px] border border-line bg-surface px-2 text-right font-mono tabular-nums text-ink-primary focus:outline-none focus:ring-1 focus:ring-primary"
                              />
                            </div>
                          )}

                          {draft.normalize_velocity && (
                            <div className="grid grid-cols-2 gap-2">
                              <label className="flex flex-col gap-1">
                                <span>{t("drawer.ftVelTarget")}</span>
                                <NumericInput
                                  min={20}
                                  max={127}
                                  value={draft.target_velocity}
                                  onChangeValue={(v) => update("target_velocity", v)}
                                  className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                                />
                              </label>
                              <label className="flex flex-col gap-1">
                                <span>{t("drawer.ftVelFloor")}</span>
                                <NumericInput
                                  min={1}
                                  max={100}
                                  value={draft.velocity_floor}
                                  onChangeValue={(v) => update("velocity_floor", v)}
                                  className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                                />
                              </label>
                            </div>
                          )}

                          <div className="grid grid-cols-2 gap-2">
                            <label className="flex flex-col gap-1">
                              <span>{t("drawer.ftMinPitch")}</span>
                              <NumericInput
                                min={0}
                                max={127}
                                value={draft.min_pitch}
                                onChangeValue={(v) => update("min_pitch", v)}
                                className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                              />
                            </label>
                            <label className="flex flex-col gap-1">
                              <span>{t("drawer.ftMaxPitch")}</span>
                              <NumericInput
                                min={0}
                                max={127}
                                value={draft.max_pitch}
                                onChangeValue={(v) => update("max_pitch", v)}
                                className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                              />
                            </label>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>

                  <Button
                    variant="primary"
                    size="sm"
                    className="w-full"
                    disabled={!project}
                    feedback={applying ? "loading" : "idle"}
                    onClick={() => {
                      if (hasManualEdits) {
                        setConflictConfirmOpen(true);
                      } else {
                        onApply(draft, "raw");
                      }
                    }}
                  >
                    {t("drawer.applyClean")}
                  </Button>

                  {conflictConfirmOpen && (
                    <div className="rounded-[8px] border border-status-warning/50 bg-elevated p-2.5 space-y-2 text-[11px]">
                      <div className="font-semibold text-status-warning">
                        {t("drawer.conflictTitle")}
                      </div>
                      <div className="flex flex-col gap-1.5">
                        <Button
                          size="sm"
                          variant="primary"
                          disabled={applying}
                          onClick={() => {
                            setConflictConfirmOpen(false);
                            onApply(draft, "edited");
                          }}
                        >
                          {t("drawer.conflictKeep")}
                        </Button>
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={applying}
                          onClick={() => {
                            setConflictConfirmOpen(false);
                            onApply(draft, "raw");
                          }}
                        >
                          {t("drawer.conflictRaw")}
                        </Button>
                        <button
                          type="button"
                          onClick={() => setConflictConfirmOpen(false)}
                          className="text-[11px] text-ink-secondary hover:text-ink-primary py-0.5 text-center"
                        >
                          {t("common.cancel")}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </section>
            </>
          )}

          {tab === "arrange" && (
            <section className="space-y-3">
              <div className="text-[11px] text-ink-secondary leading-relaxed flex items-start gap-1.5">
                <Gamepad2 className="w-4 h-4 text-primary shrink-0 mt-0.5" />
                <span>{t("drawer.arrangeDesc")}</span>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                {arrangePresets.map((p) => {
                  const active = arrangeDraft.preset === p.id;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setArrangeDraft({ ...p.params })}
                      title={p.desc}
                      className={[
                        "rounded-[7px] border px-2 py-1.5 text-left transition-colors",
                        active
                          ? "border-primary bg-primary/15 text-ink-primary"
                          : "border-line bg-canvas text-ink-secondary hover:bg-elevated",
                      ].join(" ")}
                    >
                      <div className="text-[11px] font-semibold truncate">{p.label}</div>
                      <div className="text-[10px] text-ink-disabled leading-snug line-clamp-2">{p.desc}</div>
                    </button>
                  );
                })}
              </div>

              <div className="rounded-[10px] border border-line bg-canvas p-3 space-y-2.5 text-[11px] text-ink-secondary">
                <div className="grid grid-cols-2 gap-2">
                  <label className="flex flex-col gap-1">
                    <span>{t("drawer.arrMinPitch")}</span>
                    <NumericInput
                      min={21}
                      max={84}
                      value={arrangeDraft.min_pitch ?? 21}
                      onChangeValue={(v) => setArrangeDraft((prev) => ({ ...prev, min_pitch: v }))}
                      className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                    />
                  </label>
                  <label className="flex flex-col gap-1">
                    <span>{t("drawer.arrMaxPitch")}</span>
                    <NumericInput
                      min={48}
                      max={108}
                      value={arrangeDraft.max_pitch ?? 108}
                      onChangeValue={(v) => setArrangeDraft((prev) => ({ ...prev, max_pitch: v }))}
                      className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <label className="flex flex-col gap-1">
                    <span>{t("drawer.arrMaxSpan")}</span>
                    <NumericInput
                      min={7}
                      max={19}
                      value={arrangeDraft.max_hand_span ?? 12}
                      onChangeValue={(v) => setArrangeDraft((prev) => ({ ...prev, max_hand_span: v }))}
                      className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                    />
                  </label>
                  <label className="flex flex-col gap-1">
                    <span>{t("drawer.arrMaxPoly")}</span>
                    <NumericInput
                      min={1}
                      max={6}
                      value={arrangeDraft.max_polyphony_per_hand ?? 4}
                      onChangeValue={(v) =>
                        setArrangeDraft((prev) => ({ ...prev, max_polyphony_per_hand: v }))
                      }
                      className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                    />
                  </label>
                </div>

                <Switch
                  label={t("drawer.arrSkeleton")}
                  description={t("drawer.arrSkeletonDesc")}
                  checked={Boolean(arrangeDraft.keep_melody_bass_skeleton)}
                  onChange={(v) =>
                    setArrangeDraft((prev) => ({ ...prev, keep_melody_bass_skeleton: v }))
                  }
                />

                <Switch
                  label={t("drawer.arrPedal")}
                  description={t("drawer.arrPedalDesc")}
                  checked={arrangeDraft.preserve_pedal !== false}
                  onChange={(v) => setArrangeDraft((prev) => ({ ...prev, preserve_pedal: v }))}
                />
              </div>

              <div className="grid grid-cols-2 gap-2">
                {onPreviewArrange && (
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={!project || arrangeBusy}
                    onClick={() => onPreviewArrange(arrangeDraft)}
                  >
                    {arrangeBusy ? t("drawer.arrComputing") : t("drawer.previewArrange")}
                  </Button>
                )}
                {onExportArrange && (
                  <Button
                    size="sm"
                    variant="primary"
                    disabled={!project || arrangeBusy}
                    icon={<Download className="w-3.5 h-3.5" />}
                    onClick={() => onExportArrange(arrangeDraft)}
                  >
                    {t("drawer.exportArrangeMid")}
                  </Button>
                )}
              </div>

              {arrangePreviewStats && (
                <div className="rounded-[10px] border border-primary/40 bg-canvas p-2.5 space-y-1.5 text-[11px]">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-primary">{t("drawer.arrStatsTitle")}</span>
                    {onClearArrangePreview && (
                      <button
                        type="button"
                        onClick={onClearArrangePreview}
                        className="text-[10px] text-ink-secondary hover:text-ink-primary underline"
                      >
                        {t("roll.exitPreview")}
                      </button>
                    )}
                  </div>
                  <div className="grid grid-cols-2 gap-x-2 gap-y-1 font-mono tabular-nums text-[10px] text-ink-secondary">
                    <span>{t("drawer.arrOrigN", { n: arrangePreviewStats.original_notes })}</span>
                    <span>{t("drawer.arrAfterN", { n: arrangePreviewStats.arranged_notes })}</span>
                    <span>{t("drawer.arrFoldN", { n: arrangePreviewStats.range_folded_count })}</span>
                    <span>{t("drawer.arrSpanN", { n: arrangePreviewStats.span_fixed_count })}</span>
                    <span>
                      {t("drawer.arrOutRange", {
                        a: arrangePreviewStats.out_of_range_before,
                        b: arrangePreviewStats.out_of_range_after,
                      })}
                    </span>
                    <span>
                      {t("drawer.arrMaxSpanStat", {
                        a: arrangePreviewStats.max_span_before,
                        b: arrangePreviewStats.max_span_after,
                      })}
                    </span>
                  </div>
                </div>
              )}
            </section>
          )}

          {tab === "export" && (
            <>
              <section className="space-y-2">
                <span className="text-[11px] font-semibold text-ink-secondary">
                  {t("drawer.exportMidiTitle")}
                </span>
                {project ? (
                  <div className="rounded-[10px] border border-line bg-canvas p-2.5 space-y-2">
                    <div className="space-y-1">
                      {project.tracks.map((tr, i) => (
                        <div
                          key={`${tr.name}-${i}`}
                          className="flex items-center justify-between text-[12px] text-ink-primary gap-2 min-w-0"
                        >
                          <span className="inline-flex items-center gap-1.5 truncate min-w-0">
                            <span className="h-1.5 w-1.5 rounded-full bg-primary shrink-0" />
                            <span className="truncate">{tr.name}</span>
                          </span>
                          <Badge tone="neutral" className="font-mono text-[10px] shrink-0">
                            {t("drawer.expNotesPedal", {
                              notes: tr.notes.length,
                              cc: (tr.control_changes ?? []).length,
                            })}
                          </Badge>
                        </div>
                      ))}
                    </div>
                    {trackCount > 1 ? (
                      <div className="grid grid-cols-2 gap-2 pt-0.5">
                        <Button
                          size="sm"
                          variant="outline"
                          icon={<Download className="w-3.5 h-3.5" />}
                          onClick={() => onExportMidi(false)}
                        >
                          {t("drawer.expMultiTrack")}
                        </Button>
                        <Button
                          size="sm"
                          variant="secondary"
                          icon={<Download className="w-3.5 h-3.5" />}
                          onClick={() => onExportMidi(true)}
                        >
                          {t("drawer.exportMerged")}
                        </Button>
                      </div>
                    ) : (
                      <Button
                        size="sm"
                        variant="primary"
                        className="w-full"
                        icon={<Download className="w-3.5 h-3.5" />}
                        onClick={() => onExportMidi(false)}
                      >
                        {t("drawer.exportMidiBtn")}
                      </Button>
                    )}
                  </div>
                ) : (
                  <div className="rounded-[10px] border border-line bg-canvas p-2.5 text-[12px] text-ink-secondary">
                    {t("drawer.expNoMidi")}
                  </div>
                )}
              </section>

              {onExportMusicXml && (
                <section className="space-y-2">
                  <span className="text-[11px] font-semibold text-ink-secondary">
                    {t("drawer.expSectionHeader")}
                  </span>
                  <div className="rounded-[10px] border border-line bg-canvas p-2.5">
                    <Button
                      size="sm"
                      variant="outline"
                      className="w-full"
                      disabled={!project}
                      icon={<FileText className="w-3.5 h-3.5 text-primary" />}
                      onClick={onExportMusicXml}
                      title={t("drawer.exportXmlTitle")}
                    >
                      {t("drawer.exportXmlBtn")}
                    </Button>
                  </div>
                </section>
              )}

              {stems.length > 0 && (
                <section className="space-y-2">
                  <span className="text-[11px] font-semibold text-ink-secondary">
                    {t("drawer.expStemsHeader")}
                  </span>
                  <div className="rounded-[10px] border border-line bg-canvas p-1.5 space-y-1">
                    {stems.map((st) => {
                      const keyLower = st.key.toLowerCase();
                      const dotColor = STEM_DOT_COLOR[keyLower] ?? "var(--color-stem-other)";
                      const label = localizeStemLabel(st.key, t) || st.name;
                      return (
                        <div
                          key={st.key}
                          className="flex items-center justify-between gap-2 px-2 py-1 rounded-[7px] hover:bg-surface text-[12px] transition-colors"
                        >
                          <span className="inline-flex items-center gap-2 min-w-0">
                            <span
                              className="h-2 w-2 rounded-full shrink-0"
                              style={{ backgroundColor: dotColor }}
                            />
                            <span className="text-ink-primary truncate">{label}</span>
                          </span>
                          <StemExportMenu
                            stemLabel={label}
                            compact={false}
                            buttonText={t("drawer.expFmtBtn")}
                            onSelectFormat={(ext) => onExportStem(st.key, ext)}
                          />
                        </div>
                      );
                    })}
                  </div>
                </section>
              )}
            </>
          )}
        </div>
      </div>
    </aside>
  );
};
