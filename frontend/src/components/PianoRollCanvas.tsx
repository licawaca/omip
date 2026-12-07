import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Crosshair,
  Eye,
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  Pencil,
  MousePointer2,
  ScanLine,
  Undo2,
  Redo2,
  Trash2,
  BarChart2,
  EyeOff,
  FileMusic,
  Copy,
  Layers,
  Volume2,
  Square,
  Sparkles,
  Wand2,
  X,
  HelpCircle,
} from "lucide-react";
import { Select } from "./ui";
import type {
  HotspotCluster,
  MidiControlChange,
  MidiNote,
  MidiProject,
  ModelInfo,
  MuScriptorGgufStatus,
  MuScriptorStatus,
  PitchRadarResponse,
  RegionRepairMark,
  SuspectNoteItem,
  SystemInfo,
  TranscriberOption,
} from "../types/api";
import {
  makeNoteKey,
  snapTimeSec,
  type RollToolMode,
  type SnapGridOption,
} from "../hooks/useMidiEditor";
import { previewMidiNote } from "../utils/notePreviewSynth";
import { getModelTier } from "../constants/modelColors";
import { estimateRegionEta, formatEtaRange } from "../utils/etaEstimator";
import { recommendRepairModels } from "../utils/repairAdvisor";
import { useI18n, localizeModelTitle } from "../i18n";

export interface PianoRollCanvasProps {
  songId?: string | null;
  project: MidiProject | null;
  engine?: string | null;
  duration: number;
  currentTime: number;
  viewStart: number;
  viewDuration: number;
  followPlayhead?: boolean;
  onToggleFollowPlayhead?: () => void;
  onManualPan?: () => void;
  onChangeView: (start: number, dur: number) => void;
  onSeek: (timeSec: number) => void;
  onScrubStart?: () => void;
  onScrubEnd?: (timeSec: number) => void;
  onScrubbingChange?: (scrubbing: boolean) => void;

  // 雷达、轻量纠错与局部重扒
  radar?: PitchRadarResponse | null;
  toolMode?: RollToolMode;
  onChangeToolMode?: (mode: RollToolMode) => void;
  snapGrid?: SnapGridOption;
  onChangeSnapGrid?: (grid: SnapGridOption) => void;
  selectedKeys?: Set<string>;
  onChangeSelectedKeys?: (keys: Set<string>) => void;
  canUndo?: boolean;
  canRedo?: boolean;
  onUndo?: () => void;
  onRedo?: () => void;
  savingEdits?: boolean;
  hasManualEdits?: boolean;
  onDeleteSelected?: () => void;
  onAddNote?: (startSec: number, pitch: number, durSec?: number, trackIdx?: number) => void;
  onDuplicateSelected?: (deltaTimeSec?: number, deltaPitch?: number) => void;
  onSelectAll?: () => void;
  onClearSelection?: () => void;
  onNudgeSelected?: (deltaPitch: number, deltaTimeSec: number) => void;
  onCommitDragProject?: (
    updater: (draft: MidiProject, selectedRefs: Set<MidiNote>) => Set<MidiNote> | void,
    snapshotBefore: MidiProject
  ) => void;
  transcribers?: TranscriberOption[];
  defaultRegionEngine?: string;
  regionBusy?: boolean;
  isMidiOnly?: boolean;
  onTranscribeRegion?: (startSec: number, endSec: number, engine: string) => void;
  systemInfo?: SystemInfo | null;
  models?: ModelInfo[];
  muscriptorStatus?: MuScriptorStatus | null;
  ggufStatus?: MuScriptorGgufStatus | null;
  onOpenModelsPage?: (focusModelKey?: string) => void;
  repairMarks?: RegionRepairMark[];
  highlightRepairedNotes?: boolean;
  onRollbackRepairMark?: (markId: string) => void;
  auditioningRegion?: boolean;
  onAuditionRegion?: (startSec: number, endSec: number) => void;
  onStopAuditionRegion?: () => void;
  loopA?: number | null;
  loopB?: number | null;
  onSwitchToWaterfall?: () => void;
  onSwitchToScore?: () => void;
  onReplaceTrackCc64?: (trackIdx: number, events: MidiControlChange[], snapshotBefore?: MidiProject) => void;
  onTransposeTrack?: (trackIdx: number, semitones: number) => void;
  onMergeTracksToPiano?: () => void;
  isArrangedPreview?: boolean;
  onExitArrangePreview?: () => void;
  streamPreview?: {
    cursorSec: number;
    totalNotes: number;
    backend?: string;
    onPauseStream?: () => void;
  } | null;
}

interface RenderNoteEntry {
  trackIdx: number;
  noteIdx: number;
  key: string;
  note: MidiNote;
}

type DragActionState =
  | {
      kind: "move" | "resize_right" | "resize_left";
      snapshot: MidiProject;
      anchorStartSec: number;
      anchorPitch: number;
      targetKey: string;
      movingKeys: Set<string>;
      lastPreviewPitch: number;
      currentDeltaTime: number;
      currentDeltaPitch: number;
      currentDeltaDur: number;
      duplicate?: boolean;
      moved: boolean;
    }
  | {
      kind: "marquee";
      startTimeSec: number;
      startPitch: number;
      curTimeSec: number;
      curPitch: number;
      additive: boolean;
    }
  | {
      kind: "region";
      startTimeSec: number;
      curTimeSec: number;
    }
  | {
      kind: "region_resize_left" | "region_resize_right";
      startTimeSec: number;
      endTimeSec: number;
      curTimeSec: number;
    };

const DEFAULT_MIN_PITCH = 21; // A0
const DEFAULT_MAX_PITCH = 108; // C8
const ROW_HEIGHT = 11;
const RULER_H = 26;
const TOP_PAD = RULER_H + 6;
const PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

function pitchName(pitch: number): string {
  const octave = Math.floor(pitch / 12) - 1;
  return `${PITCH_NAMES[pitch % 12]}${octave}`;
}

export const PianoRollCanvas: React.FC<PianoRollCanvasProps> = ({
  songId = null,
  project,
  engine,
  duration,
  currentTime,
  viewStart,
  viewDuration,
  followPlayhead = true,
  onToggleFollowPlayhead,
  onManualPan,
  onChangeView,
  onSeek,
  onScrubStart,
  onScrubEnd,
  onScrubbingChange,

  radar = null,
  toolMode = "view",
  onChangeToolMode,
  snapGrid = "1/16",
  onChangeSnapGrid,
  selectedKeys,
  onChangeSelectedKeys,
  canUndo = false,
  canRedo = false,
  onUndo,
  onRedo,
  savingEdits = false,
  hasManualEdits = false,
  onDeleteSelected,
  onAddNote,
  onDuplicateSelected,
  onSelectAll,
  onClearSelection,
  onNudgeSelected,
  onCommitDragProject,
  transcribers = [],
  defaultRegionEngine = "ensemble_pro",
  regionBusy = false,
  isMidiOnly = false,
  onTranscribeRegion,
  systemInfo = null,
  models = [],
  muscriptorStatus = null,
  ggufStatus = null,
  onOpenModelsPage,
  repairMarks = [],
  highlightRepairedNotes = false,
  onRollbackRepairMark,
  auditioningRegion = false,
  onAuditionRegion,
  onStopAuditionRegion,
  loopA = null,
  loopB = null,
  onSwitchToWaterfall,
  onSwitchToScore,
  onReplaceTrackCc64,
  onTransposeTrack,
  onMergeTracksToPiano,
  isArrangedPreview = false,
  onExitArrangePreview,
  streamPreview = null,
}) => {
  const { t, locale } = useI18n();
  const rollContainerRef = useRef<HTMLDivElement>(null);
  const rollCanvasRef = useRef<HTMLCanvasElement>(null);
  const pedalContainerRef = useRef<HTMLDivElement>(null);
  const pedalCanvasRef = useRef<HTMLCanvasElement>(null);

  const [showRadar, setShowRadar] = useState(true);
  const [hoverEdgeCursor, setHoverEdgeCursor] = useState<"default" | "ew-resize">("default");
  const [hoveredRepairMarkId, setHoveredRepairMarkId] = useState<string | null>(null);
  const [openRepairMarkId, setOpenRepairMarkId] = useState<string | null>(null);
  const [canvasSize, setCanvasSize] = useState<{ w: number; h: number }>({ w: 720, h: 420 });
  const [hiddenTracks, setHiddenTracks] = useState<Set<number>>(() => new Set());
  const [soloTrack, setSoloTrack] = useState<number | null>(null);
  const [activeTrackIdx, setActiveTrackIdx] = useState(0);
  const [paramLaneMode, setParamLaneMode] = useState<"cc64" | "velocity">("velocity");
  const [velDraftMap, setVelDraftMap] = useState<Map<string, number> | null>(null);
  const velDragRef = useRef<{ snapshot: MidiProject; edits: Map<string, number> } | null>(null);
  const ccDragRef = useRef<{ snapshot: MidiProject; mode: "move" | "draw"; idx: number; lastVal: number } | null>(null);
  const ccDraftRef = useRef<MidiControlChange[] | null>(null);
  const [ccDraftEvents, setCcDraftEvents] = useState<MidiControlChange[] | null>(null);
  const setCcDraftSynced = (next: MidiControlChange[] | null) => {
    ccDraftRef.current = next;
    setCcDraftEvents(next);
  };
  const [clusterCursor, setClusterCursor] = useState(-1);
  const [regionSelection, setRegionSelection] = useState<{ start: number; end: number } | null>(null);

  useEffect(() => {
    if (toolMode !== "region") {
      setRegionSelection(null);
      onStopAuditionRegion?.();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [toolMode]);

  useEffect(() => {
    setOpenRepairMarkId(null);
    setHoveredRepairMarkId(null);
    setRegionSelection(null);
  }, [songId]);

  useEffect(() => {
    if (openRepairMarkId && !repairMarks.some((m) => m.id === openRepairMarkId)) {
      setOpenRepairMarkId(null);
    }
    if (hoveredRepairMarkId && !repairMarks.some((m) => m.id === hoveredRepairMarkId)) {
      setHoveredRepairMarkId(null);
    }
  }, [repairMarks, openRepairMarkId, hoveredRepairMarkId]);
  const hardwareTierStr =
    typeof systemInfo?.gpu?.tier === "string"
      ? systemInfo.gpu.tier
      : typeof systemInfo?.gpu?.tier?.tier === "string"
        ? systemInfo.gpu.tier.tier
        : "cpu";
  const repairAdvice = useMemo(
    () =>
      recommendRepairModels({
        currentEngine: engine,
        models,
        muscriptorStatus,
        ggufStatus,
        hardwareTier: systemInfo?.gpu?.available ? hardwareTierStr : "cpu",
        vulkanAvailable: Boolean(systemInfo?.gpu?.vulkan_available),
        locale,
      }),
    [engine, models, muscriptorStatus, ggufStatus, systemInfo, hardwareTierStr, locale]
  );
  const [regionEngine, setRegionEngine] = useState(
    () => repairAdvice.defaultEngine || defaultRegionEngine
  );
  const [dragPreviewTick, setDragPreviewTick] = useState(0);
  const [showMoreTools, setShowMoreTools] = useState(false);
  const moreToolsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!showMoreTools) return;
    const onDocDown = (ev: MouseEvent) => {
      if (moreToolsRef.current && !moreToolsRef.current.contains(ev.target as Node)) {
        setShowMoreTools(false);
      }
    };
    window.addEventListener("mousedown", onDocDown);
    return () => window.removeEventListener("mousedown", onDocDown);
  }, [showMoreTools]);

  const [hoveredNote, setHoveredNote] = useState<{
    note: MidiNote;
    suspect?: SuspectNoteItem;
    isRepaired?: boolean;
    trackColor?: string;
    trackName?: string;
    x: number;
    y: number;
  } | null>(null);
  const [hoveredMissed, setHoveredMissed] = useState<{
    region: NonNullable<PitchRadarResponse["missed_regions"]>[number];
    x: number;
    y: number;
  } | null>(null);
  const [showColorLegend, setShowColorLegend] = useState(false);
  const [scrubbing, setScrubbing] = useState(false);
  const scrubbingRef = useRef(false);
  const pendingRadarClickRef = useRef<{
    startX: number;
    startY: number;
    clusterStart: number;
    clusterEnd: number;
    pitch: number;
  } | null>(null);
  const pendingRepairBarClickRef = useRef<{
    markId: string;
    startX: number;
    startY: number;
    dragged: boolean;
  } | null>(null);
  const lastScrubTimeRef = useRef(currentTime);
  const [panning, setPanning] = useState(false);
  const [scrollY, setScrollY] = useState(0);
  const scrollYRef = useRef(0);
  scrollYRef.current = scrollY;
  const panStateRef = useRef<{ startX: number; startViewStart: number } | null>(null);
  const rightGestureRef = useRef<{
    startX: number;
    startY: number;
    startViewStart: number;
    hitKey: string | null;
    dragged: boolean;
  } | null>(null);
  const dragActionRef = useRef<DragActionState | null>(null);

  useEffect(() => {
    setRegionEngine(repairAdvice.defaultEngine || defaultRegionEngine || "ensemble_pro");
  }, [repairAdvice.defaultEngine, defaultRegionEngine, songId]);

  const trackCount = project?.tracks.length ?? 0;
  const safeActiveTrackIdx = Math.max(0, Math.min(activeTrackIdx, Math.max(0, trackCount - 1)));
  const activeTrack = project?.tracks[safeActiveTrackIdx] ?? null;
  const safeSoloTrack = soloTrack !== null && soloTrack < trackCount ? soloTrack : null;

  useEffect(() => {
    setClusterCursor(-1);
    setRegionSelection(null);
    dragActionRef.current = null;
    velDragRef.current = null;
    ccDragRef.current = null;
    ccDraftRef.current = null;
    setVelDraftMap(null);
    setCcDraftEvents(null);
    setHiddenTracks(new Set());
    setSoloTrack(null);
    setActiveTrackIdx(0);
  }, [songId]);

  useEffect(() => {
    if (trackCount === 0) return;
    setActiveTrackIdx((prev) => Math.max(0, Math.min(prev, trackCount - 1)));
    setSoloTrack((prev) => (prev !== null && prev >= trackCount ? null : prev));
  }, [trackCount]);

  const isTrackVisible = (trackIdx: number): boolean => {
    if (safeSoloTrack !== null) return safeSoloTrack === trackIdx;
    return !hiddenTracks.has(trackIdx);
  };
  const isMultiTrack = trackCount > 1;

  const effectiveDuration = Math.max(duration, project?.duration ?? 0, 1);

  const { allEntries, cc64Events, activeTrackCc64Events, minPitch, maxPitch, medianPitch } = useMemo(() => {
    if (!project) {
      return {
        allEntries: [] as RenderNoteEntry[],
        cc64Events: [] as { time: number; value: number }[],
        activeTrackCc64Events: [] as { time: number; value: number }[],
        minPitch: DEFAULT_MIN_PITCH,
        maxPitch: DEFAULT_MAX_PITCH,
        medianPitch: 60,
      };
    }
    const entries: RenderNoteEntry[] = [];
    const cc: { time: number; value: number }[] = [];
    const activeCc: { time: number; value: number }[] = [];
    let lo = 127;
    let hi = 0;
    project.tracks.forEach((tr, trackIdx) => {
      tr.notes.forEach((note, noteIdx) => {
        entries.push({
          trackIdx,
          noteIdx,
          key: makeNoteKey(trackIdx, noteIdx),
          note,
        });
        if (note.pitch < lo) lo = note.pitch;
        if (note.pitch > hi) hi = note.pitch;
      });
      for (const c of tr.control_changes ?? []) {
        if (c.number === 64) {
          const item = { time: c.time, value: c.value };
          cc.push(item);
          if (trackIdx === safeActiveTrackIdx) {
            activeCc.push(item);
          }
        }
      }
    });
    cc.sort((a, b) => a.time - b.time);
    activeCc.sort((a, b) => a.time - b.time);
    const effMin = entries.length > 0 ? Math.max(0, Math.min(DEFAULT_MIN_PITCH, lo - 2)) : DEFAULT_MIN_PITCH;
    const effMax = entries.length > 0 ? Math.min(127, Math.max(DEFAULT_MAX_PITCH, hi + 2)) : DEFAULT_MAX_PITCH;
    let med = 60;
    if (entries.length > 0) {
      const sortedPitches = entries.map((e) => e.note.pitch).sort((a, b) => a - b);
      med = sortedPitches[Math.floor(sortedPitches.length / 2)];
    }
    return {
      allEntries: entries,
      cc64Events: cc,
      activeTrackCc64Events: activeCc,
      minPitch: effMin,
      maxPitch: effMax,
      medianPitch: med,
    };
  }, [project, safeActiveTrackIdx]);

  const suspectMap = useMemo(() => {
    const m = new Map<string, SuspectNoteItem>();
    for (const item of radar?.suspect_notes ?? []) {
      m.set(makeNoteKey(item.track_index, item.note_index), item);
    }
    return m;
  }, [radar]);

  const pitchSpan = maxPitch - minPitch + 1;
  const totalVirtualHeight = pitchSpan * ROW_HEIGHT + TOP_PAD + 8;

  const highlightedRepairedKeys = useMemo(() => {
    const out = new Set<string>();
    if (repairMarks.length === 0 || allEntries.length === 0) return out;
    const activeIds = highlightRepairedNotes
      ? new Set(repairMarks.map((m) => m.id))
      : hoveredRepairMarkId || openRepairMarkId
        ? new Set([hoveredRepairMarkId ?? openRepairMarkId ?? ""])
        : new Set<string>();
    if (activeIds.size === 0) return out;
    const activeMarks = repairMarks.filter((m) => activeIds.has(m.id));
    for (const entry of allEntries) {
      for (const m of activeMarks) {
        if (entry.trackIdx !== m.trackIndex) continue;
        if (entry.note.start < m.startSec - 0.02 || entry.note.start > m.endSec + 0.02) continue;
        const matched = m.changedNotes.some(
          (cn) =>
            cn.pitch === entry.note.pitch &&
            Math.abs(cn.start - entry.note.start) <= 0.035 &&
            Math.abs(cn.end - entry.note.end) <= 0.06
        );
        if (matched) {
          out.add(entry.key);
          break;
        }
      }
    }
    return out;
  }, [allEntries, repairMarks, highlightRepairedNotes, hoveredRepairMarkId, openRepairMarkId]);

  const clampScrollY = (y: number, viewH: number) => {
    const maxScroll = Math.max(0, totalVirtualHeight - Math.max(1, viewH));
    return Math.max(0, Math.min(maxScroll, y));
  };

  const centerScrollOnPitch = (pitch: number, viewH: number) => {
    const virtY = TOP_PAD + (maxPitch - pitch + 0.5) * ROW_HEIGHT;
    return clampScrollY(virtY - viewH / 2, viewH);
  };

  const prevProjectIdentityRef = useRef<string | null>(null);
  useEffect(() => {
    const sig = project ? `${project.name}:${project.tracks.length}` : null;
    if (sig !== prevProjectIdentityRef.current) {
      prevProjectIdentityRef.current = sig;
      const h = rollContainerRef.current?.clientHeight || 420;
      setScrollY(centerScrollOnPitch(medianPitch, h));
    }
  }, [project, medianPitch]);

  const viewStateRef = useRef({
    viewStart,
    viewDuration,
    effectiveDuration,
    onChangeView,
    onManualPan,
    onSeek,
    totalVirtualHeight,
    toolMode,
    snapGrid,
    project,
    minPitch,
    maxPitch,
  });
  viewStateRef.current = {
    viewStart,
    viewDuration,
    effectiveDuration,
    onChangeView,
    onManualPan,
    onSeek,
    totalVirtualHeight,
    toolMode,
    snapGrid,
    project,
    minPitch,
    maxPitch,
  };

  // 全模式快捷键：Ctrl+Z/Y 撤销重做在查看/纠错/局部重扒下均可用；其余纠错热键仅在纠错模式生效
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const activeEl = document.activeElement;
      if (
        activeEl &&
        (activeEl.tagName === "INPUT" ||
          activeEl.tagName === "TEXTAREA" ||
          activeEl.tagName === "SELECT" ||
          (activeEl as HTMLElement).isContentEditable)
      ) {
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) onRedo?.();
        else onUndo?.();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        onRedo?.();
        return;
      }
      if (e.key === "Escape" && openRepairMarkId) {
        setOpenRepairMarkId(null);
      }
      if (toolMode !== "edit") return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "a") {
        e.preventDefault();
        onSelectAll?.();
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        onClearSelection?.();
        return;
      }
      if (e.key === "Delete" || e.key === "Backspace") {
        if (selectedKeys && selectedKeys.size > 0) {
          e.preventDefault();
          onDeleteSelected?.();
        }
        return;
      }
      if (selectedKeys && selectedKeys.size > 0 && onNudgeSelected) {
        if (e.key === "ArrowUp") {
          e.preventDefault();
          onNudgeSelected(e.shiftKey ? 12 : 1, 0);
        } else if (e.key === "ArrowDown") {
          e.preventDefault();
          onNudgeSelected(e.shiftKey ? -12 : -1, 0);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          onNudgeSelected(0, e.shiftKey ? -0.05 : -0.02);
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          onNudgeSelected(0, e.shiftKey ? 0.05 : 0.02);
        }
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [
    toolMode,
    selectedKeys,
    onUndo,
    onRedo,
    onDeleteSelected,
    onNudgeSelected,
    onSelectAll,
    onClearSelection,
    openRepairMarkId,
  ]);

  // 鼠标滚轮直接上下滚动音高视窗（Ctrl+滚轮缩放时间轴；Shift+滚轮平移时间）
  useEffect(() => {
    const rollEl = rollContainerRef.current;
    const pedalEl = pedalContainerRef.current;
    const targets = [rollEl, pedalEl].filter((el): el is HTMLDivElement => Boolean(el));
    if (targets.length === 0) return;

    const handleWheelFor = (el: HTMLDivElement) => (e: WheelEvent) => {
      e.preventDefault();
      const {
        viewStart: vs,
        viewDuration: vd,
        effectiveDuration: ed,
        onChangeView: updateView,
        onManualPan: pauseFollow,
        totalVirtualHeight: vHeight,
      } = viewStateRef.current;

      const rect = el.getBoundingClientRect();
      const keyColW = 46;
      const plotW = Math.max(1, rect.width - keyColW);
      const relX = Math.min(1, Math.max(0, (e.clientX - rect.left - keyColW) / plotW));

      if (e.ctrlKey || e.metaKey) {
        const factor = e.deltaY > 0 ? 1.25 : 0.8;
        const nextDur = Math.min(ed, Math.max(4, vd * factor));
        const anchorTime = vs + relX * vd;
        const nextStart = Math.min(Math.max(0, ed - nextDur), Math.max(0, anchorTime - relX * nextDur));
        updateView(nextStart, nextDur);
        return;
      }

      if (e.shiftKey || (Math.abs(e.deltaX) > Math.abs(e.deltaY) && Math.abs(e.deltaX) > 0)) {
        if (vd < ed - 0.15) {
          const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
          const shiftSec = (delta / 360) * vd;
          const nextStart = Math.min(Math.max(0, ed - vd), Math.max(0, vs + shiftSec));
          pauseFollow?.();
          updateView(nextStart, vd);
        }
        return;
      }

      const viewH = rollEl?.clientHeight || rect.height || 420;
      const maxScroll = Math.max(0, vHeight - viewH);
      const stepPx = e.deltaY * 0.72;
      setScrollY((prev) => Math.max(0, Math.min(maxScroll, prev + stepPx)));
    };

    const listeners = targets.map((el) => {
      const fn = handleWheelFor(el);
      el.addEventListener("wheel", fn, { passive: false });
      return { el, fn };
    });
    return () => {
      listeners.forEach(({ el, fn }) => el.removeEventListener("wheel", fn));
    };
  }, []);

  // 绘制钢琴卷帘画布
  useEffect(() => {
    const container = rollContainerRef.current;
    const canvas = rollCanvasRef.current;
    if (!container || !canvas) return;

    const draw = () => {
      const rect = container.getBoundingClientRect();
      const width = Math.max(1, Math.floor(rect.width));
      const height = Math.max(1, Math.floor(rect.height));
      setCanvasSize((prev) => (prev.w === width && prev.h === height ? prev : { w: width, h: height }));
      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.round(width * dpr);
      const targetH = Math.round(height * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const cs = getComputedStyle(document.documentElement);
      const bg = cs.getPropertyValue("--color-bg").trim() || "#161618";
      const surface = cs.getPropertyValue("--color-surface").trim() || "#1f1f22";
      const elevated = cs.getPropertyValue("--color-surface-elevated").trim() || "#28282c";
      const border = cs.getPropertyValue("--color-border").trim() || "#323238";
      const midiColor = cs.getPropertyValue("--color-audio-midi").trim() || "#5b9dff";
      const playheadColor = cs.getPropertyValue("--color-audio-playhead").trim() || "#5b9dff";
      const inkPri = cs.getPropertyValue("--color-text-primary").trim() || "#f4f4f5";
      const inkSec = cs.getPropertyValue("--color-text-secondary").trim() || "#a1a1aa";
      const stemColor = cs.getPropertyValue("--color-audio-stem").trim() || "#2d9d8f";
      const warnColor = cs.getPropertyValue("--color-status-warning").trim() || "#d99b26";
      const errColor = cs.getPropertyValue("--color-status-error").trim() || "#dc4c4c";
      const priColor = cs.getPropertyValue("--color-primary").trim() || "#d97736";

      const keyColW = 46;
      const plotW = Math.max(1, width - keyColW);
      const curScrollY = Math.max(0, Math.min(Math.max(0, totalVirtualHeight - height), scrollYRef.current));

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, width, height);

      // 裁切至顶部 26px 标尺以下、左侧琴键右侧的音符主画布区，严防音符与时间标尺重叠
      ctx.save();
      ctx.beginPath();
      ctx.rect(keyColW, RULER_H, plotW, Math.max(0, height - RULER_H));
      ctx.clip();

      // 黑键音高底纹
      for (let p = minPitch; p <= maxPitch; p++) {
        const y = TOP_PAD + (maxPitch - p) * ROW_HEIGHT - curScrollY;
        if (y + ROW_HEIGHT < RULER_H || y > height) continue;
        const pc = p % 12;
        const isBlack = pc === 1 || pc === 3 || pc === 6 || pc === 8 || pc === 10;
        if (isBlack) {
          ctx.fillStyle = surface;
          ctx.fillRect(keyColW, y, plotW, ROW_HEIGHT);
        }
        if (pc === 0) {
          ctx.strokeStyle = border;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(keyColW, y + ROW_HEIGHT);
          ctx.lineTo(width, y + ROW_HEIGHT);
          ctx.stroke();
        }
      }

      // 时间网格线 + 真实强拍小节线
      if (viewDuration > 0) {
        const secStep = viewDuration <= 15 ? 1 : viewDuration <= 60 ? 5 : 15;
        const firstTick = Math.ceil(viewStart / secStep) * secStep;
        ctx.strokeStyle = border;
        ctx.lineWidth = 0.75;
        for (let t = firstTick; t <= viewStart + viewDuration; t += secStep) {
          const x = keyColW + ((t - viewStart) / viewDuration) * plotW;
          ctx.beginPath();
          ctx.moveTo(x, RULER_H);
          ctx.lineTo(x, height);
          ctx.stroke();
        }
        const downbeats = project?.downbeats ?? [];
        if (downbeats.length > 0) {
          ctx.save();
          ctx.strokeStyle = "rgba(168, 178, 194, 0.25)";
          ctx.lineWidth = 1;
          for (const db of downbeats) {
            if (db < viewStart || db > viewStart + viewDuration) continue;
            const x = keyColW + ((db - viewStart) / viewDuration) * plotW;
            ctx.beginPath();
            ctx.moveTo(x, RULER_H);
            ctx.lineTo(x, height);
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // 悬停/打开局部重扒淡黄色长条时，对应时间区间给出极淡暖黄背景光带
      if (viewDuration > 0 && repairMarks.length > 0) {
        const activeMarkId = hoveredRepairMarkId ?? openRepairMarkId;
        if (activeMarkId) {
          const activeM = repairMarks.find((m) => m.id === activeMarkId);
          if (activeM && activeM.endSec >= viewStart && activeM.startSec <= viewStart + viewDuration) {
            const hx0 = Math.max(keyColW, keyColW + ((activeM.startSec - viewStart) / viewDuration) * plotW);
            const hx1 = Math.min(width, keyColW + ((activeM.endSec - viewStart) / viewDuration) * plotW);
            if (hx1 > hx0) {
              ctx.fillStyle = "rgba(250, 204, 21, 0.08)";
              ctx.fillRect(hx0, RULER_H, hx1 - hx0, Math.max(0, height - RULER_H));
            }
          }
        }
      }

      // A-B 循环区间高亮
      if (viewDuration > 0 && loopA !== null && loopB !== null && loopB > loopA) {
        const ax = keyColW + ((loopA - viewStart) / viewDuration) * plotW;
        const bx = keyColW + ((loopB - viewStart) / viewDuration) * plotW;
        const x0 = Math.max(keyColW, ax);
        const x1 = Math.min(width, bx);
        if (x1 > x0) {
          ctx.save();
          ctx.fillStyle = stemColor;
          ctx.globalAlpha = 0.12;
          ctx.fillRect(x0, RULER_H, x1 - x0, Math.max(0, height - RULER_H));
          ctx.globalAlpha = 0.85;
          ctx.strokeStyle = stemColor;
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 3]);
          if (ax >= keyColW && ax <= width) {
            ctx.beginPath();
            ctx.moveTo(ax, RULER_H);
            ctx.lineTo(ax, height);
            ctx.stroke();
          }
          if (bx >= keyColW && bx <= width) {
            ctx.beginPath();
            ctx.moveTo(bx, RULER_H);
            ctx.lineTo(bx, height);
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // 局部重扒选区高亮（严格仅在 region 模式下绘制，切回查看/纠错立刻消失）
      const activeDrag = dragActionRef.current;
      const activeRegion =
        toolMode !== "region"
          ? null
          : activeDrag?.kind === "region"
            ? {
                start: Math.min(activeDrag.startTimeSec, activeDrag.curTimeSec),
                end: Math.max(activeDrag.startTimeSec, activeDrag.curTimeSec),
              }
            : activeDrag?.kind === "region_resize_left"
              ? {
                  start: Math.max(0, Math.min(activeDrag.curTimeSec, activeDrag.endTimeSec - 0.25)),
                  end: activeDrag.endTimeSec,
                }
              : activeDrag?.kind === "region_resize_right"
                ? {
                    start: activeDrag.startTimeSec,
                    end: Math.min(effectiveDuration, Math.max(activeDrag.curTimeSec, activeDrag.startTimeSec + 0.25)),
                  }
                : regionSelection;
      if (activeRegion && viewDuration > 0 && activeRegion.end > activeRegion.start) {
        const rx0 = Math.max(keyColW, keyColW + ((activeRegion.start - viewStart) / viewDuration) * plotW);
        const rx1 = Math.min(width, keyColW + ((activeRegion.end - viewStart) / viewDuration) * plotW);
        if (rx1 > rx0) {
          ctx.save();
          ctx.fillStyle = priColor;
          ctx.globalAlpha = 0.16;
          ctx.fillRect(rx0, RULER_H, rx1 - rx0, Math.max(0, height - RULER_H));
          ctx.globalAlpha = 0.95;
          ctx.strokeStyle = priColor;
          ctx.lineWidth = 1.75;
          ctx.strokeRect(rx0, RULER_H + 1, rx1 - rx0, Math.max(1, height - RULER_H - 2));
          const handleH = Math.min(34, Math.max(16, (height - RULER_H) * 0.2));
          const handleY = RULER_H + (height - RULER_H - handleH) / 2;
          ctx.fillStyle = priColor;
          ctx.fillRect(rx0 - 2.5, handleY, 5, handleH);
          ctx.fillRect(rx1 - 2.5, handleY, 5, handleH);
          ctx.restore();
        }
      }

      // 雷达：疑似漏音红区标记
      if (showRadar && radar?.missed_regions && viewDuration > 0) {
        const vEnd = viewStart + viewDuration;
        for (const mr of radar.missed_regions) {
          if (mr.end < viewStart || mr.start > vEnd) continue;
          if (mr.pitch < minPitch || mr.pitch > maxPitch) continue;
          const y = TOP_PAD + (maxPitch - mr.pitch) * ROW_HEIGHT - curScrollY;
          if (y + ROW_HEIGHT < RULER_H || y > height) continue;
          const x1 = keyColW + ((Math.max(mr.start, viewStart) - viewStart) / viewDuration) * plotW;
          const x2 = keyColW + ((Math.min(mr.end, vEnd) - viewStart) / viewDuration) * plotW;
          const rw = Math.max(4, x2 - x1);
          const rh = Math.max(3, ROW_HEIGHT - 1.5);
          ctx.save();
          ctx.fillStyle = errColor;
          ctx.globalAlpha = 0.25;
          ctx.fillRect(x1, y + 0.75, rw, rh);
          ctx.globalAlpha = 0.9;
          ctx.strokeStyle = errColor;
          ctx.lineWidth = 1.25;
          ctx.setLineDash([3, 2]);
          ctx.strokeRect(x1, y + 0.75, rw, rh);
          ctx.restore();
        }
      }

      // 音符矩形（含选中高亮、局部重扒黄色高亮、实时拖拽预览与可疑雷达边框）
      if (viewDuration > 0) {
        const vEnd = viewStart + viewDuration;
        const hoveredRef = hoveredNote?.note ?? null;
        const drag = dragActionRef.current;

        for (const entry of allEntries) {
          let nStart = entry.note.start;
          let nEnd = entry.note.end;
          let nPitch = entry.note.pitch;

          if (drag && (drag.kind === "move" || drag.kind === "resize_right" || drag.kind === "resize_left")) {
            if (drag.kind === "move" && !drag.duplicate && drag.movingKeys.has(entry.key)) {
              nStart = Math.max(0, nStart + drag.currentDeltaTime);
              nEnd = Math.max(nStart + 0.02, nEnd + drag.currentDeltaTime);
              nPitch = Math.max(21, Math.min(108, nPitch + drag.currentDeltaPitch));
            } else if (drag.kind === "resize_right" && drag.targetKey === entry.key) {
              nEnd = Math.max(nStart + 0.025, nEnd + drag.currentDeltaDur);
            } else if (drag.kind === "resize_left" && drag.targetKey === entry.key) {
              nStart = Math.max(0, Math.min(nEnd - 0.025, nStart + drag.currentDeltaDur));
            }
          }

          if (nEnd < viewStart || nStart > vEnd) continue;
          if (nPitch < minPitch || nPitch > maxPitch) continue;
          if (!isTrackVisible(entry.trackIdx)) continue;
          const y = TOP_PAD + (maxPitch - nPitch) * ROW_HEIGHT - curScrollY;
          if (y + ROW_HEIGHT < RULER_H || y > height) continue;
          const x1 = keyColW + ((Math.max(nStart, viewStart) - viewStart) / viewDuration) * plotW;
          const x2 = keyColW + ((Math.min(nEnd, vEnd) - viewStart) / viewDuration) * plotW;
          const noteW = Math.max(3, x2 - x1);
          const noteH = Math.max(2, ROW_HEIGHT - 1.5);
          const isSelected = Boolean(selectedKeys?.has(entry.key));
          const isRepairedHighlight = highlightedRepairedKeys.has(entry.key);
          const suspect = showRadar ? suspectMap.get(entry.key) : undefined;

          const velRatio = Math.min(1, Math.max(0.25, entry.note.velocity / 127));
          const trackColorRaw = project?.tracks[entry.trackIdx]?.color;
          const trackColor = trackColorRaw && trackColorRaw !== "#8e8e98" ? trackColorRaw : undefined;
          const noteColor = isSelected
            ? priColor
            : isRepairedHighlight
              ? "#facc15"
              : isMultiTrack && trackColor
                ? trackColor
                : trackColor || midiColor;
          ctx.fillStyle = noteColor;
          ctx.globalAlpha = isSelected || isRepairedHighlight ? 0.96 : 0.42 + velRatio * 0.58;
          ctx.fillRect(x1, y + 0.75, noteW, noteH);

          if (isSelected) {
            ctx.globalAlpha = 1;
            ctx.strokeStyle = inkPri;
            ctx.lineWidth = 1.5;
            ctx.strokeRect(x1, y + 0.75, noteW, noteH);
          } else if (suspect) {
            ctx.globalAlpha = 1;
            ctx.strokeStyle = suspect.severity === "high" ? errColor : warnColor;
            ctx.lineWidth = 1.5;
            ctx.strokeRect(x1, y + 0.75, noteW, noteH);
          } else if (isRepairedHighlight) {
            ctx.globalAlpha = 1;
            ctx.strokeStyle = "#fef08a";
            ctx.lineWidth = 1.1;
            ctx.strokeRect(x1, y + 0.75, noteW, noteH);
          } else if (hoveredRef === entry.note) {
            ctx.globalAlpha = 1;
            ctx.strokeStyle = inkPri;
            ctx.lineWidth = 1.25;
            ctx.strokeRect(x1, y + 0.75, noteW, noteH);
          }
        }
        ctx.globalAlpha = 1;

        // Alt+拖拽复制时的半透明亮框副本预览
        if (drag && drag.kind === "move" && drag.duplicate && drag.moved) {
          for (const entry of allEntries) {
            if (!drag.movingKeys.has(entry.key) || !isTrackVisible(entry.trackIdx)) continue;
            const cStart = Math.max(0, entry.note.start + drag.currentDeltaTime);
            const cDur = Math.max(0.02, entry.note.end - entry.note.start);
            const cEnd = cStart + cDur;
            const cPitch = Math.max(21, Math.min(108, entry.note.pitch + drag.currentDeltaPitch));
            if (cEnd < viewStart || cStart > vEnd || cPitch < minPitch || cPitch > maxPitch) continue;
            const cy = TOP_PAD + (maxPitch - cPitch) * ROW_HEIGHT - curScrollY;
            const cx1 = keyColW + ((Math.max(cStart, viewStart) - viewStart) / viewDuration) * plotW;
            const cx2 = keyColW + ((Math.min(cEnd, vEnd) - viewStart) / viewDuration) * plotW;
            ctx.fillStyle = priColor;
            ctx.globalAlpha = 0.72;
            ctx.fillRect(cx1, cy + 0.75, Math.max(3, cx2 - cx1), Math.max(2, ROW_HEIGHT - 1.5));
            ctx.globalAlpha = 1;
            ctx.strokeStyle = inkPri;
            ctx.lineWidth = 1.5;
            ctx.strokeRect(cx1, cy + 0.75, Math.max(3, cx2 - cx1), Math.max(2, ROW_HEIGHT - 1.5));
          }
        }
      }

      // 修音模式框选虚线框
      if (dragActionRef.current?.kind === "marquee" && viewDuration > 0) {
        const m = dragActionRef.current;
        const t0 = Math.min(m.startTimeSec, m.curTimeSec);
        const t1 = Math.max(m.startTimeSec, m.curTimeSec);
        const pHi = Math.max(m.startPitch, m.curPitch);
        const pLo = Math.min(m.startPitch, m.curPitch);
        const mx0 = Math.max(keyColW, keyColW + ((t0 - viewStart) / viewDuration) * plotW);
        const mx1 = Math.min(width, keyColW + ((t1 - viewStart) / viewDuration) * plotW);
        const my0 = TOP_PAD + (maxPitch - pHi) * ROW_HEIGHT - curScrollY;
        const my1 = TOP_PAD + (maxPitch - pLo + 1) * ROW_HEIGHT - curScrollY;
        ctx.save();
        ctx.fillStyle = priColor;
        ctx.globalAlpha = 0.14;
        ctx.fillRect(mx0, my0, Math.max(1, mx1 - mx0), Math.max(1, my1 - my0));
        ctx.globalAlpha = 0.95;
        ctx.strokeStyle = priColor;
        ctx.lineWidth = 1.25;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(mx0, my0, Math.max(1, mx1 - mx0), Math.max(1, my1 - my0));
        ctx.restore();
      }
      ctx.restore(); // 结束音符区域 clip

      // 左侧微缩琴键标尺栏（裁切至 RULER_H 以下）
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, RULER_H, keyColW, Math.max(0, height - RULER_H));
      ctx.clip();
      ctx.fillStyle = elevated;
      ctx.fillRect(0, RULER_H, keyColW, Math.max(0, height - RULER_H));
      for (let p = minPitch; p <= maxPitch; p++) {
        const y = TOP_PAD + (maxPitch - p) * ROW_HEIGHT - curScrollY;
        if (y + ROW_HEIGHT < RULER_H || y > height) continue;
        const pc = p % 12;
        const isBlack = pc === 1 || pc === 3 || pc === 6 || pc === 8 || pc === 10;
        if (isBlack) {
          ctx.fillStyle = bg;
          ctx.fillRect(0, y + 0.5, 24, Math.max(1, ROW_HEIGHT - 1));
        } else if (pc === 0 || pc === 5) {
          ctx.strokeStyle = border;
          ctx.lineWidth = 0.75;
          ctx.beginPath();
          ctx.moveTo(0, y + ROW_HEIGHT);
          ctx.lineTo(keyColW, y + ROW_HEIGHT);
          ctx.stroke();
        }
      }
      ctx.fillStyle = inkSec;
      ctx.font = "10px 'JetBrains Mono', monospace";
      for (let p = minPitch; p <= maxPitch; p++) {
        if (p % 12 === 0 || p === minPitch || p === maxPitch) {
          const y = TOP_PAD + (maxPitch - p) * ROW_HEIGHT - curScrollY;
          if (y + ROW_HEIGHT < RULER_H || y > height + 8) continue;
          ctx.fillText(pitchName(p), 25, Math.min(height - 2, Math.max(RULER_H + 9, y + ROW_HEIGHT - 1)));
        }
      }
      ctx.restore();

      // 左上角琴键与时间标尺交汇盖帽
      ctx.fillStyle = elevated;
      ctx.fillRect(0, 0, keyColW, RULER_H);
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(keyColW, 0);
      ctx.lineTo(keyColW, height);
      ctx.moveTo(0, RULER_H);
      ctx.lineTo(keyColW, RULER_H);
      ctx.stroke();

      // 顶部 26px 完全不透明时间定位标尺带 + 和弦进行标签 + 淡黄色重扒标记条
      if (viewDuration > 0) {
        ctx.save();
        ctx.fillStyle = "#11151d";
        ctx.fillRect(keyColW, 0, plotW, RULER_H);
        ctx.strokeStyle = border;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(keyColW, RULER_H);
        ctx.lineTo(width, RULER_H);
        ctx.stroke();

        // 局部重扒淡黄色长条（绘制于时间刻度和弦底层，保持清晰可读且可悬停点击撤回）
        if (repairMarks.length > 0) {
          for (const m of repairMarks) {
            if (m.endSec < viewStart || m.startSec > viewStart + viewDuration) continue;
            const rawX0 = keyColW + ((m.startSec - viewStart) / viewDuration) * plotW;
            const rawX1 = keyColW + ((m.endSec - viewStart) / viewDuration) * plotW;
            const x0 = Math.max(keyColW + 1, rawX0);
            const x1 = Math.min(width - 1, Math.max(x0 + 6, rawX1));
            const barW = x1 - x0;
            if (barW <= 0) continue;
            const activeBar = hoveredRepairMarkId === m.id || openRepairMarkId === m.id;
            ctx.fillStyle = activeBar ? "rgba(250, 204, 21, 0.52)" : "rgba(250, 214, 108, 0.34)";
            ctx.fillRect(x0, 2, barW, RULER_H - 4);
            ctx.strokeStyle = activeBar ? "#fde047" : "#f5c84c";
            ctx.lineWidth = activeBar ? 1.5 : 1;
            ctx.strokeRect(x0, 2, barW, RULER_H - 4);
          }
        }

        const secStep = viewDuration <= 15 ? 1 : viewDuration <= 60 ? 5 : 15;
        const firstRulerTick = Math.ceil(viewStart / secStep) * secStep;
        ctx.fillStyle = inkSec;
        ctx.font = "9px 'JetBrains Mono', monospace";
        ctx.textBaseline = "middle";
        for (let t = firstRulerTick; t <= viewStart + viewDuration; t += secStep) {
          const rx = keyColW + ((t - viewStart) / viewDuration) * plotW;
          ctx.strokeStyle = border;
          ctx.beginPath();
          ctx.moveTo(rx, 18);
          ctx.lineTo(rx, RULER_H);
          ctx.stroke();
          const mins = Math.floor(t / 60);
          const secs = Math.floor(t % 60);
          const lbl = `${mins}:${secs.toString().padStart(2, "0")}`;
          ctx.fillText(lbl, rx + 3, 21);
        }

        const chords = project?.chords ?? [];
        if (chords.length > 0) {
          ctx.font = "10px monospace";
          for (const ch of chords) {
            if (ch.end < viewStart || ch.start > viewStart + viewDuration) continue;
            const cx0 = Math.max(keyColW, keyColW + ((ch.start - viewStart) / viewDuration) * plotW);
            const cx1 = Math.min(width, keyColW + ((ch.end - viewStart) / viewDuration) * plotW);
            if (cx1 - cx0 < 14) continue;
            ctx.strokeStyle = "rgba(51, 64, 90, 0.7)";
            ctx.lineWidth = 0.75;
            ctx.beginPath();
            ctx.moveTo(cx0, 0);
            ctx.lineTo(cx0, 14);
            ctx.stroke();
            ctx.fillStyle = priColor;
            ctx.fillText(ch.symbol, cx0 + 4, 8, Math.max(8, cx1 - cx0 - 6));
          }
        }
        ctx.restore();
      }

      if (totalVirtualHeight > height) {
        const bodyH = Math.max(1, height - RULER_H);
        const maxScroll = Math.max(1, totalVirtualHeight - height);
        const trackH = Math.max(20, bodyH - 8);
        const thumbH = Math.max(26, (height / totalVirtualHeight) * trackH);
        const thumbY = RULER_H + 4 + (curScrollY / maxScroll) * Math.max(0, trackH - thumbH);
        ctx.fillStyle = "rgba(168, 178, 194, 0.28)";
        ctx.fillRect(width - 5, thumbY, 3, thumbH);
      }

      // 蓝色播放指针
      if (
        viewDuration > 0 &&
        currentTime >= viewStart - 1e-3 &&
        currentTime <= viewStart + viewDuration + 1e-3
      ) {
        const rawX = keyColW + ((currentTime - viewStart) / viewDuration) * plotW;
        const x = Math.min(width - 1, Math.max(keyColW + 1, rawX));

        ctx.strokeStyle = "rgba(91, 157, 255, 0.28)";
        ctx.lineWidth = 5;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();

        ctx.fillStyle = playheadColor;
        ctx.beginPath();
        ctx.moveTo(Math.max(keyColW, x - 5), 0);
        ctx.lineTo(Math.min(width, x + 5), 0);
        ctx.lineTo(x, 7);
        ctx.closePath();
        ctx.fill();

        ctx.strokeStyle = playheadColor;
        ctx.lineWidth = scrubbing ? 2.2 : 2;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [
    allEntries,
    currentTime,
    viewStart,
    viewDuration,
    hoveredNote,
    scrollY,
    minPitch,
    maxPitch,
    totalVirtualHeight,
    scrubbing,
    showRadar,
    radar,
    suspectMap,
    selectedKeys,
    regionSelection,
    loopA,
    loopB,
    dragPreviewTick,
    toolMode,
    repairMarks,
    hoveredRepairMarkId,
    openRepairMarkId,
    highlightedRepairedKeys,
    hiddenTracks,
    soloTrack,
    isMultiTrack,
    project?.downbeats,
    project?.chords,
  ]);

  // 绘制底部双模式参数轨画布（力度 Velocity 柱状图 / CC64 延音踏板曲线，均支持修音模式直接编辑）
  useEffect(() => {
    const container = pedalContainerRef.current;
    const canvas = pedalCanvasRef.current;
    if (!container || !canvas) return;

    const drawPedal = () => {
      const rect = container.getBoundingClientRect();
      const width = Math.max(1, Math.floor(rect.width));
      const height = Math.max(1, Math.floor(rect.height));
      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.round(width * dpr);
      const targetH = Math.round(height * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const cs = getComputedStyle(document.documentElement);
      const bg = cs.getPropertyValue("--color-surface").trim() || "#1f1f22";
      const border = cs.getPropertyValue("--color-border").trim() || "#323238";
      const pedalColor = cs.getPropertyValue("--color-audio-pedal").trim() || "#7db2ff";
      const playheadColor = cs.getPropertyValue("--color-audio-playhead").trim() || "#5b9dff";
      const primaryColor = cs.getPropertyValue("--color-primary").trim() || "#f59e0b";
      const inkSec = cs.getPropertyValue("--color-text-secondary").trim() || "#a1a1aa";

      const keyColW = 46;
      const plotW = Math.max(1, width - keyColW);

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, width, height);

      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(keyColW, 0);
      ctx.lineTo(keyColW, height);
      ctx.stroke();

      ctx.strokeStyle = border;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(keyColW, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();
      ctx.setLineDash([]);

      const baseTrackCc64 =
        toolMode === "edit" && isMultiTrack ? activeTrackCc64Events : cc64Events;
      const activeTrackCc64 = ccDraftEvents
        ? ccDraftEvents.map((c) => ({ time: c.time, value: c.value })).sort((a, b) => a.time - b.time)
        : baseTrackCc64;

      if (paramLaneMode === "velocity") {
        if (allEntries.length > 0 && viewDuration > 0) {
          const vEnd = viewStart + viewDuration;
          for (const entry of allEntries) {
            if (!isTrackVisible(entry.trackIdx)) continue;
            if (entry.note.start > vEnd || entry.note.end < viewStart) continue;
            const x = keyColW + ((entry.note.start - viewStart) / viewDuration) * plotW;
            const vel = velDraftMap?.get(entry.key) ?? entry.note.velocity;
            const ratio = Math.max(0.05, Math.min(1, vel / 127));
            const topY = Math.max(4, height - ratio * (height - 10) - 3);
            const isSel = selectedKeys?.has(entry.key);
            const tcRaw = project?.tracks[entry.trackIdx]?.color;
            const trackColor = tcRaw && tcRaw !== "#8e8e98" ? tcRaw : "#5b9dff";
            const col = isSel ? primaryColor : trackColor;
            ctx.strokeStyle = col;
            ctx.globalAlpha = isSel || toolMode === "edit" ? 0.92 : 0.72;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(x, height - 2);
            ctx.lineTo(x, topY);
            ctx.stroke();

            ctx.fillStyle = col;
            ctx.beginPath();
            ctx.arc(x, topY, isSel ? 3.2 : 2.3, 0, Math.PI * 2);
            ctx.fill();
            ctx.globalAlpha = 1;
          }
        } else {
          ctx.fillStyle = inkSec;
          ctx.font = "11px Inter, sans-serif";
          ctx.fillText(t("roll.noVelData"), keyColW + 12, height / 2 + 4);
        }
      } else if (activeTrackCc64.length > 0 && viewDuration > 0) {
        const vEnd = viewStart + viewDuration;
        let currentVal = 0;
        for (const ev of activeTrackCc64) {
          if (ev.time <= viewStart) currentVal = ev.value;
          else break;
        }

        const prevX = keyColW;
        let prevY = height - (currentVal / 127) * (height - 8) - 4;
        ctx.fillStyle = pedalColor;
        ctx.strokeStyle = pedalColor;
        ctx.lineWidth = 1.75;

        const points: { x: number; y: number; val: number }[] = [
          { x: prevX, y: prevY, val: currentVal },
        ];
        for (const ev of activeTrackCc64) {
          if (ev.time <= viewStart) continue;
          if (ev.time > vEnd) break;
          const x = keyColW + ((ev.time - viewStart) / viewDuration) * plotW;
          const y = height - (ev.value / 127) * (height - 8) - 4;
          points.push({ x, y: prevY, val: currentVal });
          points.push({ x, y, val: ev.value });
          prevY = y;
          currentVal = ev.value;
        }
        points.push({ x: width, y: prevY, val: currentVal });

        ctx.globalAlpha = 0.24;
        ctx.beginPath();
        ctx.moveTo(keyColW, height);
        for (const pt of points) {
          ctx.lineTo(pt.x, pt.y);
        }
        ctx.lineTo(width, height);
        ctx.closePath();
        ctx.fill();

        ctx.globalAlpha = 1;
        ctx.beginPath();
        ctx.moveTo(points[0].x, points[0].y);
        for (let i = 1; i < points.length; i++) {
          ctx.lineTo(points[i].x, points[i].y);
        }
        ctx.stroke();

        // 修音模式下绘制 CC64 可拖拽圆点手柄
        if (toolMode === "edit") {
          for (const ev of activeTrackCc64) {
            if (ev.time < viewStart || ev.time > vEnd) continue;
            const nx = keyColW + ((ev.time - viewStart) / viewDuration) * plotW;
            const ny = height - (ev.value / 127) * (height - 8) - 4;
            ctx.fillStyle = ev.value >= 64 ? pedalColor : primaryColor;
            ctx.beginPath();
            ctx.arc(nx, ny, 3.2, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      } else {
        ctx.fillStyle = inkSec;
        ctx.font = "11px Inter, sans-serif";
        const isMuscriptor = Boolean(engine && engine.toLowerCase().startsWith("muscriptor"));
        const msg =
          toolMode === "edit"
            ? t("roll.cc64EditHint")
            : isMuscriptor
              ? t("roll.cc64MuscriptorHint")
              : t("roll.noCc64Data");
        ctx.fillText(msg, keyColW + 12, height / 2 + 6);
      }

      // 底部参数轨左上角醒目标签，明确区分力度与 CC64 延音踏板
      ctx.save();
      const laneBadgeLabel = paramLaneMode === "velocity" ? t("roll.laneVelTitle") : t("roll.laneCc64Title");
      ctx.font = "600 10px Inter, sans-serif";
      const lblW = Math.ceil(ctx.measureText(laneBadgeLabel).width) + 12;
      ctx.fillStyle = "rgba(17, 21, 29, 0.82)";
      ctx.fillRect(keyColW + 6, 4, lblW, 16);
      ctx.strokeStyle = paramLaneMode === "cc64" ? pedalColor : border;
      ctx.lineWidth = 1;
      ctx.strokeRect(keyColW + 6, 4, lblW, 16);
      ctx.fillStyle = paramLaneMode === "cc64" ? pedalColor : inkSec;
      ctx.textBaseline = "middle";
      ctx.fillText(laneBadgeLabel, keyColW + 12, 12.5);
      ctx.restore();

      if (
        viewDuration > 0 &&
        currentTime >= viewStart - 1e-3 &&
        currentTime <= viewStart + viewDuration + 1e-3
      ) {
        const rawX = keyColW + ((currentTime - viewStart) / viewDuration) * plotW;
        const x = Math.min(width - 1, Math.max(keyColW + 1, rawX));
        ctx.strokeStyle = "rgba(91, 157, 255, 0.25)";
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();

        ctx.strokeStyle = playheadColor;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
    };

    drawPedal();
    const ro = new ResizeObserver(drawPedal);
    ro.observe(container);
    return () => ro.disconnect();
  }, [
    paramLaneMode,
    allEntries,
    velDraftMap,
    cc64Events,
    activeTrackCc64Events,
    isMultiTrack,
    ccDraftEvents,
    selectedKeys,
    toolMode,
    project,
    hiddenTracks,
    safeSoloTrack,
    currentTime,
    viewStart,
    viewDuration,
    engine,
    t,
  ]);

  const coordsFromClient = (clientX: number, clientY: number, containerEl: HTMLDivElement | null) => {
    const rect = containerEl?.getBoundingClientRect();
    if (!rect) return null;
    const keyColW = 46;
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const plotW = Math.max(1, rect.width - keyColW);
    const {
      viewStart: vs,
      viewDuration: vd,
      effectiveDuration: ed,
      minPitch: loP,
      maxPitch: hiP,
      totalVirtualHeight: vH,
    } = viewStateRef.current;
    const ratio = Math.min(1, Math.max(0, (x - keyColW) / plotW));
    const timeSec = Math.min(ed, Math.max(0, vs + ratio * vd));
    const curScrollY = Math.max(0, Math.min(Math.max(0, vH - rect.height), scrollYRef.current));
    const virtY = y + curScrollY;
    const pitch = Math.max(loP, Math.min(hiP, hiP - Math.floor((virtY - TOP_PAD) / ROW_HEIGHT)));
    return { rect, x, y, plotW, timeSec, pitch, keyColW };
  };

  const hitTestRepairMarkAt = (x: number, y: number, plotW: number, keyColW: number) => {
    if (y > RULER_H || x < keyColW || viewDuration <= 0 || repairMarks.length === 0) return null;
    for (let i = repairMarks.length - 1; i >= 0; i--) {
      const m = repairMarks[i];
      if (m.endSec < viewStart || m.startSec > viewStart + viewDuration) continue;
      const rawX0 = keyColW + ((m.startSec - viewStart) / viewDuration) * plotW;
      const rawX1 = keyColW + ((m.endSec - viewStart) / viewDuration) * plotW;
      const x0 = Math.max(keyColW + 1, rawX0);
      const x1 = Math.max(x0 + 6, rawX1);
      if (x >= x0 - 2 && x <= x1 + 2) return m;
    }
    return null;
  };

  const hitTestNoteAt = (x: number, timeSec: number, pitch: number, plotW: number, keyColW: number) => {
    for (let i = allEntries.length - 1; i >= 0; i--) {
      const entry = allEntries[i];
      if (!isTrackVisible(entry.trackIdx)) continue;
      if (entry.note.pitch !== pitch) continue;
      if (timeSec >= entry.note.start - 0.015 && timeSec <= entry.note.end + 0.015) {
        const startX = keyColW + ((entry.note.start - viewStart) / Math.max(0.01, viewDuration)) * plotW;
        const endX = keyColW + ((entry.note.end - viewStart) / Math.max(0.01, viewDuration)) * plotW;
        const notePxW = endX - startX;
        const nearRightEdge = Math.abs(x - endX) <= 6;
        const nearLeftEdge = !nearRightEdge && notePxW >= 14 && Math.abs(x - startX) <= 6;
        return { entry, nearRightEdge, nearLeftEdge };
      }
    }
    return null;
  };

  const hitTestMissedAt = (x: number, timeSec: number, pitch: number, plotW: number, keyColW: number) => {
    if (!showRadar || !radar?.missed_regions?.length || viewDuration <= 0) return null;
    for (let i = radar.missed_regions.length - 1; i >= 0; i--) {
      const mr = radar.missed_regions[i];
      if (mr.pitch !== pitch) continue;
      const x1 = keyColW + ((mr.start - viewStart) / viewDuration) * plotW;
      const x2 = keyColW + ((mr.end - viewStart) / viewDuration) * plotW;
      const hitW = Math.max(6, x2 - x1);
      if ((x >= x1 - 3 && x <= x1 + hitW + 3) || (timeSec >= mr.start - 0.04 && timeSec <= mr.end + 0.04)) {
        return mr;
      }
    }
    return null;
  };

  const seekAtClientX = (clientX: number, containerEl: HTMLDivElement | null) => {
    const rect = containerEl?.getBoundingClientRect();
    const {
      viewStart: vs,
      viewDuration: vd,
      effectiveDuration: ed,
      onSeek: emitSeek,
    } = viewStateRef.current;
    if (!rect || vd <= 0) return;
    const keyColW = 46;
    const x = clientX - rect.left;
    if (x < keyColW) return;
    const plotW = Math.max(1, rect.width - keyColW);
    const ratio = Math.min(1, Math.max(0, (x - keyColW) / plotW));
    const t = Math.min(ed, Math.max(0, vs + ratio * vd));
    lastScrubTimeRef.current = t;
    emitSeek(t);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (scrubbingRef.current || panStateRef.current || dragActionRef.current) return;
    const coords = coordsFromClient(e.clientX, e.clientY, rollContainerRef.current);
    if (!coords || viewDuration <= 0 || coords.x < coords.keyColW) {
      setHoveredNote(null);
      setHoveredMissed(null);
      setHoveredRepairMarkId(null);
      if (hoverEdgeCursor !== "default") setHoverEdgeCursor("default");
      return;
    }
    if (coords.y <= RULER_H) {
      const hitMark = hitTestRepairMarkAt(coords.x, coords.y, coords.plotW, coords.keyColW);
      setHoveredRepairMarkId(hitMark?.id ?? null);
      setHoveredNote(null);
      setHoveredMissed(null);
      if (hoverEdgeCursor !== "default") setHoverEdgeCursor("default");
      return;
    }
    if (hoveredRepairMarkId !== null) setHoveredRepairMarkId(null);
    if (toolMode === "region" && regionSelection) {
      const rx0 = coords.keyColW + ((regionSelection.start - viewStart) / viewDuration) * coords.plotW;
      const rx1 = coords.keyColW + ((regionSelection.end - viewStart) / viewDuration) * coords.plotW;
      if (Math.abs(coords.x - rx0) <= 8 || Math.abs(coords.x - rx1) <= 8) {
        setHoveredNote(null);
        setHoveredMissed(null);
        if (hoverEdgeCursor !== "ew-resize") setHoverEdgeCursor("ew-resize");
        return;
      }
    }
    const hit =
      allEntries.length > 0
        ? hitTestNoteAt(coords.x, coords.timeSec, coords.pitch, coords.plotW, coords.keyColW)
        : null;
    if (!hit) {
      setHoveredNote(null);
      if (hoverEdgeCursor !== "default") setHoverEdgeCursor("default");
      const hitMissed = hitTestMissedAt(coords.x, coords.timeSec, coords.pitch, coords.plotW, coords.keyColW);
      setHoveredMissed(hitMissed ? { region: hitMissed, x: coords.x, y: coords.y } : null);
      return;
    }
    setHoveredMissed(null);
    if (toolMode === "edit" && (hit.nearLeftEdge || hit.nearRightEdge)) {
      if (hoverEdgeCursor !== "ew-resize") setHoverEdgeCursor("ew-resize");
    } else if (hoverEdgeCursor !== "default") {
      setHoverEdgeCursor("default");
    }
    const suspect = suspectMap.get(hit.entry.key);
    const tcRaw = project?.tracks[hit.entry.trackIdx]?.color;
    const tc = tcRaw && tcRaw !== "#8e8e98" ? tcRaw : "#5b9dff";
    setHoveredNote({
      note: hit.entry.note,
      suspect,
      isRepaired: highlightedRepairedKeys.has(hit.entry.key),
      trackColor: tc,
      trackName: project?.tracks[hit.entry.trackIdx]?.name,
      x: coords.x,
      y: coords.y,
    });
  };

  useEffect(() => {
    return () => {
      if (scrubbingRef.current) {
        scrubbingRef.current = false;
        onScrubbingChange?.(false);
      }
    };
  }, [onScrubbingChange]);

  const handleRollDoubleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!project) return;
    const coords = coordsFromClient(e.clientX, e.clientY, rollContainerRef.current);
    if (!coords || coords.x < coords.keyColW || coords.y <= RULER_H) return;
    const hit = hitTestNoteAt(coords.x, coords.timeSec, coords.pitch, coords.plotW, coords.keyColW);
    if (toolMode === "view") {
      if (hit && onChangeToolMode) {
        onChangeToolMode("edit");
        onChangeSelectedKeys?.(new Set([hit.entry.key]));
        previewMidiNote(hit.entry.note.pitch, hit.entry.note.velocity);
      }
      return;
    }
    if (toolMode !== "edit" || !onAddNote) return;
    if (hit) return;
    previewMidiNote(coords.pitch, 88);
    onAddNote(coords.timeSec, coords.pitch, 0.28, safeActiveTrackIdx);
  };

  const finishRollPointer = (e: React.PointerEvent<HTMLDivElement>) => {
    if (rightGestureRef.current || panStateRef.current) {
      const rg = rightGestureRef.current;
      rightGestureRef.current = null;
      panStateRef.current = null;
      setPanning(false);
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore
      }
      if (
        rg &&
        !rg.dragged &&
        toolMode === "edit" &&
        rg.hitKey &&
        project &&
        onCommitDragProject
      ) {
        const rmKey = rg.hitKey;
        onCommitDragProject((draft, selectedRefs) => {
          draft.tracks.forEach((tr, ti) => {
            tr.notes = tr.notes.filter((n, ni) => {
              const keep = makeNoteKey(ti, ni) !== rmKey;
              if (!keep) selectedRefs.delete(n);
              return keep;
            });
          });
        }, project);
      }
      return;
    }
    if (dragActionRef.current) {
      const drag = dragActionRef.current;
      dragActionRef.current = null;
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore
      }
      if (drag.kind === "region") {
        const s = Math.min(drag.startTimeSec, drag.curTimeSec);
        const en = Math.max(drag.startTimeSec, drag.curTimeSec);
        setRegionSelection(en - s >= 0.25 ? { start: s, end: en } : null);
      } else if (drag.kind === "region_resize_left") {
        const s = Math.max(0, Math.min(drag.curTimeSec, drag.endTimeSec - 0.25));
        setRegionSelection({ start: s, end: drag.endTimeSec });
      } else if (drag.kind === "region_resize_right") {
        const en = Math.min(effectiveDuration, Math.max(drag.curTimeSec, drag.startTimeSec + 0.25));
        setRegionSelection({ start: drag.startTimeSec, end: en });
      } else if (drag.kind === "marquee") {
        const t0 = Math.min(drag.startTimeSec, drag.curTimeSec);
        const t1 = Math.max(drag.startTimeSec, drag.curTimeSec);
        const pLo = Math.min(drag.startPitch, drag.curPitch);
        const pHi = Math.max(drag.startPitch, drag.curPitch);
        const nextSet = new Set<string>(drag.additive ? Array.from(selectedKeys ?? []) : []);
        if (Math.abs(t1 - t0) > 0.02 || pHi > pLo) {
          for (const entry of allEntries) {
            if (
              entry.note.pitch >= pLo &&
              entry.note.pitch <= pHi &&
              entry.note.end >= t0 &&
              entry.note.start <= t1
            ) {
              nextSet.add(entry.key);
            }
          }
        }
        onChangeSelectedKeys?.(nextSet);
      } else if (
        (drag.kind === "move" || drag.kind === "resize_right" || drag.kind === "resize_left") &&
        drag.moved &&
        onCommitDragProject
      ) {
        if (drag.kind === "move") {
          const dt = drag.currentDeltaTime;
          const dp = drag.currentDeltaPitch;
          const keys = drag.movingKeys;
          if (Math.abs(dt) > 0.004 || dp !== 0) {
            if (drag.duplicate) {
              onCommitDragProject((draft) => {
                const clonedRefs = new Set<MidiNote>();
                draft.tracks.forEach((tr, ti) => {
                  const copies: MidiNote[] = [];
                  tr.notes.forEach((n, ni) => {
                    if (!keys.has(makeNoteKey(ti, ni))) return;
                    const dur = Math.max(0.02, n.end - n.start);
                    const ns = Math.max(0, n.start + dt);
                    const copyNote: MidiNote = {
                      ...n,
                      pitch: Math.max(21, Math.min(108, n.pitch + dp)),
                      start: ns,
                      end: ns + dur,
                    };
                    copies.push(copyNote);
                    clonedRefs.add(copyNote);
                  });
                  if (copies.length > 0) tr.notes.push(...copies);
                });
                return clonedRefs;
              }, drag.snapshot);
            } else {
              onCommitDragProject((draft) => {
                draft.tracks.forEach((tr, ti) => {
                  tr.notes.forEach((n, ni) => {
                    if (!keys.has(makeNoteKey(ti, ni))) return;
                    n.pitch = Math.max(21, Math.min(108, n.pitch + dp));
                    const shift = Math.max(-n.start, dt);
                    const dur = Math.max(0.02, n.end - n.start);
                    n.start = Math.max(0, n.start + shift);
                    n.end = n.start + dur;
                  });
                });
              }, drag.snapshot);
            }
          }
        } else if (drag.kind === "resize_right") {
          const dd = drag.currentDeltaDur;
          const tKey = drag.targetKey;
          if (Math.abs(dd) > 0.004) {
            onCommitDragProject((draft) => {
              draft.tracks.forEach((tr, ti) => {
                tr.notes.forEach((n, ni) => {
                  if (makeNoteKey(ti, ni) !== tKey) return;
                  n.end = Math.max(n.start + 0.025, n.end + dd);
                });
              });
            }, drag.snapshot);
          }
        } else if (drag.kind === "resize_left") {
          const dd = drag.currentDeltaDur;
          const tKey = drag.targetKey;
          if (Math.abs(dd) > 0.004) {
            onCommitDragProject((draft) => {
              draft.tracks.forEach((tr, ti) => {
                tr.notes.forEach((n, ni) => {
                  if (makeNoteKey(ti, ni) !== tKey) return;
                  n.start = Math.max(0, Math.min(n.end - 0.025, n.start + dd));
                });
              });
            }, drag.snapshot);
          }
        }
      }
      setDragPreviewTick((v) => v + 1);
      return;
    }

    if (pendingRepairBarClickRef.current) {
      const barClick = pendingRepairBarClickRef.current;
      pendingRepairBarClickRef.current = null;
      if (!barClick.dragged) {
        try {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        } catch {
          // ignore
        }
        setOpenRepairMarkId((prev) => (prev === barClick.markId ? null : barClick.markId));
        return;
      }
    }

    if (!scrubbingRef.current) return;
    scrubbingRef.current = false;
    setScrubbing(false);
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
    const pendingClick = pendingRadarClickRef.current;
    pendingRadarClickRef.current = null;
    if (
      pendingClick &&
      Math.hypot(e.clientX - pendingClick.startX, e.clientY - pendingClick.startY) <= 5 &&
      onChangeToolMode &&
      onTranscribeRegion
    ) {
      setRegionEngine(repairAdvice.defaultEngine);
      onChangeToolMode("region");
      setRegionSelection({ start: pendingClick.clusterStart, end: pendingClick.clusterEnd });
      previewMidiNote(pendingClick.pitch, 80, 0.18);
      onScrubbingChange?.(false);
      return;
    }
    onScrubbingChange?.(false);
    onScrubEnd?.(lastScrubTimeRef.current);
  };

  const rollPointerHandlers = {
    onContextMenu: (e: React.MouseEvent<HTMLDivElement>) => e.preventDefault(),
    onPointerDown: (e: React.PointerEvent<HTMLDivElement>) => {
      const coords = coordsFromClient(e.clientX, e.clientY, rollContainerRef.current);
      if (!coords) return;

      if (e.button === 2) {
        e.preventDefault();
        try {
          e.currentTarget.setPointerCapture(e.pointerId);
        } catch {
          // ignore
        }
        setHoveredNote(null);
        const hitRight =
          toolMode === "edit" && coords.x >= coords.keyColW
            ? hitTestNoteAt(coords.x, coords.timeSec, coords.pitch, coords.plotW, coords.keyColW)
            : null;
        rightGestureRef.current = {
          startX: e.clientX,
          startY: e.clientY,
          startViewStart: viewStateRef.current.viewStart,
          hitKey: hitRight?.entry.key ?? null,
          dragged: false,
        };
        if (toolMode !== "edit") {
          panStateRef.current = {
            startX: e.clientX,
            startViewStart: viewStateRef.current.viewStart,
          };
          setPanning(true);
        }
        return;
      }

      if (e.button !== 0) return;

      if (coords.x < coords.keyColW) {
        previewMidiNote(coords.pitch, 86, 0.25);
        return;
      }

      e.preventDefault();
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      setHoveredNote(null);

      // 顶部 26px 时间标尺带：点在淡黄色长条上优先识别点击弹出撤回气泡；拖动 >4px 自动转为定位播放头
      if (coords.y <= RULER_H) {
        const hitMark = hitTestRepairMarkAt(coords.x, coords.y, coords.plotW, coords.keyColW);
        if (hitMark) {
          pendingRepairBarClickRef.current = {
            markId: hitMark.id,
            startX: e.clientX,
            startY: e.clientY,
            dragged: false,
          };
          return;
        }
        setOpenRepairMarkId(null);
        scrubbingRef.current = true;
        setScrubbing(true);
        onScrubStart?.();
        onScrubbingChange?.(true);
        seekAtClientX(e.clientX, rollContainerRef.current);
        return;
      }
      if (openRepairMarkId !== null) setOpenRepairMarkId(null);

      if (toolMode === "region" && !isMidiOnly) {
        if (regionSelection && viewDuration > 0) {
          const rx0 = coords.keyColW + ((regionSelection.start - viewStart) / viewDuration) * coords.plotW;
          const rx1 = coords.keyColW + ((regionSelection.end - viewStart) / viewDuration) * coords.plotW;
          if (Math.abs(coords.x - rx0) <= 8) {
            dragActionRef.current = {
              kind: "region_resize_left",
              startTimeSec: regionSelection.start,
              endTimeSec: regionSelection.end,
              curTimeSec: coords.timeSec,
            };
            setDragPreviewTick((v) => v + 1);
            return;
          }
          if (Math.abs(coords.x - rx1) <= 8) {
            dragActionRef.current = {
              kind: "region_resize_right",
              startTimeSec: regionSelection.start,
              endTimeSec: regionSelection.end,
              curTimeSec: coords.timeSec,
            };
            setDragPreviewTick((v) => v + 1);
            return;
          }
        }
        setRegionSelection(null);
        dragActionRef.current = {
          kind: "region",
          startTimeSec: coords.timeSec,
          curTimeSec: coords.timeSec,
        };
        setDragPreviewTick((v) => v + 1);
        return;
      }

      if (toolMode === "edit" && project) {
        const hit = hitTestNoteAt(coords.x, coords.timeSec, coords.pitch, coords.plotW, coords.keyColW);
        if (hit) {
          const hitKey = hit.entry.key;
          previewMidiNote(hit.entry.note.pitch, hit.entry.note.velocity);
          const nextSelected = new Set<string>(
            e.shiftKey ? Array.from(selectedKeys ?? []) : selectedKeys?.has(hitKey) ? Array.from(selectedKeys) : []
          );
          if (e.shiftKey && nextSelected.has(hitKey)) {
            nextSelected.delete(hitKey);
            onChangeSelectedKeys?.(nextSelected);
            return;
          }
          nextSelected.add(hitKey);
          onChangeSelectedKeys?.(nextSelected);

          dragActionRef.current = {
            kind: hit.nearRightEdge ? "resize_right" : hit.nearLeftEdge ? "resize_left" : "move",
            snapshot: {
              ...project,
              tracks: project.tracks.map((tr) => ({
                ...tr,
                notes: tr.notes.map((n) => ({ ...n })),
                control_changes: (tr.control_changes ?? []).map((c) => ({ ...c })),
              })),
            },
            anchorStartSec: coords.timeSec,
            anchorPitch: coords.pitch,
            targetKey: hitKey,
            movingKeys: nextSelected,
            lastPreviewPitch: coords.pitch,
            currentDeltaTime: 0,
            currentDeltaPitch: 0,
            currentDeltaDur: 0,
            duplicate: Boolean(e.altKey && !hit.nearRightEdge && !hit.nearLeftEdge),
            moved: false,
          };
          setDragPreviewTick((v) => v + 1);
          return;
        }

        dragActionRef.current = {
          kind: "marquee",
          startTimeSec: coords.timeSec,
          startPitch: coords.pitch,
          curTimeSec: coords.timeSec,
          curPitch: coords.pitch,
          additive: e.shiftKey,
        };
        setDragPreviewTick((v) => v + 1);
        return;
      }

      pendingRadarClickRef.current = null;
      if (toolMode === "view" && showRadar && !isMidiOnly && project && coords.y > RULER_H && radar) {
        const tolSec = Math.max(0.14, viewStateRef.current.viewDuration / 140);
        const hitMissed = radar.missed_regions?.find(
          (mr) =>
            Math.abs(mr.pitch - coords.pitch) <= 1 &&
            coords.timeSec >= mr.start - tolSec &&
            coords.timeSec <= mr.end + tolSec
        );
        const hitSuspect = !hitMissed
          ? radar.suspect_notes?.find(
              (sn) =>
                Math.abs(sn.pitch - coords.pitch) <= 1 &&
                coords.timeSec >= sn.start - tolSec &&
                coords.timeSec <= sn.end + tolSec
            )
          : undefined;
        const targetSpot = hitMissed ?? hitSuspect;
        if (targetSpot) {
          const matchedCluster = radar.hotspot_clusters?.find(
            (cl) => targetSpot.start <= cl.end + 0.3 && targetSpot.end >= cl.start - 0.3
          );
          let cs = matchedCluster ? matchedCluster.start : Math.max(0, targetSpot.start - 1.2);
          let ce = matchedCluster
            ? matchedCluster.end
            : Math.min(effectiveDuration, targetSpot.end + 1.2);
          if (ce - cs < 2.5) {
            const mid = 0.5 * (cs + ce);
            cs = Math.max(0, mid - 1.25);
            ce = Math.min(effectiveDuration, cs + 2.5);
          }
          pendingRadarClickRef.current = {
            startX: e.clientX,
            startY: e.clientY,
            clusterStart: cs,
            clusterEnd: Math.min(effectiveDuration, ce),
            pitch: targetSpot.pitch,
          };
        }
      }

      scrubbingRef.current = true;
      setScrubbing(true);
      onScrubStart?.();
      onScrubbingChange?.(true);
      seekAtClientX(e.clientX, rollContainerRef.current);
    },
    onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => {
      if (pendingRepairBarClickRef.current && !pendingRepairBarClickRef.current.dragged) {
        if (
          Math.hypot(
            e.clientX - pendingRepairBarClickRef.current.startX,
            e.clientY - pendingRepairBarClickRef.current.startY
          ) > 4
        ) {
          pendingRepairBarClickRef.current.dragged = true;
          scrubbingRef.current = true;
          setScrubbing(true);
          onScrubStart?.();
          onScrubbingChange?.(true);
          seekAtClientX(e.clientX, rollContainerRef.current);
        }
        return;
      }
      if (rightGestureRef.current && !panStateRef.current) {
        const rg = rightGestureRef.current;
        if (Math.hypot(e.clientX - rg.startX, e.clientY - rg.startY) > 4) {
          rg.dragged = true;
          panStateRef.current = {
            startX: rg.startX,
            startViewStart: rg.startViewStart,
          };
          setPanning(true);
        } else {
          return;
        }
      }
      if (panStateRef.current) {
        const { startX, startViewStart } = panStateRef.current;
        const {
          viewDuration: vd,
          effectiveDuration: ed,
          onChangeView: updateView,
          onManualPan: pauseFollow,
        } = viewStateRef.current;
        const rect = rollContainerRef.current?.getBoundingClientRect();
        if (rect && vd < ed - 0.05) {
          const plotW = Math.max(1, rect.width - 46);
          const dx = e.clientX - startX;
          const nextStart = Math.min(
            Math.max(0, ed - vd),
            Math.max(0, startViewStart - (dx / plotW) * vd)
          );
          pauseFollow?.();
          updateView(nextStart, vd);
        }
        return;
      }

      const drag = dragActionRef.current;
      if (drag) {
        const coords = coordsFromClient(e.clientX, e.clientY, rollContainerRef.current);
        if (!coords) return;
        if (drag.kind === "region" || drag.kind === "region_resize_left" || drag.kind === "region_resize_right") {
          drag.curTimeSec = coords.timeSec;
          setDragPreviewTick((v) => v + 1);
          return;
        }
        if (drag.kind === "marquee") {
          drag.curTimeSec = coords.timeSec;
          drag.curPitch = coords.pitch;
          setDragPreviewTick((v) => v + 1);
          return;
        }
        if (drag.kind === "move") {
          const rawDt = coords.timeSec - drag.anchorStartSec;
          const snappedAnchor = snapTimeSec(drag.anchorStartSec, snapGrid, project?.tempo || 120);
          const snappedCur = snapTimeSec(coords.timeSec, snapGrid, project?.tempo || 120);
          drag.currentDeltaTime = snapGrid === "off" ? rawDt : snappedCur - snappedAnchor;
          drag.currentDeltaPitch = coords.pitch - drag.anchorPitch;
          if (Math.abs(drag.currentDeltaTime) > 0.005 || drag.currentDeltaPitch !== 0) {
            drag.moved = true;
          }
          if (coords.pitch !== drag.lastPreviewPitch) {
            drag.lastPreviewPitch = coords.pitch;
            previewMidiNote(coords.pitch, 86);
          }
          setDragPreviewTick((v) => v + 1);
          return;
        }
        if (drag.kind === "resize_right" || drag.kind === "resize_left") {
          const rawDd = coords.timeSec - drag.anchorStartSec;
          drag.currentDeltaDur = rawDd;
          if (Math.abs(rawDd) > 0.005) {
            drag.moved = true;
          }
          setDragPreviewTick((v) => v + 1);
          return;
        }
      }

      if (!scrubbingRef.current) return;
      seekAtClientX(e.clientX, rollContainerRef.current);
    },
    onPointerUp: finishRollPointer,
    onPointerCancel: finishRollPointer,
    onLostPointerCapture: finishRollPointer,
  };

  const makePedalHandlers = () => {
    const laneCoords = (clientX: number, clientY: number) => {
      const rect = pedalContainerRef.current?.getBoundingClientRect();
      if (!rect) return null;
      const keyColW = 46;
      const plotW = Math.max(1, rect.width - keyColW);
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      const { viewStart: vs, viewDuration: vd, effectiveDuration: ed } = viewStateRef.current;
      const ratioX = Math.min(1, Math.max(0, (x - keyColW) / plotW));
      const timeSec = Math.min(ed, Math.max(0, vs + ratioX * vd));
      const ratioY = Math.min(1, Math.max(0, 1 - (y - 4) / Math.max(1, rect.height - 8)));
      const val = Math.max(1, Math.min(127, Math.round(ratioY * 127)));
      const ccVal = Math.max(0, Math.min(127, Math.round(ratioY * 127)));
      return { rect, x, y, plotW, timeSec, val, ccVal, keyColW };
    };

    const brushVelocityAt = (timeSec: number, val: number) => {
      if (!velDragRef.current) return;
      const tolSec = Math.max(0.05, (viewStateRef.current.viewDuration / 90));
      let changed = false;
      for (const entry of allEntries) {
        if (!isTrackVisible(entry.trackIdx)) continue;
        if (Math.abs(entry.note.start - timeSec) <= tolSec) {
          velDragRef.current.edits.set(entry.key, val);
          changed = true;
        }
      }
      if (changed) {
        setVelDraftMap(new Map(velDragRef.current.edits));
      }
    };

    const finishPedal = (e: React.PointerEvent<HTMLDivElement>) => {
      if (panStateRef.current) {
        panStateRef.current = null;
        setPanning(false);
        try {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        } catch {
          // ignore
        }
        return;
      }
      if (velDragRef.current) {
        const drag = velDragRef.current;
        velDragRef.current = null;
        setVelDraftMap(null);
        try {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        } catch {
          // ignore
        }
        if (drag.edits.size > 0 && onCommitDragProject) {
          onCommitDragProject((draft) => {
            draft.tracks.forEach((tr, ti) => {
              tr.notes.forEach((n, ni) => {
                const nv = drag.edits.get(makeNoteKey(ti, ni));
                if (nv !== undefined) n.velocity = nv;
              });
            });
          }, drag.snapshot);
        }
        return;
      }
      if (ccDragRef.current) {
        const drag = ccDragRef.current;
        ccDragRef.current = null;
        const latestList = ccDraftRef.current;
        ccDraftRef.current = null;
        setCcDraftEvents(null);
        try {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        } catch {
          // ignore
        }
        if (latestList && onReplaceTrackCc64) {
          const sortedList = [...latestList].sort((a, b) => a.time - b.time);
          onReplaceTrackCc64(safeActiveTrackIdx, sortedList, drag.snapshot);
        }
        return;
      }
      if (!scrubbingRef.current) return;
      scrubbingRef.current = false;
      setScrubbing(false);
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore
      }
      onScrubbingChange?.(false);
      onScrubEnd?.(lastScrubTimeRef.current);
    };
    return {
      onContextMenu: (e: React.MouseEvent<HTMLDivElement>) => e.preventDefault(),
      onPointerDown: (e: React.PointerEvent<HTMLDivElement>) => {
        const lc = laneCoords(e.clientX, e.clientY);
        if (!lc) return;
        if (lc.x < lc.keyColW) return;

        // 修音模式右击：在 CC64 轨道点击节点附近直接删除节点
        if (e.button === 2 && toolMode === "edit" && paramLaneMode === "cc64" && project && onReplaceTrackCc64) {
          e.preventDefault();
          const tr = project.tracks[safeActiveTrackIdx];
          if (!tr) return;
          const curList = (tr.control_changes ?? []).filter((c) => c.number === 64);
          const tolSec = Math.max(0.08, viewStateRef.current.viewDuration / 60);
          let hitIdx = -1;
          let bestDist = tolSec;
          curList.forEach((c, idx) => {
            const d = Math.abs(c.time - lc.timeSec);
            if (d <= bestDist) {
              bestDist = d;
              hitIdx = idx;
            }
          });
          if (hitIdx >= 0) {
            const nextList = curList.filter((_, idx) => idx !== hitIdx);
            onReplaceTrackCc64(safeActiveTrackIdx, nextList, project);
            return;
          }
        }

        if (e.button === 2) {
          e.preventDefault();
          try {
            e.currentTarget.setPointerCapture(e.pointerId);
          } catch {
            // ignore
          }
          panStateRef.current = {
            startX: e.clientX,
            startViewStart: viewStateRef.current.viewStart,
          };
          setPanning(true);
          return;
        }
        if (e.button !== 0) return;

        // 修音模式下：编辑力度或 CC64
        if (toolMode === "edit" && project) {
          e.preventDefault();
          try {
            e.currentTarget.setPointerCapture(e.pointerId);
          } catch {
            // ignore
          }
          if (paramLaneMode === "velocity") {
            velDragRef.current = { snapshot: project, edits: new Map() };
            brushVelocityAt(lc.timeSec, lc.val);
            return;
          }
          if (paramLaneMode === "cc64" && onReplaceTrackCc64) {
            const tr = project.tracks[safeActiveTrackIdx];
            const curList = (tr?.control_changes ?? [])
              .filter((c) => c.number === 64)
              .map((c) => ({ ...c }))
              .sort((a, b) => a.time - b.time);
            const tolSec = Math.max(0.06, viewStateRef.current.viewDuration / 80);
            const hitIdx = curList.findIndex((c) => Math.abs(c.time - lc.timeSec) <= tolSec);
            if (hitIdx >= 0) {
              curList[hitIdx] = { time: lc.timeSec, number: 64, value: lc.ccVal };
              ccDragRef.current = { snapshot: project, mode: "move", idx: hitIdx, lastVal: lc.ccVal };
              setCcDraftSynced(curList);
            } else {
              const snappedVal = lc.ccVal >= 64 ? 127 : 0;
              const nextEv: MidiControlChange = { time: lc.timeSec, number: 64, value: snappedVal };
              const merged = [...curList, nextEv].sort((a, b) => a.time - b.time);
              const newIdx = merged.indexOf(nextEv);
              ccDragRef.current = { snapshot: project, mode: "move", idx: newIdx, lastVal: snappedVal };
              setCcDraftSynced(merged);
            }
            return;
          }
        }

        e.preventDefault();
        try {
          e.currentTarget.setPointerCapture(e.pointerId);
        } catch {
          // ignore
        }
        scrubbingRef.current = true;
        setScrubbing(true);
        onScrubStart?.();
        onScrubbingChange?.(true);
        seekAtClientX(e.clientX, pedalContainerRef.current);
      },
      onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => {
        if (panStateRef.current) {
          const { startX, startViewStart } = panStateRef.current;
          const {
            viewDuration: vd,
            effectiveDuration: ed,
            onChangeView: updateView,
            onManualPan: pauseFollow,
          } = viewStateRef.current;
          const rect = pedalContainerRef.current?.getBoundingClientRect();
          if (rect && vd < ed - 0.05) {
            const plotW = Math.max(1, rect.width - 46);
            const dx = e.clientX - startX;
            const nextStart = Math.min(
              Math.max(0, ed - vd),
              Math.max(0, startViewStart - (dx / plotW) * vd)
            );
            pauseFollow?.();
            updateView(nextStart, vd);
          }
          return;
        }
        if (velDragRef.current) {
          const lc = laneCoords(e.clientX, e.clientY);
          if (lc) brushVelocityAt(lc.timeSec, lc.val);
          return;
        }
        if (ccDragRef.current) {
          const lc = laneCoords(e.clientX, e.clientY);
          const drag = ccDragRef.current;
          const prev = ccDraftRef.current;
          if (lc && drag && prev && drag.idx >= 0 && drag.idx < prev.length) {
            const next = prev.map((c, idx) =>
              idx === drag.idx ? { time: lc.timeSec, number: 64, value: lc.ccVal } : c
            );
            setCcDraftSynced(next);
          }
          return;
        }
        if (!scrubbingRef.current) return;
        seekAtClientX(e.clientX, pedalContainerRef.current);
      },
      onPointerUp: finishPedal,
      onPointerCancel: finishPedal,
      onLostPointerCapture: finishPedal,
    };
  };

  const pedalScrub = makePedalHandlers();

  const hotspotClusters: HotspotCluster[] = useMemo(() => {
    if (radar?.hotspot_clusters && radar.hotspot_clusters.length > 0) {
      return radar.hotspot_clusters;
    }
    const spots = radar?.hotspots ?? [];
    if (spots.length === 0) return [];
    const s0 = Math.max(0, spots[0].start - 0.9);
    const e0 = Math.min(effectiveDuration, Math.max(s0 + 2.5, spots[0].end + 0.9));
    return [
      {
        id: "cluster-fallback-0",
        start: s0,
        end: e0,
        hotspot_count: 1,
        suspect_count: spots[0].type === "suspect" ? 1 : 0,
        missed_count: spots[0].type === "missed" ? 1 : 0,
        severity: spots[0].severity,
        sample_pitch: spots[0].pitch,
      },
    ];
  }, [radar, effectiveDuration]);

  const findNearestRedClusterIndex = () => {
    if (hotspotClusters.length === 0) return -1;
    let bestIdx = 0;
    let bestDist = Number.POSITIVE_INFINITY;
    for (let i = 0; i < hotspotClusters.length; i++) {
      const cl = hotspotClusters[i];
      const dist =
        currentTime >= cl.start && currentTime <= cl.end
          ? 0
          : Math.min(Math.abs(currentTime - cl.start), Math.abs(currentTime - cl.end));
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    return bestIdx;
  };

  const selectRedClusterByIndex = (idx: number) => {
    if (hotspotClusters.length === 0 || !onChangeToolMode) return;
    const len = hotspotClusters.length;
    const normIdx = ((idx % len) + len) % len;
    setClusterCursor(normIdx);
    const cl = hotspotClusters[normIdx];
    const start = Math.max(0, cl.start);
    const end = Math.min(effectiveDuration, Math.max(start + 0.4, cl.end));
    onManualPan?.();
    // 严格保持当前 viewDuration 缩放倍率，绝不自动放大 MIDI 音轨；仅在红区落在视口外时平滑平移
    if (end <= viewStart + 0.15 || start >= viewStart + viewDuration - 0.15) {
      const nextStart = Math.min(
        Math.max(0, effectiveDuration - viewDuration),
        Math.max(0, start - viewDuration * 0.25)
      );
      onChangeView(nextStart, viewDuration);
    }
    const h = rollContainerRef.current?.clientHeight || 420;
    const curY = scrollYRef.current;
    const targetVirtY = TOP_PAD + (maxPitch - cl.sample_pitch + 0.5) * ROW_HEIGHT;
    if (targetVirtY < curY + RULER_H + 16 || targetVirtY > curY + h - 16) {
      setScrollY(centerScrollOnPitch(cl.sample_pitch, h));
    }
    setRegionEngine(repairAdvice.defaultEngine);
    onChangeToolMode("region");
    setRegionSelection({ start, end });
    onSeek(start);
    onScrubEnd?.(start);
  };

  const pickNearestRedCluster = () => {
    const bestIdx = findNearestRedClusterIndex();
    if (bestIdx >= 0) selectRedClusterByIndex(bestIdx);
  };

  const stepRedCluster = (dir: -1 | 1) => {
    if (hotspotClusters.length === 0) return;
    const baseIdx = clusterCursor >= 0 ? clusterCursor : findNearestRedClusterIndex();
    selectRedClusterByIndex(baseIdx + dir);
  };

  const selectAroundPlayhead = () => {
    if (!onChangeToolMode || effectiveDuration <= 0.3) return;
    const win = Math.min(4.0, effectiveDuration);
    const s = Math.max(0, Math.min(Math.max(0, effectiveDuration - win), currentTime - win / 2));
    const e = Math.min(effectiveDuration, s + win);
    setRegionEngine(repairAdvice.defaultEngine);
    onChangeToolMode("region");
    setRegionSelection({ start: s, end: e });
  };

  const zoom = (factor: number) => {
    const nextDur = Math.min(effectiveDuration, Math.max(4, viewDuration * factor));
    const center = viewStart + viewDuration / 2;
    const nextStart = Math.min(Math.max(0, effectiveDuration - nextDur), Math.max(0, center - nextDur / 2));
    onChangeView(nextStart, nextDur);
  };

  const maxZoom = Math.min(20, Math.max(1, effectiveDuration / 4));
  const currentZoom =
    viewDuration > 0 ? Math.min(maxZoom, Math.max(1, effectiveDuration / viewDuration)) : 1;
  const isZoomed = viewDuration < effectiveDuration - 0.15;

  const handleZoomSlider = (z: number) => {
    const clampedZoom = Math.min(maxZoom, Math.max(1, z));
    const nextDur = clampedZoom <= 1.01 ? effectiveDuration : Math.max(4, effectiveDuration / clampedZoom);
    const anchor =
      currentTime >= viewStart && currentTime <= viewStart + viewDuration
        ? currentTime
        : viewStart + viewDuration / 2;
    const anchorRatio = viewDuration > 0 ? (anchor - viewStart) / viewDuration : 0.5;
    const nextStart = Math.min(
      Math.max(0, effectiveDuration - nextDur),
      Math.max(0, anchor - anchorRatio * nextDur)
    );
    onChangeView(nextStart, nextDur);
  };

  const hotspotTotal = radar?.summary?.total_hotspots ?? 0;
  const isMuscriptorEngine = Boolean(engine && engine.toLowerCase().startsWith("muscriptor"));
  const hasValidABLoop = Boolean(
    !isMidiOnly && project && loopA !== null && loopB !== null && loopB > loopA + 0.25 && onTranscribeRegion
  );

  return (
    <div className="flex-1 flex flex-col min-h-0 bg-canvas">
      {/* 单排紧凑主工具栏（永不折行，为音轨保留最大垂直视口） */}
      <div className="h-8 px-2.5 border-b border-line bg-surface flex items-center justify-between gap-1.5 text-[11px] shrink-0 flex-nowrap">
        <div className="flex items-center gap-1.5 text-ink-secondary tabular-nums min-w-0 flex-1 overflow-x-auto no-scrollbar whitespace-nowrap">
          <span
            title={t("roll.title")}
            className="inline-flex items-center gap-1 font-medium text-ink-primary shrink-0"
          >
            <span className="h-2 w-2 rounded-full bg-audio-midi shrink-0" />
            <strong className="font-mono text-audio-midi">{allEntries.length}</strong>
          </span>
          <button
            type="button"
            onClick={() => setParamLaneMode("cc64")}
            title={
              isMuscriptorEngine && cc64Events.length === 0
                ? t("roll.pedalInDurationTip")
                : t("roll.laneCc64Title")
            }
            className={[
              "inline-flex items-center gap-1 shrink-0 rounded-[4px] px-1 py-0.5 transition-colors hover:bg-canvas whitespace-nowrap",
              paramLaneMode === "cc64" ? "text-ink-primary bg-canvas/80" : "",
            ].join(" ")}
          >
            <span className="h-2 w-2 rounded-full bg-audio-pedal shrink-0" />
            {isMuscriptorEngine && cc64Events.length === 0 ? (
              <span className="text-[10px] text-audio-pedal font-medium">{t("roll.pedalShort")}</span>
            ) : (
              <>
                <span className="text-[10px]">{t("roll.pedalShort")}</span>
                <strong className="font-mono text-[10px] text-audio-pedal">{cc64Events.length}</strong>
              </>
            )}
          </button>

          {/* 模式切换：查看 / 纠错 / 重扒 */}
          {onChangeToolMode && (
            <div className="flex items-center rounded-[5px] border border-line bg-canvas p-0.5 gap-0.5 shrink-0">
              <button
                type="button"
                onClick={() => onChangeToolMode("view")}
                className={[
                  "h-5 px-1.5 rounded-[4px] inline-flex items-center gap-1 text-[10px] transition-colors whitespace-nowrap",
                  toolMode === "view"
                    ? "bg-elevated text-ink-primary font-semibold border border-line-strong"
                    : "text-ink-secondary hover:text-ink-primary",
                ].join(" ")}
                title={t("roll.modeView")}
              >
                <MousePointer2 className="w-3 h-3 shrink-0" /> {t("roll.modeView")}
              </button>
              <button
                type="button"
                disabled={!project}
                onClick={() => onChangeToolMode("edit")}
                className={[
                  "h-5 px-1.5 rounded-[4px] inline-flex items-center gap-1 text-[10px] transition-colors disabled:opacity-45 whitespace-nowrap",
                  toolMode === "edit"
                    ? "bg-primary/20 text-primary font-semibold border border-primary/50"
                    : "text-ink-secondary hover:text-ink-primary",
                ].join(" ")}
                title={t("roll.fixGuideText")}
              >
                <Pencil className="w-3 h-3 shrink-0" /> {t("roll.modeFix")}
              </button>
              {!isMidiOnly && (
                <button
                  type="button"
                  disabled={!project || regionBusy}
                  onClick={() => onChangeToolMode("region")}
                  className={[
                    "h-5 px-1.5 rounded-[4px] inline-flex items-center gap-1 text-[10px] transition-colors disabled:opacity-45 whitespace-nowrap",
                    toolMode === "region"
                      ? "bg-primary/20 text-primary font-semibold border border-primary/50"
                      : "text-ink-secondary hover:text-ink-primary",
                  ].join(" ")}
                  title={t("roll.regionHint")}
                >
                  <ScanLine className="w-3 h-3 shrink-0" /> {t("roll.modeRegionShort")}
                </button>
              )}
            </div>
          )}

          {/* 一键选红区（自动选离蓝线最近 + < > 前后切换，绝不自动放大） & 修4s */}
          {!isMidiOnly && project && onChangeToolMode && onTranscribeRegion && (
            <div className="flex items-center gap-1 shrink-0">
              {hotspotClusters.length > 0 && (
                <div className="inline-flex items-center rounded-[5px] border border-status-warning/50 bg-status-warning/12 overflow-hidden shrink-0">
                  <button
                    type="button"
                    disabled={regionBusy}
                    onClick={() => stepRedCluster(-1)}
                    className="h-5 w-4 inline-flex items-center justify-center text-status-warning hover:bg-status-warning/20 disabled:opacity-40 border-r border-status-warning/30"
                    title={t("roll.redZonePrev")}
                  >
                    <ChevronLeft className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    disabled={regionBusy}
                    onClick={pickNearestRedCluster}
                    className="h-5 px-1.5 text-status-warning hover:bg-status-warning/20 inline-flex items-center gap-1 text-[10px] font-medium transition-colors disabled:opacity-45 whitespace-nowrap"
                    title={t("roll.autoPickRedZoneTip")}
                  >
                    <Sparkles className="w-3 h-3 shrink-0" /> {t("roll.redZoneShort")}
                  </button>
                  <button
                    type="button"
                    disabled={regionBusy}
                    onClick={() => stepRedCluster(1)}
                    className="h-5 w-4 inline-flex items-center justify-center text-status-warning hover:bg-status-warning/20 disabled:opacity-40 border-l border-status-warning/30"
                    title={t("roll.redZoneNext")}
                  >
                    <ChevronRight className="w-3 h-3" />
                  </button>
                </div>
              )}
              <button
                type="button"
                disabled={regionBusy}
                onClick={selectAroundPlayhead}
                className="h-5 px-1.5 rounded-[5px] border border-primary/45 bg-primary/10 text-primary hover:bg-primary/18 inline-flex items-center gap-1 text-[10px] font-medium transition-colors disabled:opacity-45 whitespace-nowrap shrink-0"
                title={t("roll.fixCurrent4sTip")}
              >
                <Wand2 className="w-3 h-3 shrink-0" /> {t("roll.fix4sShort")}
              </button>
              {hasValidABLoop && loopA !== null && loopB !== null && (
                <button
                  type="button"
                  disabled={regionBusy}
                  onClick={() => {
                    setRegionEngine(repairAdvice.defaultEngine);
                    onChangeToolMode("region");
                    setRegionSelection({ start: loopA, end: loopB });
                  }}
                  className="h-5 px-1.5 rounded-[5px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary hover:border-line-strong inline-flex items-center gap-1 text-[10px] font-medium transition-colors disabled:opacity-45 whitespace-nowrap shrink-0"
                  title={`${loopA.toFixed(2)}s – ${loopB.toFixed(2)}s`}
                >
                  <ScanLine className="w-3 h-3 shrink-0" /> A-B
                </button>
              )}
            </div>
          )}

          {onSwitchToWaterfall && (
            <button
              type="button"
              onClick={onSwitchToWaterfall}
              className="h-5 px-1.5 rounded-[5px] border border-line bg-canvas text-ink-secondary hover:text-primary hover:border-primary/50 inline-flex items-center gap-1 text-[10px] transition-colors whitespace-nowrap shrink-0"
              title={t("roll.waterfall")}
            >
              <BarChart2 className="w-3 h-3 shrink-0" /> {t("roll.waterfall")}
            </button>
          )}
          {onSwitchToScore && (
            <button
              type="button"
              onClick={onSwitchToScore}
              className="h-5 px-1.5 rounded-[5px] border border-line bg-canvas text-ink-secondary hover:text-primary hover:border-primary/50 inline-flex items-center gap-1 text-[10px] transition-colors whitespace-nowrap shrink-0"
              title={t("roll.score")}
            >
              <FileMusic className="w-3 h-3 shrink-0" /> {t("roll.score")}
            </button>
          )}

          {isArrangedPreview && onExitArrangePreview && (
            <div className="inline-flex items-center gap-1.5 rounded-[5px] border border-status-warning/50 bg-status-warning/15 px-1.5 h-5 text-[10px] text-status-warning font-semibold shrink-0 whitespace-nowrap">
              <span>{t("roll.arrangePreview")}</span>
              <button type="button" onClick={onExitArrangePreview} className="underline hover:text-ink-primary">
                {t("roll.exitPreview")}
              </button>
            </div>
          )}

          {project && (
            <button
              type="button"
              aria-pressed={showRadar}
              onClick={() => setShowRadar((v) => !v)}
              className={[
                "h-5 px-1.5 rounded-[5px] border border-line bg-canvas inline-flex items-center gap-1 text-[10px] transition-colors shrink-0 whitespace-nowrap",
                showRadar ? "text-status-warning font-semibold" : "text-ink-secondary hover:text-ink-primary",
              ].join(" ")}
              title={`${t("roll.radar")} · ${t("roll.radarFalsePositiveTip")}`}
            >
              <AlertTriangle className="w-3 h-3 shrink-0" />
              {hotspotTotal > 0 && (
                <span className="px-1 rounded bg-status-warning/20 text-status-warning font-mono text-[9px]">
                  {hotspotTotal}
                </span>
              )}
            </button>
          )}
          <div
            className="relative shrink-0"
            onMouseEnter={() => setShowColorLegend(true)}
            onMouseLeave={() => setShowColorLegend(false)}
          >
            <button
              type="button"
              onClick={() => setShowColorLegend((v) => !v)}
              aria-expanded={showColorLegend}
              className="h-5 px-1.5 rounded-[5px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 text-[10px] transition-colors whitespace-nowrap"
              title={t("roll.colorLegendTitle")}
            >
              <HelpCircle className="w-3 h-3 shrink-0" />
              <span className="hidden lg:inline">{t("roll.colorLegendBtn")}</span>
            </button>
          </div>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {onToggleFollowPlayhead && (
            <button
              type="button"
              onClick={onToggleFollowPlayhead}
              aria-pressed={followPlayhead}
              className={[
                "h-6 px-1.5 rounded-[4px] border text-[10px] font-medium inline-flex items-center gap-1 transition-all duration-150 shrink-0",
                followPlayhead
                  ? "border-primary bg-primary/15 text-primary"
                  : "border-line bg-elevated text-ink-secondary hover:text-ink-primary",
              ].join(" ")}
              title={t("roll.centerFollow")}
            >
              <Crosshair className="w-3 h-3 shrink-0" />
              <span className="hidden min-[1440px]:inline">{t("roll.centerFollow")}</span>
            </button>
          )}
          <span className="font-mono text-[10px] tabular-nums text-ink-secondary w-8 text-right shrink-0">
            {currentZoom.toFixed(1)}x
          </span>
          <input
            type="range"
            min={1}
            max={maxZoom}
            step={0.1}
            value={currentZoom}
            onChange={(e) => handleZoomSlider(Number(e.target.value))}
            disabled={maxZoom <= 1.05}
            className="w-16 xl:w-24 accent-primary cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed shrink-0"
            aria-label={t("roll.zoomSliderAria")}
            title={t("roll.zoomSliderTip")}
          />
          <button
            type="button"
            onClick={() => zoom(0.7)}
            className="h-6 w-6 rounded-[4px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary shrink-0"
            title="+"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => zoom(1.4)}
            className="h-6 w-6 rounded-[4px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary shrink-0"
            title="-"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              onChangeView(0, effectiveDuration);
              const h = rollContainerRef.current?.clientHeight || 420;
              setScrollY(centerScrollOnPitch(medianPitch, h));
            }}
            className="h-6 w-6 rounded-[4px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary shrink-0"
            title={t("roll.resetView")}
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* 仅外部导入多轨 MIDI 时显示精简轨切换与一键合并为单轨钢琴（单轨钢琴完全隐藏以省出垂直画布） */}
      {project && isMultiTrack && (
        <div className="px-3 py-1 border-b border-line bg-canvas/70 flex items-center justify-between flex-wrap gap-x-2 gap-y-1 shrink-0">
          <div className="flex items-center flex-wrap gap-1.5 min-w-0">
            <span className="text-[10px] font-medium text-ink-disabled shrink-0">
              {t("roll.multiTrack")}
            </span>
            {project.tracks.map((tr, ti) => {
              const visible = isTrackVisible(ti);
              const isSolo = safeSoloTrack === ti;
              const isAct = safeActiveTrackIdx === ti;
              const dot = tr.color || "#5b9dff";
              return (
                <div
                  key={`${ti}-${tr.name}`}
                  className={[
                    "inline-flex items-center gap-1 rounded-[5px] border px-1.5 h-5 text-[10px] shrink-0 transition-colors",
                    isAct
                      ? "border-primary/70 bg-primary/10 text-ink-primary"
                      : "border-line bg-surface text-ink-secondary",
                    !visible ? "opacity-45" : "",
                  ].join(" ")}
                >
                  <button
                    type="button"
                    onClick={() => setActiveTrackIdx(ti)}
                    className="inline-flex items-center gap-1 hover:text-ink-primary"
                    title={tr.name || `Track ${ti + 1}`}
                  >
                    <span className="h-2 w-2 rounded-full shrink-0" style={{ backgroundColor: dot }} />
                    <span className="max-w-[96px] truncate font-medium">
                      {tr.name || `Track ${ti + 1}`}
                    </span>
                    {tr.is_drum && (
                      <span className="px-1 rounded bg-status-error/15 text-status-error text-[9px]">{t("roll.drumTag")}</span>
                    )}
                    <span className="font-mono tabular-nums text-[9px] text-ink-disabled">
                      {tr.notes.length}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setHiddenTracks((prev) => {
                        const next = new Set(prev);
                        if (next.has(ti)) next.delete(ti);
                        else next.add(ti);
                        return next;
                      })
                    }
                    className="p-0.5 text-ink-disabled hover:text-ink-primary"
                    title={visible ? t("roll.hideTrack") : t("roll.showTrack")}
                  >
                    {visible ? <Eye className="w-2.5 h-2.5" /> : <EyeOff className="w-2.5 h-2.5" />}
                  </button>
                  <button
                    type="button"
                    onClick={() => setSoloTrack((prev) => (prev === ti ? null : ti))}
                    className={[
                      "px-1 rounded text-[9px] font-bold transition-colors",
                      isSolo ? "bg-status-warning text-canvas" : "text-ink-disabled hover:text-ink-primary",
                    ].join(" ")}
                    title="Solo"
                  >
                    S
                  </button>
                </div>
              );
            })}
            {(soloTrack !== null || hiddenTracks.size > 0) && (
              <button
                type="button"
                onClick={() => {
                  setSoloTrack(null);
                  setHiddenTracks(new Set());
                }}
                className="px-1.5 h-5 rounded-[5px] border border-line text-[10px] text-primary hover:bg-primary/10 shrink-0"
              >
                {t("roll.showAllTracks")}
              </button>
            )}
          </div>

          {onMergeTracksToPiano && (
            <button
              type="button"
              onClick={onMergeTracksToPiano}
              title={t("roll.mergeToPianoTip")}
              className="h-5 px-2 rounded-[5px] border border-primary/45 bg-primary/10 text-[10px] font-medium text-primary hover:bg-primary/18 inline-flex items-center gap-1 shrink-0"
            >
              <Layers className="w-2.5 h-2.5" />
              {t("roll.mergeToPiano")}
            </button>
          )}
        </div>
      )}

      {/* 轻量纠错操作提示栏（撤销/重做/删除/移调/Snap 收纳在此，保持主工具栏严格单排） */}
      {toolMode === "edit" && project && (
        <div className="px-2.5 py-1 border-b border-primary/25 bg-primary/10 text-[11px] text-ink-secondary flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1 relative flex-wrap" ref={moreToolsRef}>
            <button
              type="button"
              disabled={!canUndo}
              onClick={onUndo}
              className="h-5 w-5 rounded-[4px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary inline-flex items-center justify-center disabled:opacity-35"
              title={t("roll.undo")}
            >
              <Undo2 className="w-3 h-3" />
            </button>
            <button
              type="button"
              disabled={!canRedo}
              onClick={onRedo}
              className="h-5 w-5 rounded-[4px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary inline-flex items-center justify-center disabled:opacity-35"
              title={t("roll.redo")}
            >
              <Redo2 className="w-3 h-3" />
            </button>
            <button
              type="button"
              disabled={!selectedKeys || selectedKeys.size === 0}
              onClick={onDeleteSelected}
              className="h-5 px-1.5 rounded-[4px] border border-line bg-canvas text-ink-secondary hover:text-status-error inline-flex items-center gap-1 text-[10px] disabled:opacity-35"
              title={`${t("roll.delSel")} (Delete)`}
            >
              <Trash2 className="w-3 h-3" />
              {selectedKeys && selectedKeys.size > 0 ? selectedKeys.size : ""}
            </button>
            {onTransposeTrack && activeTrack && (
              <div className="inline-flex items-center rounded-[4px] border border-line bg-canvas overflow-hidden">
                <span className="px-1.5 text-[9px] text-ink-disabled border-r border-line">
                  {t("roll.transpose")}
                </span>
                {(
                  [
                    { d: -12, lbl: "-12" },
                    { d: -1, lbl: "-1" },
                    { d: 1, lbl: "+1" },
                    { d: 12, lbl: "+12" },
                  ] as const
                ).map((btn) => (
                  <button
                    key={btn.d}
                    type="button"
                    disabled={activeTrack.notes.length === 0}
                    onClick={() => onTransposeTrack(safeActiveTrackIdx, btn.d)}
                    className="h-5 px-1.5 border-r last:border-r-0 border-line font-mono text-[9px] text-ink-secondary hover:text-ink-primary hover:bg-elevated disabled:opacity-40"
                  >
                    {btn.lbl}
                  </button>
                ))}
              </div>
            )}
            {onChangeSnapGrid && (
              <>
                <button
                  type="button"
                  aria-expanded={showMoreTools}
                  onClick={() => setShowMoreTools((v) => !v)}
                  className="h-5 px-1.5 rounded-[4px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary inline-flex items-center gap-0.5 text-[10px]"
                >
                  {t("roll.moreTools")}
                  <ChevronDown className="w-2.5 h-2.5" />
                </button>
                {showMoreTools && (
                  <div
                    onPointerDown={(e) => e.stopPropagation()}
                    className="absolute left-0 top-6 z-30 rounded-[8px] border border-line-strong bg-elevated p-2 shadow-dropdown flex flex-col gap-2 min-w-[164px]"
                  >
                    <div className="flex items-center justify-between gap-2 text-[10px]">
                      <span className="text-ink-secondary shrink-0">Snap</span>
                      <Select
                        size="xs"
                        ariaLabel="Snap grid"
                        value={snapGrid}
                        options={[
                          { value: "off", label: t("roll.snapOff") },
                          { value: "1/16", label: t("roll.snap16") },
                          { value: "1/8", label: t("roll.snap8") },
                        ]}
                        onChange={(v) => onChangeSnapGrid(v as SnapGridOption)}
                        menuMinWidth={100}
                        className="w-24"
                      />
                    </div>
                  </div>
                )}
              </>
            )}
            {savingEdits && <span className="text-[10px] text-primary">{t("common.saving")}</span>}
            {!savingEdits && hasManualEdits && (
              <span className="text-[10px] text-status-warning">{t("roll.editedTag")}</span>
            )}
          </div>
          <div className="flex items-center gap-2 text-[10px] min-w-0">
            <span className="font-semibold text-primary shrink-0">{t("roll.fixGuideLabel")}</span>
            <span className="truncate">{t("roll.fixGuideText")}</span>
          </div>
        </div>
      )}

      {/* Note Canvas */}
      <div
        ref={rollContainerRef}
        data-repair-marks-count={repairMarks.length}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => {
          setHoveredNote(null);
          setHoveredMissed(null);
          setHoveredRepairMarkId(null);
          if (hoverEdgeCursor !== "default") setHoverEdgeCursor("default");
        }}
        onDoubleClick={handleRollDoubleClick}
        {...rollPointerHandlers}
        className={[
          "flex-1 min-h-[180px] relative overflow-hidden touch-none",
          panning
            ? "cursor-grabbing"
            : scrubbing
              ? "cursor-ew-resize"
              : hoveredRepairMarkId
                ? "cursor-pointer"
                : toolMode === "edit" || toolMode === "region"
                  ? hoverEdgeCursor === "ew-resize"
                    ? "cursor-ew-resize"
                    : toolMode === "region"
                      ? "cursor-crosshair"
                      : "cursor-default"
                  : "cursor-pointer",
        ].join(" ")}
      >
        <canvas ref={rollCanvasRef} className="block w-full h-full" />

        {/* 选中音符悬浮迷你快捷工具条 */}
        {toolMode === "edit" && selectedKeys && selectedKeys.size > 0 && (
          <div
            onPointerDown={(e) => e.stopPropagation()}
            className="absolute top-6 left-14 z-20 rounded-[7px] border border-primary/50 bg-surface/95 px-2 py-1 shadow-dropdown flex items-center gap-1 text-[10px]"
          >
            <span className="font-mono tabular-nums text-primary font-semibold px-1">
              {t("roll.selCount", { count: selectedKeys.size })}
            </span>
            <span className="h-3 w-px bg-line mx-0.5" />
            {onDeleteSelected && (
              <button
                type="button"
                onClick={onDeleteSelected}
                className="h-5 px-1.5 rounded bg-canvas border border-line text-ink-secondary hover:text-status-error hover:border-status-error/50"
                title={`${t("roll.delSel")} (Delete)`}
              >
                {t("roll.delShort")}
              </button>
            )}
            {onNudgeSelected && (
              <>
                <button
                  type="button"
                  onClick={() => onNudgeSelected(-12, 0)}
                  className="h-5 px-1.5 rounded bg-canvas border border-line font-mono text-ink-secondary hover:text-ink-primary"
                  title="-12 (Shift+↓)"
                >
                  -12
                </button>
                <button
                  type="button"
                  onClick={() => onNudgeSelected(12, 0)}
                  className="h-5 px-1.5 rounded bg-canvas border border-line font-mono text-ink-secondary hover:text-ink-primary"
                  title="+12 (Shift+↑)"
                >
                  +12
                </button>
              </>
            )}
            {onDuplicateSelected && (
              <button
                type="button"
                onClick={() => onDuplicateSelected(0.25, 0)}
                className="h-5 px-1.5 rounded bg-canvas border border-line text-ink-secondary hover:text-ink-primary inline-flex items-center gap-0.5"
                title={`${t("roll.copyShort")} (Alt+Drag)`}
              >
                <Copy className="w-2.5 h-2.5" /> {t("roll.copyShort")}
              </button>
            )}
          </div>
        )}

        {streamPreview && (
          <div
            onPointerDown={(e) => e.stopPropagation()}
            className="absolute top-3 right-3 z-20 rounded-[8px] border border-primary/50 bg-surface px-3 py-1.5 shadow-dropdown flex items-center gap-2 text-[11px]"
          >
            <span className="h-2 w-2 rounded-full bg-primary animate-pulse shrink-0" />
            <span className="text-ink-primary font-medium">
              {t("roll.ggufStream", { backend: streamPreview.backend || "vulkan" })}
            </span>
            <span className="font-mono tabular-nums text-primary">
              {t("roll.streamMeta", {
                sec: streamPreview.cursorSec.toFixed(1),
                count: streamPreview.totalNotes,
              })}
            </span>
            {streamPreview.onPauseStream && (
              <button
                type="button"
                onClick={streamPreview.onPauseStream}
                className="h-5 px-2 rounded border border-line bg-canvas text-ink-secondary hover:text-status-warning hover:border-status-warning/50 text-[10px]"
              >
                {t("roll.pauseCkpt")}
              </button>
            )}
          </div>
        )}

        {/* 局部重扒确认浮条（按选区位置智能避让：右侧有空贴右侧，右侧不够贴左侧，宽选区停靠右下角，绝不挡住选区音符与顶部时间尺） */}
        {toolMode === "region" && regionSelection && onTranscribeRegion && (() => {
          const regEta = estimateRegionEta(
            regionEngine,
            Math.max(0.5, regionSelection.end - regionSelection.start),
            systemInfo
          );
          const keyColW = 46;
          const plotW = Math.max(1, canvasSize.w - keyColW);
          const safeVd = Math.max(0.01, viewDuration);
          const rx0 = keyColW + ((regionSelection.start - viewStart) / safeVd) * plotW;
          const rx1 = keyColW + ((regionSelection.end - viewStart) / safeVd) * plotW;
          const popupW = 392;
          const popupStyle: React.CSSProperties =
            canvasSize.w - rx1 >= popupW + 18
              ? { left: Math.max(keyColW + 8, Math.round(rx1 + 10)), top: RULER_H + 8 }
              : rx0 - keyColW >= popupW + 18
                ? { left: Math.max(keyColW + 8, Math.round(rx0 - popupW - 10)), top: RULER_H + 8 }
                : { right: 12, bottom: 10 };
          return (
            <div
              onPointerDown={(e) => e.stopPropagation()}
              style={popupStyle}
              className="absolute z-20 w-[min(392px,calc(100%-60px))] rounded-[9px] border border-primary/50 bg-surface px-2.5 py-2 shadow-dropdown flex flex-col gap-1.5 text-[11px]"
            >
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-mono tabular-nums text-ink-primary shrink-0 font-semibold">
                  {regionSelection.start.toFixed(2)}s – {regionSelection.end.toFixed(2)}s (
                  {(regionSelection.end - regionSelection.start).toFixed(2)}s)
                </span>
                <span className="text-[10px] font-mono tabular-nums text-ink-secondary shrink-0">
                  {formatEtaRange(regEta.minSec, regEta.maxSec, locale)}
                </span>
                {onAuditionRegion && (
                  <button
                    type="button"
                    onClick={() => {
                      if (auditioningRegion) onStopAuditionRegion?.();
                      else onAuditionRegion(regionSelection.start, regionSelection.end);
                    }}
                    className={[
                      "h-6 px-2 rounded-[5px] border inline-flex items-center gap-1 shrink-0 transition-colors",
                      auditioningRegion
                        ? "border-primary bg-primary/18 text-primary font-semibold"
                        : "border-line bg-canvas text-ink-primary hover:border-line-strong",
                    ].join(" ")}
                    title={t("roll.regionAdjustHint")}
                  >
                    {auditioningRegion ? (
                      <>
                        <Square className="w-2.5 h-2.5" /> {t("roll.stopAudition")}
                      </>
                    ) : (
                      <>
                        <Volume2 className="w-3 h-3 text-primary" /> {t("roll.auditionRegion")}
                      </>
                    )}
                  </button>
                )}

                <button
                  type="button"
                  onClick={() =>
                    setRegionEngine(
                      repairAdvice.showBoth
                        ? repairAdvice.localBest.engineKey
                        : repairAdvice.theoreticalBest.engineKey
                    )
                  }
                  title={
                    repairAdvice.showBoth
                      ? repairAdvice.localBest.reason
                      : repairAdvice.theoreticalBest.reason
                  }
                  className={[
                    "h-6 px-2 rounded-[5px] border text-[10px] font-medium shrink-0 transition-colors",
                    regionEngine ===
                    (repairAdvice.showBoth
                      ? repairAdvice.localBest.engineKey
                      : repairAdvice.theoreticalBest.engineKey)
                      ? "border-primary bg-primary/18 text-primary font-semibold"
                      : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
                  ].join(" ")}
                >
                  {repairAdvice.showBoth
                    ? t("roll.repairLocalBest", { name: repairAdvice.localBest.label })
                    : t("roll.repairTheoBest", { name: repairAdvice.theoreticalBest.label })}
                </button>
                {repairAdvice.showBoth && (
                  <button
                    type="button"
                    onClick={() => {
                      if (
                        !repairAdvice.theoreticalBest.ready &&
                        regionEngine === repairAdvice.theoreticalBest.engineKey &&
                        onOpenModelsPage
                      ) {
                        onOpenModelsPage(
                          repairAdvice.theoreticalBest.focusModelKey ??
                            repairAdvice.theoreticalBest.engineKey
                        );
                      } else {
                        setRegionEngine(repairAdvice.theoreticalBest.engineKey);
                      }
                    }}
                    title={repairAdvice.theoreticalBest.reason}
                    className={[
                      "h-6 px-2 rounded-[5px] border text-[10px] font-medium shrink-0 transition-colors",
                      regionEngine === repairAdvice.theoreticalBest.engineKey
                        ? "border-status-warning bg-status-warning/15 text-status-warning font-semibold"
                        : "border-status-warning/40 bg-status-warning/10 text-status-warning hover:bg-status-warning/18",
                    ].join(" ")}
                  >
                    {t("roll.repairTheoNeedDl", { name: repairAdvice.theoreticalBest.label })}
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <div className="inline-flex items-center gap-1 flex-1 min-w-0">
                  <span className="text-[10px] text-ink-disabled shrink-0">{t("roll.repairCustomLabel")}</span>
                  <Select
                    size="xs"
                    ariaLabel={t("roll.regionRun")}
                    value={regionEngine}
                    menuMinWidth={210}
                    className="min-w-[130px] flex-1"
                    options={(transcribers.length > 0
                      ? transcribers
                      : [
                          { key: "ensemble_pro", name: "Ensemble Pro" },
                          { key: "transkun", name: "Transkun 2.0" },
                          { key: "aria_amt", name: "Aria-AMT" },
                          { key: "bytedance_hr", name: "ByteDance High-Res" },
                          { key: "muscriptor_large", name: "MuScriptor Large (1.4B)" },
                          { key: "muscriptor_medium", name: "MuScriptor Medium" },
                          { key: "vocal_rmvpe", name: "RMVPE" },
                          { key: "drum_adtof", name: "ADTOF" },
                        ]
                    ).map((tr) => {
                      const tier = getModelTier(tr.key, (tr as TranscriberOption).tier, locale);
                      return {
                        value: tr.key,
                        label: localizeModelTitle(tr.key, tr.name, locale),
                        badge: tier.badge,
                        shortBadge: tier.shortLabel,
                        badgeColor: tier.color,
                        badgeBg: tier.bg,
                        badgeBorder: tier.border,
                        dotColor: tier.color,
                      };
                    })}
                    onChange={(val) => setRegionEngine(val)}
                  />
                </div>
                <button
                  type="button"
                  disabled={regionBusy}
                  onClick={() => {
                    onStopAuditionRegion?.();
                    onTranscribeRegion(regionSelection.start, regionSelection.end, regionEngine);
                    setRegionSelection(null);
                  }}
                  className="h-6 px-2.5 rounded-[5px] bg-primary text-canvas font-semibold hover:opacity-90 disabled:opacity-50 shrink-0"
                >
                  {regionBusy ? t("roll.regionRunning") : t("roll.regionRun")}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onStopAuditionRegion?.();
                    setRegionSelection(null);
                  }}
                  className="h-6 px-2 rounded-[5px] border border-line text-ink-secondary hover:text-ink-primary shrink-0"
                >
                  {t("common.cancel")}
                </button>
              </div>
            </div>
          );
        })()}

        {/* 点击顶部淡黄色时间条后，在其正下方附近弹出的局部撤回气泡 */}
        {openRepairMarkId && (() => {
          const mark = repairMarks.find((m) => m.id === openRepairMarkId);
          if (!mark || viewDuration <= 0) return null;
          const keyColW = 46;
          const plotW = Math.max(1, canvasSize.w - keyColW);
          const midSec = 0.5 * (mark.startSec + mark.endSec);
          const centerX = keyColW + ((midSec - viewStart) / viewDuration) * plotW;
          const popW = 290;
          const leftPx = Math.max(keyColW + 8, Math.min(canvasSize.w - popW - 8, Math.round(centerX - popW / 2)));
          return (
            <div
              data-repair-popover="true"
              onPointerDown={(e) => e.stopPropagation()}
              style={{ left: leftPx, top: RULER_H + 4 }}
              className="absolute z-30 rounded-[8px] border border-status-warning/55 bg-surface px-2.5 py-1.5 shadow-dropdown flex items-center gap-2 text-[11px] max-w-[320px]"
            >
              <div className="min-w-0 flex flex-col leading-tight">
                <span className="font-mono tabular-nums text-[10px] text-status-warning font-semibold">
                  {mark.startSec.toFixed(1)}s – {mark.endSec.toFixed(1)}s ·{" "}
                  {t("roll.repairMarkDelta", { oldCount: mark.oldNoteCount, newCount: mark.newNoteCount })}
                </span>
                <span className="text-[10px] text-ink-secondary truncate">
                  {localizeModelTitle(mark.engine, mark.engine, locale)}
                </span>
              </div>
              {onAuditionRegion && (
                <button
                  type="button"
                  onClick={() => {
                    if (auditioningRegion) onStopAuditionRegion?.();
                    else onAuditionRegion(mark.startSec, mark.endSec);
                  }}
                  className="h-6 px-1.5 rounded-[5px] border border-line bg-canvas text-ink-primary hover:border-line-strong inline-flex items-center gap-1 shrink-0 text-[10px]"
                  title={t("roll.auditionRegion")}
                >
                  {auditioningRegion ? <Square className="w-2.5 h-2.5" /> : <Volume2 className="w-3 h-3 text-primary" />}
                </button>
              )}
              {onRollbackRepairMark && (
                <button
                  type="button"
                  onClick={() => {
                    onStopAuditionRegion?.();
                    setOpenRepairMarkId(null);
                    onRollbackRepairMark(mark.id);
                  }}
                  className="h-6 px-2 rounded-[5px] border border-status-warning/60 bg-status-warning/15 text-status-warning hover:bg-status-warning/25 font-semibold inline-flex items-center gap-1 shrink-0 text-[10px]"
                >
                  <Undo2 className="w-3 h-3" /> {t("roll.repairMarkRollbackBtn")}
                </button>
              )}
              <button
                type="button"
                onClick={() => setOpenRepairMarkId(null)}
                className="h-5 w-5 rounded text-ink-disabled hover:text-ink-primary inline-flex items-center justify-center shrink-0"
                aria-label={t("common.close")}
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          );
        })()}

        {toolMode === "region" && !regionSelection && project && !isMidiOnly && (
          <div className="pointer-events-none absolute top-9 right-3 rounded-[6px] border border-line bg-surface/95 px-2.5 py-1 text-[11px] text-ink-secondary">
            {t("roll.regionHint")}
          </div>
        )}

        {!project && (
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
            <div className="rounded-[8px] border border-line bg-surface/95 px-4 py-2.5 text-[12px] text-ink-secondary shadow-panel">
              {t("roll.emptyHint")}
            </div>
          </div>
        )}
        {hoveredNote && (
          <div
            className="pointer-events-none absolute z-20 rounded-[7px] border border-line-strong bg-surface/95 px-2.5 py-1.5 text-[11px] font-mono tabular-nums text-ink-primary shadow-panel max-w-[280px] space-y-0.5"
            style={{
              left: Math.min(hoveredNote.x + 12, (rollContainerRef.current?.clientWidth ?? 400) - 270),
              top: Math.max(8, hoveredNote.y - 68),
            }}
          >
            <div className="text-audio-midi font-semibold flex items-center gap-1.5">
              <span>
                {pitchName(hoveredNote.note.pitch)} · Vel {hoveredNote.note.velocity}
                {(hoveredNote.note.finger ?? 0) >= 1 && (hoveredNote.note.finger ?? 0) <= 5
                  ? ` · ${t("roll.fingerUnit", { finger: hoveredNote.note.finger ?? 1 })}`
                  : ""}
              </span>
              {(hoveredNote.note.votes ?? 0) > 0 && (
                <span className="text-[10px] text-ink-secondary">
                  · {t("roll.modelConsensus", { count: hoveredNote.note.votes ?? 0 })}
                </span>
              )}
            </div>
            <div className="text-ink-secondary">
              {hoveredNote.note.start.toFixed(3)}s – {hoveredNote.note.end.toFixed(3)}s
            </div>
            {hoveredNote.suspect ? (
              <div
                className={[
                  "mt-0.5 font-sans text-[10px] flex items-start gap-1.5",
                  hoveredNote.suspect.severity === "high"
                    ? "text-status-error"
                    : "text-status-warning",
                ].join(" ")}
              >
                <span
                  className="mt-1 h-2 w-2 rounded-[2px] border shrink-0"
                  style={{
                    borderColor:
                      hoveredNote.suspect.severity === "high"
                        ? "var(--color-status-error)"
                        : "var(--color-status-warning)",
                  }}
                />
                <span>
                  <strong>
                    {hoveredNote.suspect.severity === "high"
                      ? t("roll.legendRedNoteTitle")
                      : t("roll.legendYellowNoteTitle")}
                  </strong>
                  {" · "}
                  {hoveredNote.suspect.reason}
                </span>
              </div>
            ) : hoveredNote.isRepaired ? (
              <div className="mt-0.5 font-sans text-[10px] text-[#facc15] flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-[2px] bg-[#facc15] shrink-0" />
                <span>{t("roll.legendRepairedNoteTitle")}</span>
              </div>
            ) : (
              <div className="mt-0.5 font-sans text-[10px] text-ink-secondary flex items-center gap-1.5">
                <span
                  className="h-2 w-2 rounded-[2px] shrink-0"
                  style={{ backgroundColor: hoveredNote.trackColor || "#5b9dff" }}
                />
                <span>
                  {hoveredNote.trackName && isMultiTrack
                    ? `${t("roll.legendNormalNoteTitle")} (${hoveredNote.trackName})`
                    : t("roll.legendNormalNoteTitle")}
                </span>
              </div>
            )}
          </div>
        )}
        {hoveredMissed && !hoveredNote && (
          <div
            className="pointer-events-none absolute z-20 rounded-[7px] border border-status-error/65 bg-surface/95 px-2.5 py-1.5 text-[11px] text-ink-primary shadow-panel max-w-[290px] space-y-0.5"
            style={{
              left: Math.min(hoveredMissed.x + 12, (rollContainerRef.current?.clientWidth ?? 400) - 280),
              top: Math.max(8, hoveredMissed.y - 68),
            }}
          >
            <div className="font-semibold text-status-error flex items-center gap-1.5">
              <span className="h-2.5 w-3.5 rounded-[2px] border border-dashed border-status-error bg-status-error/20 shrink-0" />
              <span>{t("roll.legendRedDashedTitle")}</span>
              <span className="font-mono">{pitchName(hoveredMissed.region.pitch)}</span>
            </div>
            <div className="font-mono text-[10px] text-ink-secondary tabular-nums">
              {hoveredMissed.region.start.toFixed(2)}s – {hoveredMissed.region.end.toFixed(2)}s
            </div>
            <div className="text-[10px] text-ink-secondary leading-snug">
              {hoveredMissed.region.reason || t("roll.legendRedDashedDesc")}
            </div>
          </div>
        )}
        {showColorLegend && (
          <div
            onMouseEnter={() => setShowColorLegend(true)}
            onMouseLeave={() => setShowColorLegend(false)}
            onPointerDown={(e) => e.stopPropagation()}
            className="absolute top-7 right-3 z-30 w-[300px] rounded-[9px] border border-line-strong bg-elevated/95 px-3 py-2.5 shadow-dropdown text-[11px] space-y-1.5"
          >
            <div className="flex items-center justify-between font-semibold text-ink-primary">
              <span>{t("roll.colorLegendTitle")}</span>
              <button
                type="button"
                onClick={() => setShowColorLegend(false)}
                className="text-ink-disabled hover:text-ink-primary"
                aria-label={t("common.close")}
              >
                <X className="w-3 h-3" />
              </button>
            </div>
            <div className="flex items-start gap-2">
              <span className="mt-1 h-2.5 w-3.5 rounded-[2px] bg-audio-midi shrink-0" />
              <div className="min-w-0 leading-snug">
                <div className="font-medium text-ink-primary">{t("roll.legendNormalNoteTitle")}</div>
                <div className="text-[10px] text-ink-secondary">{t("roll.legendNormalNoteDesc")}</div>
              </div>
            </div>
            <div className="flex items-start gap-2">
              <span className="mt-1 h-2.5 w-3.5 rounded-[2px] bg-[#f5c451] border border-status-warning shrink-0" />
              <div className="min-w-0 leading-snug">
                <div className="font-medium text-status-warning">{t("roll.legendYellowNoteTitle")}</div>
                <div className="text-[10px] text-ink-secondary">{t("roll.legendYellowNoteDesc")}</div>
              </div>
            </div>
            <div className="flex items-start gap-2">
              <span className="mt-1 h-2.5 w-3.5 rounded-[2px] bg-status-error/25 border border-dashed border-status-error shrink-0" />
              <div className="min-w-0 leading-snug">
                <div className="font-medium text-status-error">{t("roll.legendRedDashedTitle")}</div>
                <div className="text-[10px] text-ink-secondary">{t("roll.legendRedDashedDesc")}</div>
              </div>
            </div>
            <div className="flex items-start gap-2">
              <span className="mt-1 h-2.5 w-3.5 rounded-[2px] bg-audio-midi/40 border-[1.5px] border-status-error shrink-0" />
              <div className="min-w-0 leading-snug">
                <div className="font-medium text-status-error">{t("roll.legendRedNoteTitle")}</div>
                <div className="text-[10px] text-ink-secondary">{t("roll.legendRedNoteDesc")}</div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* 参数编辑轨：力度 (Velocity) / CC64 延音踏板 */}
      <div
        ref={pedalContainerRef}
        {...pedalScrub}
        className={[
          "relative h-20 shrink-0 border-t border-line overflow-hidden touch-none",
          panning
            ? "cursor-grabbing"
            : toolMode === "edit"
              ? "cursor-crosshair"
              : scrubbing
                ? "cursor-ew-resize"
                : "cursor-pointer",
        ].join(" ")}
        title={
          toolMode === "edit"
            ? paramLaneMode === "velocity"
              ? t("roll.paramVelTip")
              : t("roll.paramCcTip")
            : t("roll.paramViewTip")
        }
      >
        <canvas ref={pedalCanvasRef} className="block w-full h-full" />
        {/* 左侧 46px 参数模式切换栏 */}
        <div
          className="absolute left-0 top-0 bottom-0 w-[46px] flex flex-col justify-center gap-1 px-1 bg-surface/95 border-r border-line"
          onPointerDown={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            onClick={() => setParamLaneMode("velocity")}
            className={[
              "h-6 rounded-[4px] text-[10px] font-medium transition-colors",
              paramLaneMode === "velocity"
                ? "bg-primary/20 text-primary border border-primary/45"
                : "text-ink-secondary hover:text-ink-primary",
            ].join(" ")}
          >
            {t("roll.velocity")}
          </button>
          <button
            type="button"
            onClick={() => setParamLaneMode("cc64")}
            className={[
              "h-6 rounded-[4px] text-[10px] font-mono transition-colors",
              paramLaneMode === "cc64"
                ? "bg-audio-pedal/20 text-audio-pedal border border-audio-pedal/45"
                : "text-ink-secondary hover:text-ink-primary",
            ].join(" ")}
          >
            CC64
          </button>
        </div>
        {toolMode === "edit" &&
          paramLaneMode === "cc64" &&
          activeTrackCc64Events.length > 0 &&
          onReplaceTrackCc64 &&
          project && (
            <button
              type="button"
              onPointerDown={(e) => e.stopPropagation()}
              onClick={() => onReplaceTrackCc64(safeActiveTrackIdx, [], project)}
              className="absolute right-2 top-1.5 h-5 px-1.5 rounded bg-canvas/90 border border-line text-[10px] text-ink-secondary hover:text-status-error"
              title={t("roll.clearPedal")}
            >
              {t("roll.clearPedal")}
            </button>
          )}
      </div>

      {/* 放大后在底部展示水平视窗平移条 */}
      {isZoomed && (
        <div className="h-6 px-3 border-t border-line bg-surface flex items-center gap-2 text-[10px] text-ink-secondary shrink-0">
          <span className="shrink-0">{t("roll.hScroll")}</span>
          <input
            type="range"
            min={0}
            max={Math.max(0, effectiveDuration - viewDuration)}
            step={0.1}
            value={viewStart}
            onChange={(e) => {
              onManualPan?.();
              onChangeView(Number(e.target.value), viewDuration);
            }}
            className="flex-1 accent-primary cursor-pointer"
            aria-label={t("roll.hScroll")}
          />
          <span className="font-mono tabular-nums shrink-0">
            {viewStart.toFixed(1)}s – {(viewStart + viewDuration).toFixed(1)}s
          </span>
        </div>
      )}
    </div>
  );
};
