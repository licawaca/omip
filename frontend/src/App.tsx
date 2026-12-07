import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import {
  AlertCircle,
  AlertTriangle,
  ArrowUpCircle,
  X,
  Layers,
  Sparkles,
} from "lucide-react";
import { omipClient, isTauriRuntime } from "./api/client";
import {
  checkHardwareOverload,
  formatMissingModelLabel,
  getModelReadinessInfo,
} from "./constants/modelColors";
import { PreflightGuardModal, type PreflightGuardPayload } from "./components/PreflightGuardModal";
import {
  estimateBatchEta,
  estimateRegionEta,
  estimateSeparationEta,
  estimateTranscriptionEta,
  formatEtaRange,
} from "./utils/etaEstimator";
import { evaluateWorkflowPreset, type WorkflowPreset } from "./constants/workflowPresets";
import {
  Button,
  Dropzone,
  WaveLoader,
} from "./components/ui";
import { TopBar, type AppTab } from "./components/TopBar";
import { SongQueueSidebar, type WorkflowMode } from "./components/SongQueueSidebar";
import type { StemExportExt } from "./components/StemExportMenu";
import { WaveformCanvas } from "./components/WaveformCanvas";
import { PianoRollCanvas } from "./components/PianoRollCanvas";
import { WaterfallCanvas } from "./components/WaterfallCanvas";
import { SheetScoreView } from "./components/SheetScoreView";
import {
  PostprocessDrawer,
  DEFAULT_POSTPROCESS_PARAMS,
} from "./components/PostprocessDrawer";
import {
  TransportBar,
  type StemMixerState,
} from "./components/TransportBar";
import { ModelsPage } from "./components/ModelsPage";
import { TasksPage } from "./components/TasksPage";
import { SettingsPage } from "./components/SettingsPage";
import type {
  AppSettings,
  CacheStats,
  FfmpegStatus,
  MidiProject,
  ModelInfo,
  MuScriptorGgufStatus,
  MuScriptorStatus,
  PitchRadarResponse,
  PlayableArrangeParams,
  PlayableArrangeStats,
  PostprocessParams,
  RecommendationPlan,
  RegionRepairMark,
  SongMidiResponse,
  SongRecommendation,
  SongSummary,
  StemPianoDiagnosis,
  SystemInfo,
  TaskRecord,
  UpdateCheckResult,
} from "./types/api";
import { diffRepairedNotes, useMidiEditor } from "./hooks/useMidiEditor";
import { useWorkspaceSession } from "./hooks/useWorkspaceSession";
import { useI18n, type MessageKey } from "./i18n";

export const App: React.FC = () => {
  const { locale, t, syncLocaleFromBackend } = useI18n();
  const [booting, setBooting] = useState(true);
  const [bootError, setBootError] = useState<string | null>(null);
  const [wsConnected, setWsConnected] = useState(false);

  const [activeTab, setActiveTab] = useState<AppTab>("workspace");

  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [songs, setSongs] = useState<SongSummary[]>([]);
  const [selectedSongId, setSelectedSongId] = useState<string | null>(null);

  const [waveformPeaks, setWaveformPeaks] = useState<[number, number][]>([]);
  const [midiData, setMidiData] = useState<SongMidiResponse | null>(null);
  const [radar, setRadar] = useState<PitchRadarResponse | null>(null);
  const [allowedSources, setAllowedSources] = useState<string[]>(["original"]);
  const [sourceDiagnosis, setSourceDiagnosis] = useState<StemPianoDiagnosis | null>(null);

  const [tasks, setTasks] = useState<TaskRecord[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelDir, setModelDir] = useState("");
  const [muscriptorStatus, setMuscriptorStatus] = useState<MuScriptorStatus | null>(null);
  const [ggufStatus, setGgufStatus] = useState<MuScriptorGgufStatus | null>(null);
  const [ffmpegStatus, setFfmpegStatus] = useState<FfmpegStatus | null>(null);
  const [cacheStats, setCacheStats] = useState<CacheStats | null>(null);
  const [updateCheck, setUpdateCheck] = useState<UpdateCheckResult | null>(null);
  const updateCheckRef = useRef<UpdateCheckResult | null>(null);
  updateCheckRef.current = updateCheck;
  const [updateBannerDismissed, setUpdateBannerDismissed] = useState(false);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [downloadingUpdate, setDownloadingUpdate] = useState(false);
  const [updateDownloadProgress, setUpdateDownloadProgress] = useState(0);
  const [updateDownloadStage, setUpdateDownloadStage] = useState("");
  const [readyInstallerPath, setReadyInstallerPath] = useState<string | null>(null);
  const [readyUpdateVersion, setReadyUpdateVersion] = useState<string | null>(null);
  const [installingUpdate, setInstallingUpdate] = useState(false);
  const [updateMsg, setUpdateMsg] = useState<string | null>(null);
  const [updateConfirmOpen, setUpdateConfirmOpen] = useState(false);
  const activeUpdateTaskIdRef = useRef<string | null>(null);

  // 工作区流程控制状态：默认优先「先分轨再转写」，且该模式下禁止原曲直转
  const [activePresetId, setActivePresetId] = useState<string | null>("pop_anime_piano");
  const [workflowMode, setWorkflowMode] = useState<WorkflowMode>("stem_first");
  const [sepModelKey, setSepModelKey] = useState("bs_roformer_hyperace_2stage");
  const [dereverbEnabled, setDereverbEnabled] = useState(false);
  const [transcribeSource, setTranscribeSource] = useState("piano");
  const [transcribeEngine, setTranscribeEngine] = useState("ensemble_pro");
  const [drawerOpen, setDrawerOpen] = useState(true);

  // 播放试听与时间轴（顶部原曲/MIDI 与左下角分轨波形完全独立、互不混用，切换页面不断音）
  const [currentTime, setCurrentTime] = useState(0);
  const [seekNonce, setSeekNonce] = useState(0);
  const [loopA, setLoopA] = useState<number | null>(null);
  const [loopB, setLoopB] = useState<number | null>(null);
  const [mainPlaying, setMainPlaying] = useState(false);
  const [mainPauseNonce, setMainPauseNonce] = useState(0);
  const [stemPlaying, setStemPlaying] = useState(false);
  const [stemPauseNonce, setStemPauseNonce] = useState(0);
  const [lastActivePlayer, setLastActivePlayer] = useState<"main" | "stem">("main");
  const [auditionRange, setAuditionRange] = useState<{ start: number; end: number } | null>(null);
  const [stemMixerBySong, setStemMixerBySong] = useState<
    Record<string, Record<string, StemMixerState>>
  >({});
  const [viewStart, setViewStart] = useState(0);
  const [viewDuration, setViewDuration] = useState(60);
  const [followPlayhead, setFollowPlayhead] = useState(true);

  // 切歌防残影 + 异步竞态保护
  const detailReqIdRef = useRef(0);
  const lastLoadedSongIdRef = useRef<string | null>(null);
  const manualSourceBySongRef = useRef<Record<string, boolean>>({});
  const isScrubbingRef = useRef(false);
  const [mainScrubbing, setMainScrubbing] = useState(false);

  // 交互状态
  const [isDragging, setIsDragging] = useState(false);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [applyingPost, setApplyingPost] = useState(false);
  const [toastError, setToastError] = useState<string | null>(null);
  const [toastErrorAction, setToastErrorAction] = useState<{ label: string; onClick: () => void } | null>(null);
  const [toastInfo, setToastInfo] = useState<string | null>(null);
  const [highlightModelKey, setHighlightModelKey] = useState<string | null>(null);
  const [waitHoldPause, setWaitHoldPause] = useState(false);
  const [recommendationsBySong, setRecommendationsBySong] = useState<
    Record<string, SongRecommendation>
  >({});
  const recommendationsRef = useRef<Record<string, SongRecommendation>>({});
  recommendationsRef.current = recommendationsBySong;
  const [recLoadingSongId, setRecLoadingSongId] = useState<string | null>(null);
  const [preflightGuard, setPreflightGuard] = useState<PreflightGuardPayload | null>(null);
  const [batchAutoPerSong, setBatchAutoPerSong] = useState(false);
  const pendingRegionSnapRef = useRef<
    Map<
      string,
      {
        songId: string;
        startSec: number;
        endSec: number;
        engine: string;
        beforeProject: MidiProject;
        oldNoteCount: number;
      }
    >
  >(new Map());

  // M2 瀑布流、五线谱、伴奏跟弹与可弹奏化适配预览
  const [rollViewMode, setRollViewMode] = useState<"roll" | "waterfall" | "score">("roll");
  const [backingModeBySong, setBackingModeBySong] = useState<Record<string, boolean>>({});
  const [backingBusy, setBackingBusy] = useState(false);
  const [arrangePreview, setArrangePreview] = useState<{
    songId: string;
    project: MidiProject;
    stats: PlayableArrangeStats;
  } | null>(null);
  const [arrangeBusy, setArrangeBusy] = useState(false);

  // M3 多乐器控制 + M4 GGUF 档位 & 实时流式音符预览草稿
  const [instrumentMode, setInstrumentMode] = useState<"piano" | "auto" | "custom">("piano");
  const [selectedInstruments, setSelectedInstruments] = useState<string[]>(["acoustic_piano"]);
  const [ggufVariant, setGgufVariant] = useState<"small" | "medium" | "large">("medium");
  const [streamDraftBySong, setStreamDraftBySong] = useState<
    Record<
      string,
      {
        taskId: string;
        cursorSec: number;
        totalNotes: number;
        backend: string;
        project: MidiProject;
      }
    >
  >({});

  const streamMutableRef = useRef<
    Record<
      string,
      {
        taskId: string;
        cursorSec: number;
        totalNotes: number;
        backend: string;
        project: MidiProject;
        dirty: boolean;
      }
    >
  >({});
  const streamFlushTimerRef = useRef<number | null>(null);

  const selectedSong = useMemo(
    () => songs.find((s) => s.id === selectedSongId) ?? null,
    [songs, selectedSongId]
  );

  const renderingSelectedMidi = useMemo(
    () =>
      tasks.some(
        (t) =>
          t.kind === "render" &&
          (t.song_id === selectedSong?.id || t.meta?.song_id === selectedSong?.id) &&
          (t.status === "running" || t.status === "queued")
      ),
    [tasks, selectedSong?.id]
  );
  const autoRenderAttemptedRef = useRef<Set<string>>(new Set());

  // 固定应用原版深色主题 + 同步全局动效开关
  useEffect(() => {
    document.documentElement.removeAttribute("data-theme");
  }, []);

  useEffect(() => {
    document.documentElement.dataset.reduceMotion = settings?.disable_animations ? "true" : "false";
  }, [settings?.disable_animations]);

  const refreshSongs = useCallback(async () => {
    const res = await omipClient.listSongs();
    setSongs(res.songs);
    setSelectedSongId((prev) => {
      if (prev && res.songs.some((s) => s.id === prev)) return prev;
      return res.songs[0]?.id ?? null;
    });
  }, []);

  const refreshModels = useCallback(async () => {
    const [mRes, ms, gguf] = await Promise.all([
      omipClient.listModels(),
      omipClient.getMuScriptorStatus(),
      omipClient.getMuScriptorGgufStatus().catch(() => null),
    ]);
    setModels(mRes.models);
    setModelDir(mRes.model_dir);
    setMuscriptorStatus(ms);
    if (gguf) setGgufStatus(gguf);
  }, []);

  const refreshCache = useCallback(async () => {
    const c = await omipClient.getCacheStats();
    setCacheStats(c);
  }, []);

  const loadSelectedSongDetails = useCallback(async (song: SongSummary | null) => {
    const reqId = ++detailReqIdRef.current;

    if (!song) {
      lastLoadedSongIdRef.current = null;
      setWaveformPeaks([]);
      setMidiData(null);
      setRadar(null);
      setAllowedSources(["original"]);
      setSourceDiagnosis(null);
      return;
    }

    // 切歌瞬间同步清空旧曲 MIDI 与波形，避免出现旧曲音符短暂停留延迟
    const isNewSong = lastLoadedSongIdRef.current !== song.id;
    if (isNewSong) {
      lastLoadedSongIdRef.current = song.id;
      setWaveformPeaks([]);
      setMidiData(null);
      setRadar(null);
      setAllowedSources(["original"]);
      setSourceDiagnosis(null);
      setFollowPlayhead(true);
      setViewStart(0);
      setViewDuration(Math.max(4, song.duration || 60));
    }

    if (song.is_midi_only) {
      setWaveformPeaks([]);
      setAllowedSources(["original"]);
      setSourceDiagnosis(null);
    } else {
      try {
        const [wf, srcRes] = await Promise.all([
          omipClient.getWaveform(song.id, 1200),
          omipClient.getSources(song.id),
        ]);
        if (reqId !== detailReqIdRef.current) return;

        setWaveformPeaks(wf.peaks);
        setAllowedSources(srcRes.allowed);
        const diag = srcRes.diagnosis ?? null;
        setSourceDiagnosis(diag);

        const nonOriginal = srcRes.allowed.filter((x) => x !== "original");
        const userCustomized = Boolean(manualSourceBySongRef.current[song.id]);
        setTranscribeSource((prev) => {
          if (!userCustomized && diag?.recommended_stem_source && nonOriginal.includes(diag.recommended_stem_source)) {
            return diag.recommended_stem_source;
          }
          if (nonOriginal.includes(prev)) return prev;
          if (diag?.recommended_stem_source && nonOriginal.includes(diag.recommended_stem_source)) {
            return diag.recommended_stem_source;
          }
          if (srcRes.recommended && srcRes.recommended !== "original" && nonOriginal.includes(srcRes.recommended)) {
            return srcRes.recommended;
          }
          return nonOriginal[0] ?? "original";
        });
      } catch (err) {
        if (reqId !== detailReqIdRef.current) return;
        setToastError(err instanceof Error ? err.message : "读取波形或音源列表失败");
      }
    }

    if (song.has_midi) {
      try {
        const [midi, radarRes] = await Promise.all([
          omipClient.getMidi(song.id),
          omipClient.getPitchRadar(song.id).catch(() => null),
        ]);
        if (reqId !== detailReqIdRef.current) return;
        setMidiData(midi);
        setRadar(radarRes);
      } catch {
        if (reqId !== detailReqIdRef.current) return;
        setMidiData(null);
        setRadar(null);
      }
    } else {
      setMidiData(null);
      setRadar(null);
    }

    if (!song.is_midi_only && !recommendationsRef.current[song.id]) {
      setRecLoadingSongId(song.id);
      void omipClient
        .getSongRecommendation(song.id)
        .then((rec) => {
          setRecommendationsBySong((prev) => ({ ...prev, [song.id]: rec }));
        })
        .catch(() => {})
        .finally(() => {
          setRecLoadingSongId((cur) => (cur === song.id ? null : cur));
        });
    }
  }, []);

  const showToastError = useCallback(
    (msg: string, action?: { label: string; onClick: () => void } | null) => {
      setToastError(msg);
      setToastErrorAction(action ?? null);
    },
    []
  );

  const openModelsForKey = useCallback((key?: string | null) => {
    setHighlightModelKey(key ?? null);
    setActiveTab("models");
  }, []);

  const currentTierLabel = useCallback(() => {
    const gpu = systemInfo?.gpu;
    if (!gpu?.available) return t("nav.cpuFallback");
    const rawTier =
      typeof gpu.tier === "string"
        ? gpu.tier
        : typeof gpu.tier?.tier === "string"
          ? gpu.tier.tier
          : "cpu";
    return `${gpu.name || "GPU"} (${rawTier.toUpperCase()})`;
  }, [systemInfo, t]);

  const applyRecommendationPlan = useCallback(
    (plan: RecommendationPlan, kind: "hardware_match" | "best_quality") => {
      setActivePresetId(null);
      setWorkflowMode(plan.workflow_mode);
      setSepModelKey(plan.sep_model);
      setDereverbEnabled(Boolean(plan.dereverb));
      setTranscribeEngine(plan.transcribe_engine);
      if (
        plan.gguf_variant === "small" ||
        plan.gguf_variant === "medium" ||
        plan.gguf_variant === "large"
      ) {
        setGgufVariant(plan.gguf_variant);
      }
      if (plan.workflow_mode === "stem_first") {
        const nonOrig = allowedSources.filter((s) => s !== "original");
        if (nonOrig.length > 0 && !nonOrig.includes(transcribeSource)) {
          setTranscribeSource(nonOrig[0]);
        }
      }
      const label =
        kind === "hardware_match" ? t("advisor.btnHardwareMatch") : t("advisor.btnBestQuality");
      setToastInfo(t("advisor.appliedToast", { label }));
    },
    [allowedSources, transcribeSource, t]
  );

  const openMissingModelsGuard = useCallback(
    (actionLabel: string, missingKeys: string[], focusKey?: string) => {
      const uniq = Array.from(new Set(missingKeys.filter(Boolean)));
      const labels = uniq.map((k) => formatMissingModelLabel(k, locale, models));
      setPreflightGuard({
        kind: "missing",
        actionLabel,
        missingLabels: labels.length > 0 ? labels : [actionLabel],
        focusModelKey: focusKey ?? uniq[0] ?? "",
      });
    },
    [locale, models]
  );

  const handleApplyWorkflowPreset = useCallback(
    (preset: WorkflowPreset, switchToWorkspace = false) => {
      const ev = evaluateWorkflowPreset(preset, models, muscriptorStatus, ggufStatus);
      setActivePresetId(preset.id);
      setWorkflowMode(preset.workflowMode);
      setSepModelKey(preset.sepModelKey);
      setDereverbEnabled(preset.dereverb);
      setTranscribeEngine(ev.resolvedEngine);
      if (preset.instrumentMode) {
        setInstrumentMode(preset.instrumentMode);
      }
      if (preset.ggufVariant) {
        setGgufVariant(preset.ggufVariant);
      }
      if (preset.workflowMode === "stem_first") {
        const nonOrig = allowedSources.filter((s) => s !== "original");
        if (nonOrig.length > 0 && !nonOrig.includes(transcribeSource)) {
          setTranscribeSource(nonOrig[0]);
        }
      }
      if (switchToWorkspace) {
        setActiveTab("workspace");
      }
      const presetTitle = t(`preset.${preset.id}.title` as MessageKey);
      if (ev.missingModels.length > 0) {
        setToastInfo(t("app.presetToastMiss", { name: presetTitle, count: ev.missingModels.length }));
      } else {
        setToastInfo(t("app.presetToastOk", { name: presetTitle }));
      }
    },
    [models, muscriptorStatus, ggufStatus, allowedSources, transcribeSource, t]
  );

  useEffect(() => {
    if (!toastInfo) return;
    const timerId = window.setTimeout(() => setToastInfo(null), 3600);
    return () => window.clearTimeout(timerId);
  }, [toastInfo]);

  useEffect(() => {
    setWaitHoldPause(false);
  }, [selectedSongId, rollViewMode]);

  useEffect(() => {
    return () => {
      if (streamFlushTimerRef.current !== null) {
        window.clearTimeout(streamFlushTimerRef.current);
        streamFlushTimerRef.current = null;
      }
    };
  }, []);

  const selectedSongStemSig =
    selectedSong?.stems.map((s) => `${s.key}:${s.media_url ?? ""}`).join("|") ?? "";

  useEffect(() => {
    void loadSelectedSongDetails(selectedSong);
  }, [
    selectedSong?.id,
    selectedSong?.has_midi,
    selectedSong?.note_count,
    selectedSong?.sep_model,
    selectedSong?.has_hand_split,
    selectedSong?.chord_count,
    selectedSong?.time_signature,
    selectedSongStemSig,
    loadSelectedSongDetails,
  ]);

  // 重启恢复工程后若曲目有 MIDI 但试听 WAV 缺失（例如旧缓存失效/未合成），自动后台补渲一次以保播放有声
  useEffect(() => {
    const sid = selectedSong?.id;
    if (!sid) return;
    const needBothReset = Boolean(
      selectedSong.hand_render_mode && selectedSong.hand_render_mode !== "both"
    );
    if (selectedSong.rendered_url && !needBothReset) {
      autoRenderAttemptedRef.current.delete(sid);
      return;
    }
    if (!selectedSong.has_midi || renderingSelectedMidi) return;
    if (autoRenderAttemptedRef.current.has(sid)) return;
    autoRenderAttemptedRef.current.add(sid);
    void omipClient
      .renderSongMidi(sid, settings?.soundfont || undefined, "both", false)
      .then((res) => {
        if (res.cached && res.song) {
          setSongs((prev) => prev.map((s) => (s.id === res.song!.id ? res.song! : s)));
        } else if (res.task) {
          const t = res.task;
          setTasks((prev) => [t, ...prev.filter((x) => x.id !== t.id)]);
        }
      })
      .catch((err) => {
        setToastError(err instanceof Error ? err.message : "自动补渲 MIDI 试听失败");
      });
  }, [
    selectedSong?.id,
    selectedSong?.has_midi,
    selectedSong?.rendered_url,
    selectedSong?.hand_render_mode,
    renderingSelectedMidi,
    settings?.soundfont,
  ]);

  // 切歌时将顶部主走带游标归零、清 A-B 循环并暂停双侧播放器
  useEffect(() => {
    setCurrentTime(0);
    setLoopA(null);
    setLoopB(null);
    setMainPlaying(false);
    setStemPlaying(false);
    setAuditionRange(null);
    setLastActivePlayer("main");
    setFollowPlayhead(true);
    setArrangePreview(null);
  }, [selectedSongId]);

  const handleProjectCommitted = useCallback(
    (nextProj: MidiProject, manualEdits: boolean, renderTask?: TaskRecord | null) => {
      setMidiData((prev) =>
        prev
          ? { ...prev, has_manual_edits: manualEdits, project: nextProj }
          : null
      );
      setSongs((prev) =>
        prev.map((s) =>
          s.id === selectedSongId
            ? {
                ...s,
                has_midi: true,
                note_count: nextProj.note_count,
                has_manual_edits: manualEdits,
              }
            : s
        )
      );
      if (renderTask) {
        setTasks((prev) => [renderTask, ...prev.filter((t) => t.id !== renderTask.id)]);
      }
      if (selectedSongId) {
        void omipClient
          .getPitchRadar(selectedSongId)
          .then((r) => setRadar(r))
          .catch(() => {});
      }
    },
    [selectedSongId]
  );

  const handleRenderScheduled = useCallback(
    (task: TaskRecord | null, cachedSong?: SongSummary) => {
      if (cachedSong) {
        setSongs((prev) => prev.map((s) => (s.id === cachedSong.id ? cachedSong : s)));
      }
      if (task) {
        setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
      }
    },
    []
  );

  const midiEditor = useMidiEditor({
    songId: selectedSongId,
    project: midiData?.project ?? null,
    hasManualEdits: Boolean(midiData?.has_manual_edits ?? selectedSong?.has_manual_edits),
    handMode: "both",
    soundfont: settings?.soundfont,
    onProjectCommitted: handleProjectCommitted,
    onRenderScheduled: handleRenderScheduled,
    onError: setToastError,
  });
  const midiEditorRef = useRef(midiEditor);
  midiEditorRef.current = midiEditor;
  const tRef = useRef(t);
  tRef.current = t;

  useWorkspaceSession(async () => {
    try {
      const [sys, tRes] = await Promise.all([
        omipClient.getSystemInfo(),
        omipClient.listTasks(),
        refreshSongs(),
      ]);
      setSystemInfo(sys);
      setTasks(tRes.tasks);
    } catch {
      // ignore transient reconnect sync errors
    }
  });

  // 播放期间（且处于缩放视窗、非拖拽中）自动保持进度线居中、MIDI 音轨与波形向左平滑滚动
  useEffect(() => {
    if (!mainPlaying || !followPlayhead || !selectedSong || isScrubbingRef.current) return;
    const effDur = Math.max(selectedSong.duration || 0, midiData?.project?.duration ?? 0, 1);
    if (viewDuration >= effDur - 0.15) {
      if (viewStart > 0.01) setViewStart(0);
      return;
    }
    const targetStart = Math.min(
      Math.max(0, effDur - viewDuration),
      Math.max(0, currentTime - viewDuration / 2)
    );
    if (Math.abs(targetStart - viewStart) > 0.01) {
      setViewStart(targetStart);
    }
  }, [mainPlaying, followPlayhead, selectedSong, midiData, currentTime, viewDuration, viewStart]);

  const syncDownloadedInstallerReady = useCallback(async (fallbackVersion?: string | null) => {
    try {
      const st = await omipClient.getUpdateStatus();
      if (st.ready && st.installer_path) {
        setReadyInstallerPath(st.installer_path);
        setReadyUpdateVersion(st.version ?? fallbackVersion ?? null);
        setDownloadingUpdate(false);
        setUpdateDownloadProgress(1);
        setUpdateMsg("新版本已完成下载与 Ed25519 验签，可随时立即更新。");
        setUpdateConfirmOpen(true);
        return true;
      }
    } catch {
      // 忽略瞬态错误
    }
    return false;
  }, []);

  // 初始化连接、WebSocket 监听与开机静默自动检查更新
  useEffect(() => {
    let unsubWs: (() => void) | null = null;
    let unlistenDrag: (() => void) | null = null;

    const boot = async () => {
      try {
        await omipClient.init();
        const [sys, cfg, sRes, tRes, mRes, ms, cRes] = await Promise.all([
          omipClient.getSystemInfo(),
          omipClient.getSettings(),
          omipClient.listSongs(),
          omipClient.listTasks(),
          omipClient.listModels(),
          omipClient.getMuScriptorStatus(),
          omipClient.getCacheStats(),
        ]);

        setSystemInfo(sys);
        if (sys.ffmpeg) setFfmpegStatus(sys.ffmpeg);
        if (sys.muscriptor_gguf) setGgufStatus(sys.muscriptor_gguf);
        setSettings(cfg);
        syncLocaleFromBackend(cfg.language);
        if (cfg.separation_model) setSepModelKey(cfg.separation_model);
        if (cfg.transcription_engine) setTranscribeEngine(cfg.transcription_engine);
        setSongs(sRes.songs);
        if (sRes.songs[0]) setSelectedSongId(sRes.songs[0].id);
        setTasks(tRes.tasks);
        setModels(mRes.models);
        setModelDir(mRes.model_dir);
        setMuscriptorStatus(ms);
        setCacheStats(cRes);
        setBooting(false);

        if (cfg.auto_check_update !== false) {
          void omipClient
            .checkUpdate()
            .then((res) => {
              if (res.available) {
                setUpdateCheck(res);
              }
            })
            .catch(() => {});
        }

        unsubWs = omipClient.connectWs(
          (ev) => {
            if (ev.type === "auth_ok") {
              setTasks(ev.tasks);
            } else if (ev.type === "task_added") {
              setTasks((prev) => [ev.task, ...prev.filter((tk) => tk.id !== ev.task.id)]);
              } else if (ev.type === "task_updated") {
              setTasks((prev) => {
                const idx = prev.findIndex((tk) => tk.id === ev.task.id);
                if (idx === -1) return [ev.task, ...prev];
                const next = [...prev];
                next[idx] = ev.task;
                return next;
              });
              if (ev.task.kind === "update_download") {
                activeUpdateTaskIdRef.current = ev.task.id;
                setDownloadingUpdate(true);
                setUpdateDownloadProgress(ev.task.progress ?? 0);
                setUpdateDownloadStage(ev.task.stage || "...");
              }
            } else if (ev.type === "task_finished") {
              setTasks((prev) => {
                const idx = prev.findIndex((tk) => tk.id === ev.task.id);
                if (idx === -1) return [ev.task, ...prev];
                const next = [...prev];
                next[idx] = ev.task;
                return next;
              });
              if (ev.task.kind === "update_download") {
                activeUpdateTaskIdRef.current = null;
                setDownloadingUpdate(false);
                if (ev.task.status === "succeeded") {
                  void syncDownloadedInstallerReady(updateCheckRef.current?.latest_version ?? null);
                } else {
                  const errMsg =
                    ev.task.error ||
                    (ev.task.status === "cancelled" ? "更新下载已取消" : "更新下载或验签失败");
                  setUpdateMsg(errMsg);
                  setToastError(errMsg);
                }
              } else if (ev.task.status === "succeeded") {
                if (ev.task.kind === "ffmpeg_install") {
                  void omipClient
                    .getFfmpegStatus()
                    .then((ff) => {
                      setFfmpegStatus(ff);
                      setToastInfo("FFmpeg (LGPL) 安装完成，音视频功能已就绪");
                    })
                    .catch(() => {});
                }
                const finishedSongId = ev.task.song_id;
                const finishedTaskId = ev.task.id;
                const pendingRepairSnap =
                  ev.task.kind === "transcribe_region"
                    ? pendingRegionSnapRef.current.get(finishedTaskId) ?? null
                    : null;
                if (pendingRepairSnap) {
                  pendingRegionSnapRef.current.delete(finishedTaskId);
                }
                if (
                  ev.task.kind === "separate" ||
                  ev.task.kind === "transcribe" ||
                  ev.task.kind === "transcribe_region" ||
                  ev.task.kind === "batch"
                ) {
                  void omipClient
                    .getSystemInfo()
                    .then((sys) => setSystemInfo(sys))
                    .catch(() => {});
                }
                if (ev.task.kind === "transcribe" && finishedSongId && lastLoadedSongIdRef.current === finishedSongId) {
                  midiEditorRef.current.clearRepairMarks();
                }
                void Promise.all([
                  refreshSongs(),
                  refreshModels(),
                  refreshCache(),
                  finishedSongId && lastLoadedSongIdRef.current === finishedSongId
                    ? omipClient
                        .getMidi(finishedSongId)
                        .then((midi) => {
                          if (lastLoadedSongIdRef.current === finishedSongId) {
                            if (pendingRepairSnap && pendingRepairSnap.songId === finishedSongId) {
                              const { startSec, endSec, engine: repEngine, beforeProject } = pendingRepairSnap;
                              const trackIdx = 0;
                              const beforeTr = beforeProject.tracks[trackIdx];
                              const afterTr = midi.project.tracks[trackIdx];
                              const beforeNotes = (beforeTr?.notes ?? [])
                                .filter((n) => n.start >= startSec && n.start <= endSec)
                                .map((n) => ({ ...n }));
                              const beforeCcs = (beforeTr?.control_changes ?? [])
                                .filter((c) => c.time >= startSec && c.time <= endSec)
                                .map((c) => ({ ...c }));
                              const afterNotesInWin = (afterTr?.notes ?? []).filter(
                                (n) => n.start >= startSec && n.start <= endSec
                              );
                              const changedNotes = diffRepairedNotes(beforeNotes, afterNotesInWin);
                              const mark: RegionRepairMark = {
                                id: `${finishedTaskId}-${Date.now()}`,
                                songId: finishedSongId,
                                startSec,
                                endSec,
                                engine: repEngine,
                                trackIndex: trackIdx,
                                oldNoteCount: pendingRepairSnap.oldNoteCount,
                                newNoteCount: afterNotesInWin.length,
                                beforeNotes,
                                beforeCcs,
                                changedNotes,
                                createdAt: Date.now(),
                              };
                              midiEditorRef.current.applyExternalProject(
                                midi.project,
                                beforeProject,
                                mark
                              );
                              midiEditorRef.current.setToolMode("view");
                              setToastInfo(
                                tRef.current("roll.repairMarkDoneToast", {
                                  start: startSec.toFixed(1),
                                  end: endSec.toFixed(1),
                                })
                              );
                              void omipClient
                                .getPitchRadar(finishedSongId)
                                .then((r) => setRadar(r))
                                .catch(() => {});
                            } else {
                              setMidiData(midi);
                            }
                          }
                        })
                        .catch(() => {})
                    : Promise.resolve(),
                ]).finally(() => {
                  if (finishedSongId) {
                    const curBuf = streamMutableRef.current[finishedSongId];
                    if (curBuf && curBuf.taskId === finishedTaskId) {
                      delete streamMutableRef.current[finishedSongId];
                    }
                    setStreamDraftBySong((prev) => {
                      const cur = prev[finishedSongId];
                      if (!cur || cur.taskId !== finishedTaskId) return prev;
                      const next = { ...prev };
                      delete next[finishedSongId];
                      return next;
                    });
                  }
                });
              } else if (ev.task.status === "cancelled" && ev.task.song_id) {
                const cancelledSongId = ev.task.song_id;
                const curBuf = streamMutableRef.current[cancelledSongId];
                if (curBuf && curBuf.taskId === ev.task.id) {
                  delete streamMutableRef.current[cancelledSongId];
                }
                setStreamDraftBySong((prev) => {
                  const cur = prev[cancelledSongId];
                  if (!cur || cur.taskId !== ev.task.id) return prev;
                  const next = { ...prev };
                  delete next[cancelledSongId];
                  return next;
                });
              } else if (ev.task.status === "failed" && ev.task.error) {
                if (ev.task.song_id) {
                  const failedSongId = ev.task.song_id;
                  const curBuf = streamMutableRef.current[failedSongId];
                  if (curBuf && curBuf.taskId === ev.task.id) {
                    delete streamMutableRef.current[failedSongId];
                  }
                  setStreamDraftBySong((prev) => {
                    const cur = prev[failedSongId];
                    if (!cur || cur.taskId !== ev.task.id) return prev;
                    const next = { ...prev };
                    delete next[failedSongId];
                    return next;
                  });
                }
                setToastError(`${ev.task.title} 失败：${ev.task.error}`);
              }
            } else if (ev.type === "transcribe_stream_notes") {
              const PALETTE = [
                "#5b9dff",
                "#f5c451",
                "#34d399",
                "#fb923c",
                "#38bdf8",
                "#e87979",
              ];
              let buf = streamMutableRef.current[ev.song_id];
              if (!buf || buf.taskId !== ev.task_id) {
                buf = {
                  taskId: ev.task_id,
                  cursorSec: ev.cursor_sec,
                  totalNotes: ev.total_notes,
                  backend: ev.backend,
                  dirty: true,
                  project: {
                    name: "流式预览",
                    tempo: 120,
                    ticks_per_beat: 480,
                    duration: ev.cursor_sec,
                    note_count: 0,
                    tracks: [],
                  },
                };
                streamMutableRef.current[ev.song_id] = buf;
              }
              let tr = buf.project.tracks.find(
                (t) =>
                  t.name === ev.track &&
                  t.program === ev.program &&
                  Boolean(t.is_drum) === Boolean(ev.is_drum)
              );
              if (!tr) {
                const color = ev.is_drum
                  ? "#e87979"
                  : PALETTE[buf.project.tracks.length % PALETTE.length];
                tr = {
                  name: ev.track,
                  program: ev.program,
                  is_drum: ev.is_drum,
                  source: "muscriptor_gguf",
                  color,
                  notes: [],
                  control_changes: [],
                };
                buf.project.tracks.push(tr);
              }
              for (const n of ev.notes) {
                tr.notes.push({
                  start: n.start,
                  end: n.end,
                  pitch: n.pitch,
                  velocity: n.velocity,
                  votes: 1,
                  confidence: 1,
                });
              }
              buf.cursorSec = Math.max(buf.cursorSec, ev.cursor_sec);
              buf.totalNotes = ev.total_notes;
              buf.backend = ev.backend;
              buf.project.duration = Math.max(buf.project.duration, buf.cursorSec);
              buf.project.note_count = buf.project.tracks.reduce(
                (acc, t) => acc + t.notes.length,
                0
              );
              buf.dirty = true;

              if (streamFlushTimerRef.current === null) {
                streamFlushTimerRef.current = window.setTimeout(() => {
                  streamFlushTimerRef.current = null;
                  setStreamDraftBySong(() => {
                    const out: typeof streamDraftBySong = {};
                    for (const [sid, entry] of Object.entries(streamMutableRef.current)) {
                      out[sid] = {
                        taskId: entry.taskId,
                        cursorSec: entry.cursorSec,
                        totalNotes: entry.totalNotes,
                        backend: entry.backend,
                        project: {
                          ...entry.project,
                          tracks: entry.project.tracks.map((t) => ({ ...t })),
                        },
                      };
                      entry.dirty = false;
                    }
                    return out;
                  });
                }, 90);
              }
            } else if (ev.type === "task_rejected") {
              setToastError(ev.reason || "任务被拒绝");
            } else if (ev.type === "log_message") {
              setLogs((prev) => [...prev.slice(-240), `[${ev.level}] ${ev.message}`]);
            }
          },
          (connected) => setWsConnected(connected)
        );
      } catch (err) {
        setBootError(err instanceof Error ? err.message : "连接 AI 后端失败");
        setBooting(false);
      }
    };

    void boot();

    if (isTauriRuntime()) {
      void getCurrentWebview()
        .onDragDropEvent((event) => {
          if (event.payload.type === "enter" || event.payload.type === "over") {
            setIsDragging(true);
          } else if (event.payload.type === "leave") {
            setIsDragging(false);
          } else if (event.payload.type === "drop") {
            setIsDragging(false);
            const dropped = event.payload.paths;
            if (dropped && dropped.length > 0) {
              void handleImportPaths(dropped);
            }
          }
        })
        .then((fn) => {
          unlistenDrag = fn;
        });
    }

    return () => {
      unsubWs?.();
      unlistenDrag?.();
    };
  }, [refreshSongs, refreshModels, refreshCache]);

  const handleImportPaths = async (paths: string[]) => {
    if (paths.length === 0) return;
    setImporting(true);
    setImportError(null);
    try {
      const res = await omipClient.importSongs(paths);
      await refreshSongs();
      if (res.songs[0]) {
        setSelectedSongId(res.songs[0].id);
      }
      const warnings: string[] = [];
      if (res.skipped && res.skipped.length > 0) {
        warnings.push(`跳过 ${res.skipped.length} 首重复文件`);
      }
      if (res.errors && res.errors.length > 0) {
        const firstErr = res.errors[0].error;
        warnings.push(`${res.errors.length} 个文件导入失败（${firstErr}）`);
      }
      if (warnings.length > 0) {
        setToastError(warnings.join("；"));
      }
      setActiveTab("workspace");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "导入音频失败";
      setImportError(msg);
      setToastError(msg);
    } finally {
      setImporting(false);
    }
  };

  const handlePickFiles = async () => {
    const paths = await omipClient.pickAudioFiles();
    if (paths.length > 0) {
      await handleImportPaths(paths);
    }
  };

  const handleRemoveSong = async (songId: string) => {
    try {
      await omipClient.deleteSong(songId);
      await refreshSongs();
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "移除曲目失败");
    }
  };

  const handleSeparate = async (overrideModelKey?: string, bypassOverload = false) => {
    if (!selectedSong) return;
    const targetSepKey = overrideModelKey || sepModelKey;
    const missingKeys: string[] = [];
    let focusKey: string | undefined;
    if (dereverbEnabled) {
      const drCheck = getModelReadinessInfo(
        "sep",
        "dereverb_mel_band_roformer",
        models,
        muscriptorStatus,
        ggufStatus,
        locale
      );
      if (!drCheck.ready) {
        missingKeys.push(...(drCheck.missingKeys ?? ["dereverb_mel_band_roformer"]));
        focusKey = focusKey ?? drCheck.focusModelKey ?? "dereverb_mel_band_roformer";
      }
    }
    const sepCheck = getModelReadinessInfo(
      "sep",
      targetSepKey,
      models,
      muscriptorStatus,
      ggufStatus,
      locale
    );
    if (!sepCheck.ready) {
      missingKeys.push(...(sepCheck.missingKeys ?? [targetSepKey]));
      focusKey = focusKey ?? sepCheck.focusModelKey ?? targetSepKey;
    }
    if (missingKeys.length > 0) {
      openMissingModelsGuard(t("sidebar.btnSeparate"), missingKeys, focusKey);
      return;
    }

    if (!bypassOverload) {
      const overload = checkHardwareOverload({
        kind: "sep",
        key: targetSepKey,
        systemInfo,
        separationModels: systemInfo?.separation_models,
        dereverb: dereverbEnabled,
      });
      if (overload.overloaded || overload.severeRamRisk) {
        const eta = estimateSeparationEta(
          targetSepKey,
          selectedSong.duration,
          systemInfo,
          dereverbEnabled,
          true
        );
        const hwMatch = recommendationsBySong[selectedSong.id]?.hardware_match;
        setPreflightGuard({
          kind: "overload",
          actionLabel: t("sidebar.btnSeparate"),
          currentTierLabel: currentTierLabel(),
          requiredTierLabel: overload.requiredTier.toUpperCase(),
          etaText: formatEtaRange(eta.minSec, eta.maxSec, locale),
          severeRamRisk: overload.severeRamRisk,
          freeRamGib: overload.freeRamGib,
          vulkanTip: overload.vulkanTip,
          hasHardwareMatch: Boolean(hwMatch),
          onUseHardwareMatch: hwMatch
            ? () => applyRecommendationPlan(hwMatch, "hardware_match")
            : undefined,
          onForceSafeRun: () => void handleSeparate(overrideModelKey, true),
        });
        return;
      }
    }

    if (overrideModelKey && overrideModelKey !== sepModelKey) {
      setSepModelKey(overrideModelKey);
    }
    manualSourceBySongRef.current[selectedSong.id] = false;
    try {
      const { task } = await omipClient.separateSong(
        selectedSong.id,
        targetSepKey,
        undefined,
        dereverbEnabled,
        bypassOverload
      );
      setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
    } catch (err) {
      showToastError(err instanceof Error ? err.message : "提交分轨任务失败");
    }
  };

  const handleToggleDereverb = (next: boolean) => {
    if (next) {
      const drCheck = getModelReadinessInfo(
        "sep",
        "dereverb_mel_band_roformer",
        models,
        muscriptorStatus,
        ggufStatus
      );
      if (!drCheck.ready) {
        showToastError(
          "开启「去混响预处理」需先下载 Mel-Band RoFormer 去混响模型（约 871 MB）。",
          { label: "去下载", onClick: () => openModelsForKey("dereverb_mel_band_roformer") }
        );
        return;
      }
    }
    setDereverbEnabled(next);
  };

  const resolvedMuscriptorInstruments = useMemo(() => {
    if (instrumentMode === "auto") return [];
    if (instrumentMode === "custom") {
      return selectedInstruments.length > 0 ? selectedInstruments : ["acoustic_piano"];
    }
    return ["acoustic_piano"];
  }, [instrumentMode, selectedInstruments]);

  const handleToggleInstrument = (instKey: string) => {
    setSelectedInstruments((prev) =>
      prev.includes(instKey) ? prev.filter((k) => k !== instKey) : [...prev, instKey]
    );
  };

  const handleBatchProcess = async (
    songIds: string[],
    mode: "separate" | "transcribe" | "separate_and_transcribe",
    bypassOverload = false
  ) => {
    if (songIds.length === 0) return;
    const missingKeys: string[] = [];
    let focusKey: string | undefined;
    if (dereverbEnabled) {
      const drCheck = getModelReadinessInfo(
        "sep",
        "dereverb_mel_band_roformer",
        models,
        muscriptorStatus,
        ggufStatus,
        locale
      );
      if (!drCheck.ready) {
        missingKeys.push(...(drCheck.missingKeys ?? ["dereverb_mel_band_roformer"]));
        focusKey = focusKey ?? drCheck.focusModelKey ?? "dereverb_mel_band_roformer";
      }
    }
    if (mode !== "transcribe") {
      const sepCheck = getModelReadinessInfo("sep", sepModelKey, models, muscriptorStatus, ggufStatus, locale);
      if (!sepCheck.ready) {
        missingKeys.push(...(sepCheck.missingKeys ?? [sepModelKey]));
        focusKey = focusKey ?? sepCheck.focusModelKey ?? sepModelKey;
      }
    }
    if (mode !== "separate") {
      const transCheck = getModelReadinessInfo(
        "trans",
        transcribeEngine,
        models,
        muscriptorStatus,
        ggufStatus,
        locale
      );
      if (!transCheck.ready) {
        missingKeys.push(...(transCheck.missingKeys ?? [transcribeEngine]));
        focusKey = focusKey ?? transCheck.focusModelKey ?? transcribeEngine;
      }
    }
    if (missingKeys.length > 0) {
      openMissingModelsGuard(t("sidebar.batchAll"), missingKeys, focusKey);
      return;
    }

    if (!bypassOverload) {
      const sepOver =
        mode !== "transcribe"
          ? checkHardwareOverload({
              kind: "sep",
              key: sepModelKey,
              systemInfo,
              separationModels: systemInfo?.separation_models,
              dereverb: dereverbEnabled,
            })
          : { overloaded: false, severeRamRisk: false, requiredTier: "cpu", vulkanTip: false, freeRamGib: 0 };
      const trOver =
        mode !== "separate"
          ? checkHardwareOverload({
              kind: "trans",
              key: transcribeEngine,
              systemInfo,
              dereverb: dereverbEnabled,
              ggufVariant,
            })
          : { overloaded: false, severeRamRisk: false, requiredTier: "cpu", vulkanTip: false, freeRamGib: 0 };
      if (sepOver.overloaded || trOver.overloaded || sepOver.severeRamRisk || trOver.severeRamRisk) {
        const durs = songs.filter((s) => songIds.includes(s.id)).map((s) => s.duration || 0);
        const batchEta = estimateBatchEta(durs, mode, sepModelKey, transcribeEngine, systemInfo, {
          dereverb: dereverbEnabled,
          ggufVariant,
          lowVramSafe: true,
        });
        const hwMatch = selectedSong ? recommendationsBySong[selectedSong.id]?.hardware_match : undefined;
        setPreflightGuard({
          kind: "overload",
          actionLabel: t("sidebar.batchAll"),
          currentTierLabel: currentTierLabel(),
          requiredTierLabel: (sepOver.overloaded ? sepOver.requiredTier : trOver.requiredTier).toUpperCase(),
          etaText: formatEtaRange(batchEta.minSec, batchEta.maxSec, locale),
          severeRamRisk: sepOver.severeRamRisk || trOver.severeRamRisk,
          freeRamGib: Math.max(sepOver.freeRamGib, trOver.freeRamGib),
          vulkanTip: trOver.vulkanTip,
          hasHardwareMatch: Boolean(hwMatch),
          onUseHardwareMatch: hwMatch
            ? () => applyRecommendationPlan(hwMatch, "hardware_match")
            : undefined,
          onForceSafeRun: () => void handleBatchProcess(songIds, mode, true),
        });
        return;
      }
    }

    try {
      const { task } = await omipClient.batchProcessSongs({
        song_ids: songIds,
        mode,
        sep_model: sepModelKey,
        engine: transcribeEngine,
        source: workflowMode === "direct_orig" ? "original" : "auto",
        muscriptor_instruments:
          transcribeEngine === "muscriptor_medium" ||
          transcribeEngine === "muscriptor_large" ||
          transcribeEngine === "muscriptor_gguf"
            ? resolvedMuscriptorInstruments
            : undefined,
        gguf_variant: ggufVariant,
        gguf_resume: true,
        dereverb: dereverbEnabled,
        low_vram_safe: bypassOverload,
        auto_per_song: batchAutoPerSong,
      });
      setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "提交批量队列失败");
    }
  };

  const handleInstallFfmpeg = async () => {
    try {
      const { task } = await omipClient.installFfmpeg();
      setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "启动 FFmpeg 安装任务失败");
    }
  };

  const handleCancelFfmpeg = async () => {
    try {
      await omipClient.cancelFfmpegInstall();
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "取消 FFmpeg 安装失败");
    }
  };

  const handleTranscribe = async (bypassOverload = false) => {
    if (!selectedSong) return;
    if (workflowMode === "stem_first") {
      if (selectedSong.stems.length === 0) {
        setToastError("当前处于「先分轨再转写」模式，请先执行第 1 步音轨分离。");
        return;
      }
      if (!transcribeSource || transcribeSource === "original") {
        setToastError("先分轨模式下不允许使用原曲直转，请选择一条分离后的音轨。");
        return;
      }
    }
    const missingKeys: string[] = [];
    let focusKey: string | undefined;
    if (dereverbEnabled) {
      const drCheck = getModelReadinessInfo(
        "sep",
        "dereverb_mel_band_roformer",
        models,
        muscriptorStatus,
        ggufStatus,
        locale
      );
      if (!drCheck.ready) {
        missingKeys.push(...(drCheck.missingKeys ?? ["dereverb_mel_band_roformer"]));
        focusKey = focusKey ?? drCheck.focusModelKey ?? "dereverb_mel_band_roformer";
      }
    }
    const transCheck = getModelReadinessInfo(
      "trans",
      transcribeEngine,
      models,
      muscriptorStatus,
      ggufStatus,
      locale
    );
    if (!transCheck.ready) {
      missingKeys.push(...(transCheck.missingKeys ?? [transcribeEngine]));
      focusKey = focusKey ?? transCheck.focusModelKey ?? transcribeEngine;
    }
    if (missingKeys.length > 0) {
      openMissingModelsGuard(t("sidebar.btnTranscribe"), missingKeys, focusKey);
      return;
    }

    if (!bypassOverload) {
      const overload = checkHardwareOverload({
        kind: "trans",
        key: transcribeEngine,
        systemInfo,
        dereverb: workflowMode === "direct_orig" ? dereverbEnabled : false,
        ggufVariant,
      });
      if (overload.overloaded || overload.severeRamRisk) {
        const eta = estimateTranscriptionEta(transcribeEngine, selectedSong.duration, systemInfo, {
          ggufVariant,
          dereverb: workflowMode === "direct_orig" ? dereverbEnabled : false,
          lowVramSafe: true,
        });
        const hwMatch = recommendationsBySong[selectedSong.id]?.hardware_match;
        setPreflightGuard({
          kind: "overload",
          actionLabel: t("sidebar.btnTranscribe"),
          currentTierLabel: currentTierLabel(),
          requiredTierLabel: overload.requiredTier.toUpperCase(),
          etaText: formatEtaRange(eta.minSec, eta.maxSec, locale),
          severeRamRisk: overload.severeRamRisk,
          freeRamGib: overload.freeRamGib,
          vulkanTip: overload.vulkanTip,
          hasHardwareMatch: Boolean(hwMatch),
          onUseHardwareMatch: hwMatch
            ? () => applyRecommendationPlan(hwMatch, "hardware_match")
            : undefined,
          onForceSafeRun: () => void handleTranscribe(true),
        });
        return;
      }
    }

    const src = workflowMode === "direct_orig" ? "original" : transcribeSource;
    try {
      const { task } = await omipClient.transcribeSong(selectedSong.id, {
        engine: transcribeEngine,
        source: src,
        muscriptor_instruments:
          transcribeEngine === "muscriptor_medium" ||
          transcribeEngine === "muscriptor_large" ||
          transcribeEngine === "muscriptor_gguf"
            ? resolvedMuscriptorInstruments
            : undefined,
        gguf_variant: ggufVariant,
        gguf_resume: true,
        dereverb: dereverbEnabled,
        low_vram_safe: bypassOverload,
      });
      setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "提交转写任务失败");
    }
  };

  const handleApplyPostprocess = async (params: PostprocessParams, base: "raw" | "edited" = "raw") => {
    if (!selectedSong) return;
    setApplyingPost(true);
    try {
      const res = await omipClient.applyPostprocess(selectedSong.id, params, base);
      midiEditor.clearRepairMarks();
      setMidiData((prev) =>
        prev
          ? {
              ...prev,
              has_manual_edits: res.has_manual_edits ?? (base === "edited"),
              postprocess_params: params,
              project: res.project,
            }
          : null
      );
      if (res.render_task) {
        const rt = res.render_task;
        setTasks((prev) => [rt, ...prev.filter((t) => t.id !== rt.id)]);
      }
      await refreshSongs();
      void omipClient
        .getPitchRadar(selectedSong.id)
        .then((r) => setRadar(r))
        .catch(() => {});
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "应用后处理失败");
    } finally {
      setApplyingPost(false);
    }
  };

  const handleTranscribeRegion = async (
    startSec: number,
    endSec: number,
    engine: string,
    bypassOverload = false
  ) => {
    if (!selectedSong || !midiData?.project) return;
    const transCheck = getModelReadinessInfo(
      "trans",
      engine,
      models,
      muscriptorStatus,
      ggufStatus,
      locale
    );
    if (!transCheck.ready) {
      openMissingModelsGuard(
        t("roll.regionRun"),
        transCheck.missingKeys ?? [engine],
        transCheck.focusModelKey ?? engine
      );
      return;
    }
    if (!bypassOverload) {
      const overload = checkHardwareOverload({
        kind: "trans",
        key: engine,
        systemInfo,
        ggufVariant,
      });
      if (overload.severeRamRisk) {
        const regEta = estimateRegionEta(engine, endSec - startSec, systemInfo, ggufVariant);
        setPreflightGuard({
          kind: "overload",
          actionLabel: t("roll.regionRun"),
          currentTierLabel: currentTierLabel(),
          requiredTierLabel: overload.requiredTier.toUpperCase(),
          etaText: formatEtaRange(regEta.minSec, regEta.maxSec, locale),
          severeRamRisk: overload.severeRamRisk,
          freeRamGib: overload.freeRamGib,
          vulkanTip: overload.vulkanTip,
          hasHardwareMatch: false,
          onForceSafeRun: () => void handleTranscribeRegion(startSec, endSec, engine, true),
        });
        return;
      }
    }
    await midiEditor.flushPendingPersist();
    const beforeSnapshot = midiEditor.cloneProject(midiData.project);
    const oldNoteCount = beforeSnapshot.tracks.reduce(
      (acc, tr) => acc + tr.notes.filter((n) => n.start >= startSec && n.start <= endSec).length,
      0
    );
    const src = workflowMode === "direct_orig" ? "original" : transcribeSource || "auto";
    try {
      const { task } = await omipClient.transcribeRegion(selectedSong.id, {
        start_sec: startSec,
        end_sec: endSec,
        engine,
        source: src,
        low_vram_safe: bypassOverload,
      });
      pendingRegionSnapRef.current.set(task.id, {
        songId: selectedSong.id,
        startSec,
        endSec,
        engine,
        beforeProject: beforeSnapshot,
        oldNoteCount,
      });
      setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "提交局部重扒任务失败");
    }
  };

  const handleRenderMidi = async () => {
    if (!selectedSong) return;
    try {
      await midiEditor.flushPendingPersist();
      const res = await omipClient.renderSongMidi(
        selectedSong.id,
        settings?.soundfont || undefined,
        "both",
        true
      );
      if (res.task) {
        const t = res.task;
        setTasks((prev) => [t, ...prev.filter((x) => x.id !== t.id)]);
      } else if (res.song) {
        setSongs((prev) => prev.map((s) => (s.id === res.song!.id ? res.song! : s)));
      }
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "提交音频渲染任务失败");
    }
  };

  const handleExportMidi = async (merged: boolean) => {
    if (!selectedSong) return;
    const stemBase = selectedSong.name.replace(/\.[^.]+$/, "");
    const suffix = merged ? "_merged" : "";
    const outPath = await omipClient.pickSavePath(
      `${stemBase}${suffix}.mid`,
      "MIDI 文件",
      ["mid", "midi"]
    );
    if (!outPath) return;
    try {
      const res = await omipClient.exportMidi(selectedSong.id, outPath, merged, false);
      setToastError(`已导出 MIDI (${res.note_count} 音符): ${res.path}`);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "导出 MIDI 失败");
    }
  };

  const handleToggleBackingMode = async () => {
    if (!selectedSong) return;
    const currentlyOn = Boolean(backingModeBySong[selectedSong.id]);
    if (currentlyOn) {
      setBackingModeBySong((prev) => ({ ...prev, [selectedSong.id]: false }));
      return;
    }
    if (selectedSong.backing_url) {
      setBackingModeBySong((prev) => ({ ...prev, [selectedSong.id]: true }));
      return;
    }
    setBackingBusy(true);
    try {
      await omipClient.generatePracticeBacking(selectedSong.id, ["piano"]);
      await refreshSongs();
      setBackingModeBySong((prev) => ({ ...prev, [selectedSong.id]: true }));
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "合成去钢琴伴奏失败");
    } finally {
      setBackingBusy(false);
    }
  };

  const handlePreviewArrange = async (params: PlayableArrangeParams) => {
    if (!selectedSong) return;
    setArrangeBusy(true);
    try {
      const res = await omipClient.previewPlayableArrange(selectedSong.id, params);
      setArrangePreview({ songId: selectedSong.id, project: res.project, stats: res.stats });
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "生成适配对比失败");
    } finally {
      setArrangeBusy(false);
    }
  };

  const handleExportArrange = async (params: PlayableArrangeParams) => {
    if (!selectedSong) return;
    const stemBase = selectedSong.name.replace(/\.[^.]+$/, "");
    const outPath = await omipClient.pickSavePath(
      `${stemBase}_${params.preset || "playable"}.mid`,
      "可弹奏适配 MIDI",
      ["mid", "midi"]
    );
    if (!outPath) return;
    setArrangeBusy(true);
    try {
      const res = await omipClient.exportPlayableArrange(selectedSong.id, {
        ...params,
        out_path: outPath,
      });
      setToastError(`已导出即用适配版 MIDI (${res.note_count} 音符): ${res.path}`);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "导出适配版 MIDI 失败");
    } finally {
      setArrangeBusy(false);
    }
  };

  const handleExportMusicXml = async () => {
    if (!selectedSong) return;
    const stemBase = selectedSong.name.replace(/\.[^.]+$/, "");
    const outPath = await omipClient.pickSavePath(
      `${stemBase}.musicxml`,
      "MusicXML 乐谱",
      ["musicxml", "xml"]
    );
    if (!outPath) return;
    try {
      const res = await omipClient.exportMusicXml(selectedSong.id, outPath);
      setToastError(`已导出双谱表 MusicXML (${res.measures} 小节): ${res.path}`);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "导出 MusicXML 失败");
    }
  };

  const handleExportStem = async (stemKey: string, ext: StemExportExt = "wav") => {
    if (!selectedSong) return;
    const stemBase = selectedSong.name.replace(/\.[^.]+$/, "");
    const filterNameMap: Record<StemExportExt, string> = {
      wav: "WAV 无损音频",
      flac: "FLAC 无损音频",
      mp3: "MP3 高品质音频",
      m4a: "M4A / AAC 音频",
      ogg: "OGG Vorbis 音频",
    };
    const outPath = await omipClient.pickSavePath(
      `${stemBase}_${stemKey}.${ext}`,
      filterNameMap[ext],
      [ext]
    );
    if (!outPath) return;
    try {
      const res = await omipClient.exportStem(selectedSong.id, stemKey, outPath);
      setToastError(`已导出分轨 (${ext.toUpperCase()}): ${res.path}`);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "导出分轨失败");
    }
  };

  const handleSaveSettings = async (patch: Partial<AppSettings>) => {
    try {
      const next = await omipClient.saveSettings(patch);
      setSettings(next);
      await refreshModels();
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "保存设置失败");
    }
  };

  const handleCleanCache = async (categories?: string[]) => {
    const res = await omipClient.cleanCache(categories);
    if (res.stats) {
      setCacheStats(res.stats);
    } else {
      await refreshCache();
    }
    return res;
  };

  // 当前曲目对应的分轨混音字典
  const currentStemMixer = useMemo(() => {
    if (!selectedSong) return {};
    const existing = stemMixerBySong[selectedSong.id] ?? {};
    const merged: Record<string, StemMixerState> = {};
    for (const st of selectedSong.stems) {
      merged[st.key] = existing[st.key] ?? {
        selected: true,
        volume: 0.9,
        muted: false,
        solo: false,
      };
    }
    return merged;
  }, [selectedSong, stemMixerBySong]);

  const patchStemMixer = useCallback(
    (stemKey: string, patch: Partial<StemMixerState>) => {
      if (!selectedSong) return;
      setStemMixerBySong((prev) => {
        const songMap = prev[selectedSong.id] ?? {};
        const cur = songMap[stemKey] ?? {
          selected: true,
          volume: 0.9,
          muted: false,
          solo: false,
        };
        const next: StemMixerState = { ...cur, ...patch };
        // M（静音）与 S（独奏）同一音轨严格互斥
        if (patch.solo === true) {
          next.solo = true;
          next.muted = false;
          next.selected = true;
        } else if (patch.muted === true) {
          next.muted = true;
          next.solo = false;
        }
        return {
          ...prev,
          [selectedSong.id]: {
            ...songMap,
            [stemKey]: next,
          },
        };
      });
    },
    [selectedSong]
  );

  const handleToggleStemSelected = (stemKey: string) => {
    const cur = currentStemMixer[stemKey]?.selected ?? true;
    patchStemMixer(stemKey, { selected: !cur });
  };

  const handleSelectAllStems = (selected: boolean) => {
    if (!selectedSong) return;
    setStemMixerBySong((prev) => {
      const songMap = { ...(prev[selectedSong.id] ?? {}) };
      for (const st of selectedSong.stems) {
        const cur = songMap[st.key] ?? {
          selected: true,
          volume: 0.9,
          muted: false,
          solo: false,
        };
        songMap[st.key] = { ...cur, selected };
      }
      return { ...prev, [selectedSong.id]: songMap };
    });
  };

  const handleMainPlayingChange = useCallback((next: boolean) => {
    if (next) {
      setStemPlaying(false);
      setStemPauseNonce((n) => n + 1);
      setFollowPlayhead(true);
      setLastActivePlayer("main");
    } else {
      setAuditionRange(null);
    }
    setMainPlaying(next);
  }, []);

  const handleStemPlayingChange = useCallback((next: boolean) => {
    if (next) {
      setMainPlaying(false);
      setMainPauseNonce((n) => n + 1);
      setAuditionRange(null);
      setLastActivePlayer("stem");
    }
    setStemPlaying(next);
  }, []);

  useEffect(() => {
    if (!auditionRange || !mainPlaying) return;
    if (currentTime >= auditionRange.end - 0.03) {
      handleMainPlayingChange(false);
    }
  }, [auditionRange, mainPlaying, currentTime, handleMainPlayingChange]);

  const handleAuditionRegion = useCallback(
    (start: number, end: number) => {
      if (!selectedSong) return;
      const clampedStart = Math.max(0, start);
      const clampedEnd = Math.max(clampedStart + 0.25, end);
      setCurrentTime(clampedStart);
      setSeekNonce((n) => n + 1);
      setAuditionRange({ start: clampedStart, end: clampedEnd });
      handleMainPlayingChange(true);
    },
    [selectedSong, handleMainPlayingChange]
  );

  const handleStopAuditionRegion = useCallback(() => {
    setAuditionRange(null);
    if (mainPlaying) {
      handleMainPlayingChange(false);
    }
  }, [mainPlaying, handleMainPlayingChange]);

  const handleSingleStemPlay = (stemKey: string) => {
    if (!selectedSong) return;
    const isAlreadySoloAndPlaying =
      stemPlaying &&
      currentStemMixer[stemKey]?.selected &&
      selectedSong.stems.every((s) =>
        s.key === stemKey ? currentStemMixer[s.key]?.selected : !currentStemMixer[s.key]?.selected
      );

    if (isAlreadySoloAndPlaying) {
      setStemPlaying(false);
      return;
    }

    // 单独试听指定分轨：只勾选该轨，清除其余轨独奏拦截并在必要时恢复可听音量
    setStemMixerBySong((prev) => {
      const songMap = { ...(prev[selectedSong.id] ?? {}) };
      for (const st of selectedSong.stems) {
        const cur = songMap[st.key] ?? {
          selected: true,
          volume: 0.9,
          muted: false,
          solo: false,
        };
        const isTarget = st.key === stemKey;
        songMap[st.key] = {
          ...cur,
          selected: isTarget,
          solo: false,
          muted: isTarget ? false : cur.muted,
          volume: isTarget && cur.volume <= 0.01 ? 0.9 : cur.volume,
        };
      }
      return { ...prev, [selectedSong.id]: songMap };
    });
    handleStemPlayingChange(true);
  };

  const handlePlaySelectedStems = () => {
    if (!selectedSong || selectedSong.stems.length === 0) return;
    if (stemPlaying) {
      setStemPlaying(false);
      return;
    }
    const anyChecked = selectedSong.stems.some((s) => currentStemMixer[s.key]?.selected);
    if (!anyChecked) {
      handleSelectAllStems(true);
    }
    handleStemPlayingChange(true);
  };

  const handleScrubbingChange = useCallback((scrubbing: boolean) => {
    isScrubbingRef.current = scrubbing;
    setMainScrubbing(scrubbing);
  }, []);

  const handleScrubStart = useCallback(() => {
    isScrubbingRef.current = true;
    setMainScrubbing(true);
    setLastActivePlayer("main");
  }, []);

  const handleScrubMove = useCallback((sec: number) => {
    setCurrentTime(sec);
  }, []);

  const handleScrubEnd = useCallback((sec: number) => {
    setCurrentTime(sec);
    isScrubbingRef.current = false;
    setMainScrubbing(false);
    setLastActivePlayer("main");
  }, []);

  const handleCheckUpdate = useCallback(async () => {
    setCheckingUpdate(true);
    setUpdateMsg(null);
    try {
      const res = await omipClient.checkUpdate();
      setUpdateCheck(res);
      const cacheNote = res.from_cache
        ? "（网络不可用，以上为最近一次验签通过的离线清单）"
        : "";
      if (!res.available) {
        setReadyInstallerPath(null);
        setReadyUpdateVersion(null);
        setUpdateMsg(`当前已是最新版本 v${res.current_version}${cacheNote}`);
      } else {
        try {
          const st = await omipClient.getUpdateStatus();
          if (st.ready && st.installer_path && st.version === res.latest_version) {
            setReadyInstallerPath(st.installer_path);
            setReadyUpdateVersion(st.version);
            setUpdateMsg("新版本已完成下载与 Ed25519 验签，可随时立即更新。");
          } else {
            setReadyInstallerPath(null);
            setReadyUpdateVersion(null);
          }
        } catch {
          setReadyInstallerPath(null);
          setReadyUpdateVersion(null);
        }
      }
      return res;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "检查更新失败";
      setUpdateMsg(msg);
      throw err;
    } finally {
      setCheckingUpdate(false);
    }
  }, []);

  const handleDownloadUpdate = useCallback(async () => {
    if (downloadingUpdate) return;
    setDownloadingUpdate(true);
    setUpdateDownloadProgress(0);
    setUpdateDownloadStage("正在连接更新服务器并核验签名...");
    setUpdateMsg("正在下载并通过 Ed25519 + SHA256 + PE 结构三重验签...");
    try {
      const { task } = await omipClient.downloadUpdate();
      activeUpdateTaskIdRef.current = task.id;
      for (let i = 0; i < 300; i++) {
        await new Promise((r) => setTimeout(r, 900));
        if (activeUpdateTaskIdRef.current !== task.id) {
          return;
        }
        try {
          const st = await omipClient.getUpdateStatus();
          if (st.ready && st.installer_path) {
            activeUpdateTaskIdRef.current = null;
            setReadyInstallerPath(st.installer_path);
            setReadyUpdateVersion(st.version ?? updateCheck?.latest_version ?? null);
            setDownloadingUpdate(false);
            setUpdateDownloadProgress(1);
            setUpdateMsg("新版本已完成下载与 Ed25519 验签，可随时立即更新。");
            setUpdateConfirmOpen(true);
            return;
          }
        } catch {
          // 忽略暂态查询异常
        }
        try {
          const tRes = await omipClient.listTasks();
          const cur = tRes.tasks.find((t) => t.id === task.id);
          if (cur) {
            setUpdateDownloadProgress(cur.progress ?? 0);
            if (cur.stage) setUpdateDownloadStage(cur.stage);
            if (cur.status === "failed" || cur.status === "cancelled") {
              activeUpdateTaskIdRef.current = null;
              throw new Error(
                cur.error || (cur.status === "cancelled" ? "更新下载已取消" : "更新下载失败")
              );
            }
          }
        } catch (innerErr) {
          if (innerErr instanceof Error && activeUpdateTaskIdRef.current === null) {
            throw innerErr;
          }
        }
      }
      throw new Error("下载更新超时，请在任务队列查看详情");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "更新下载或验签失败";
      setUpdateMsg(msg);
      setToastError(msg);
    } finally {
      setDownloadingUpdate(false);
    }
  }, [downloadingUpdate, updateCheck?.latest_version]);

  const handleConfirmImmediateUpdate = useCallback(async () => {
    setInstallingUpdate(true);
    setMainPlaying(false);
    setStemPlaying(false);
    try {
      const prep = await omipClient.prepareUpdate();
      const targetPath = prep.installer_path || readyInstallerPath;
      if (!targetPath) {
        throw new Error("未找到已验证的安装包路径");
      }
      await omipClient.launchSilentUpdate(targetPath);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "启动静默更新失败";
      setUpdateMsg(msg);
      setToastError(msg);
      setInstallingUpdate(false);
    }
  }, [readyInstallerPath]);

  const handleToggleFollowPlayhead = () => {
    setFollowPlayhead((prev) => {
      const next = !prev;
      if (next && selectedSong) {
        const effDur = Math.max(selectedSong.duration || 0, midiData?.project?.duration ?? 0, 1);
        if (viewDuration < effDur - 0.15) {
          const targetStart = Math.min(
            Math.max(0, effDur - viewDuration),
            Math.max(0, currentTime - viewDuration / 2)
          );
          setViewStart(targetStart);
        }
      }
      return next;
    });
  };

  const stemCanPlay = Boolean(
    selectedSong &&
      selectedSong.stems.length > 0 &&
      selectedSong.stems.some((st) => {
        const m = currentStemMixer[st.key];
        return m ? m.selected && !m.muted : true;
      })
  );
  const mainSpaceBound = mainPlaying
    ? true
    : stemPlaying
      ? false
      : Boolean(selectedSong) && !(lastActivePlayer === "stem" && stemCanPlay);
  const stemSpaceBound = stemPlaying
    ? true
    : mainPlaying
      ? false
      : lastActivePlayer === "stem" && stemCanPlay;

  const spaceControlRef = useRef({
    mainPlaying,
    stemPlaying,
    activeTab,
    selectedSong,
    lastActivePlayer,
    stemCanPlay,
    handleMainPlayingChange,
    handleStemPlayingChange,
  });
  spaceControlRef.current = {
    mainPlaying,
    stemPlaying,
    activeTab,
    selectedSong,
    lastActivePlayer,
    stemCanPlay,
    handleMainPlayingChange,
    handleStemPlayingChange,
  };

  useEffect(() => {
    const onGlobalSpace = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat || e.ctrlKey || e.metaKey || e.altKey || e.isComposing) {
        return;
      }
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (typeof document !== "undefined" && document.querySelector('[role="listbox"]')) {
        return;
      }
      const st = spaceControlRef.current;
      if (st.mainPlaying) {
        e.preventDefault();
        e.stopPropagation();
        st.handleMainPlayingChange(false);
        return;
      }
      if (st.stemPlaying) {
        e.preventDefault();
        e.stopPropagation();
        st.handleStemPlayingChange(false);
        return;
      }
      if (st.activeTab === "workspace" && st.selectedSong) {
        e.preventDefault();
        e.stopPropagation();
        if (st.lastActivePlayer === "stem" && st.stemCanPlay) {
          st.handleStemPlayingChange(true);
        } else {
          st.handleMainPlayingChange(true);
        }
      }
    };
    window.addEventListener("keydown", onGlobalSpace, { capture: true });
    return () => window.removeEventListener("keydown", onGlobalSpace, { capture: true });
  }, []);

  const runningTaskCount = tasks.filter(
    (tk) => tk.status === "running" || tk.status === "queued"
  ).length;

  const activeSongTask = selectedSong
    ? tasks.find(
        (tk) =>
          (tk.song_id === selectedSong.id || tk.meta?.song_id === selectedSong.id) &&
          (tk.status === "running" || tk.status === "queued")
      ) ?? null
    : null;

  const topBarNode = (
    <TopBar
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      systemInfo={systemInfo}
      selectedSong={selectedSong}
      wsConnected={wsConnected}
      runningTaskCount={runningTaskCount}
      updateAvailable={Boolean(updateCheck?.available)}
    />
  );

  if (booting) {
    return (
      <div className="h-screen w-screen flex flex-col bg-canvas text-ink-primary border border-line overflow-hidden">
        {topBarNode}
        <div className="flex-1 flex flex-col items-center justify-center gap-3">
          <WaveLoader size="lg" tone="primary" />
          <div className="text-[15px] font-medium text-ink-primary">{t("common.loading")}</div>
          <div className="text-[13px] text-ink-secondary">{t("app.bootSub")}</div>
        </div>
      </div>
    );
  }

  if (bootError) {
    return (
      <div className="h-screen w-screen flex flex-col bg-canvas text-ink-primary border border-line overflow-hidden">
        {topBarNode}
        <div className="flex-1 flex flex-col items-center justify-center p-6 text-center gap-4">
          <AlertCircle className="w-10 h-10 text-status-error" />
          <div className="text-[16px] font-semibold text-ink-primary">{t("app.bootErrTitle")}</div>
          <div className="text-[13px] text-ink-secondary max-w-md">{bootError}</div>
          <Button onClick={() => window.location.reload()}>{t("common.bootRetry")}</Button>
        </div>
      </div>
    );
  }

  return (
    <div className="h-screen w-screen flex flex-col bg-canvas text-ink-primary border border-line overflow-hidden">
      {topBarNode}

      {/* 工作台始终保持挂载（切去模型中心 / 任务队列 / 设置时仅视觉隐藏，实现切页不断音） */}
      <div
        className={
          activeTab === "workspace"
            ? "ojo-page-enter flex-1 flex min-h-0"
            : "hidden"
        }
      >
        <SongQueueSidebar
          songs={songs}
          selectedSongId={selectedSongId}
          onSelectSong={(id) => setSelectedSongId(id)}
          onPickFiles={() => void handlePickFiles()}
          onRemoveSong={(id) => void handleRemoveSong(id)}
          isDragging={isDragging}
          importing={importing}
          importError={importError}
          activePresetId={activePresetId}
          onApplyWorkflowPreset={(preset) => handleApplyWorkflowPreset(preset, false)}
          workflowMode={workflowMode}
          onChangeWorkflowMode={(mode) => {
            setWorkflowMode(mode);
            if (mode === "stem_first") {
              const nonOrig = allowedSources.filter((s) => s !== "original");
              if (nonOrig.length > 0 && !nonOrig.includes(transcribeSource)) {
                setTranscribeSource(nonOrig[0]);
              }
            }
          }}
          separationModels={systemInfo?.separation_models ?? []}
          sepModelKey={sepModelKey}
          onChangeSepModelKey={setSepModelKey}
          onSeparate={() => void handleSeparate()}
          onSeparateWithModel={(k) => void handleSeparate(k)}
          dereverbEnabled={dereverbEnabled}
          onToggleDereverb={handleToggleDereverb}
          onOpenModelsPage={(key) => openModelsForKey(key ?? "dereverb_mel_band_roformer")}
          allowedSources={allowedSources}
          sourceDiagnosis={sourceDiagnosis}
          transcribeSource={transcribeSource}
          onSelectTranscribeSource={(srcKey) => {
            if (selectedSong) {
              manualSourceBySongRef.current[selectedSong.id] = true;
            }
            setWorkflowMode("stem_first");
            setTranscribeSource(srcKey);
          }}
          transcribers={systemInfo?.transcribers ?? []}
          transcribeEngine={transcribeEngine}
          onChangeTranscribeEngine={setTranscribeEngine}
          onTranscribe={() => void handleTranscribe()}
          activeSongTask={activeSongTask}
          systemInfo={systemInfo}
          models={models}
          muscriptorStatus={muscriptorStatus}
          ggufStatus={ggufStatus}
          muscriptorInstruments={systemInfo?.muscriptor_instruments ?? []}
          instrumentMode={instrumentMode}
          onChangeInstrumentMode={setInstrumentMode}
          selectedInstruments={selectedInstruments}
          onToggleInstrument={handleToggleInstrument}
          ggufVariant={ggufVariant}
          onChangeGgufVariant={setGgufVariant}
          batchBusy={tasks.some(
            (tk) => tk.kind === "batch" && (tk.status === "running" || tk.status === "queued")
          )}
          batchAutoPerSong={batchAutoPerSong}
          onChangeBatchAutoPerSong={setBatchAutoPerSong}
          onBatchProcess={(ids, mode) => void handleBatchProcess(ids, mode)}
          stemPlaying={stemPlaying}
          onStemPlayingChange={handleStemPlayingChange}
          stemPauseNonce={stemPauseNonce}
          stemSpaceBound={stemSpaceBound}
          stemMixerMap={currentStemMixer}
          onToggleStemSelected={handleToggleStemSelected}
          onSelectAllStems={handleSelectAllStems}
          onPatchStemMixer={patchStemMixer}
          onSingleStemPlay={handleSingleStemPlay}
          onPlaySelectedStems={handlePlaySelectedStems}
        />

        {/* 右侧纯净工作画布（顶部仅保留 1 个精工播放走带 + 按需展示的实时工作进度条） */}
        <main className="flex-1 flex flex-col min-w-0 min-h-0">
          <TransportBar
            song={selectedSong}
            currentTime={currentTime}
            onTimeChange={setCurrentTime}
            seekNonce={seekNonce}
            scrubbing={mainScrubbing}
            onScrubbingChange={handleScrubbingChange}
            playing={mainPlaying}
            onPlayingChange={handleMainPlayingChange}
            pauseNonce={mainPauseNonce}
            spaceBound={mainSpaceBound}
            rendering={renderingSelectedMidi}
            onRenderMidi={() => void handleRenderMidi()}
            onUpdateBpm={async (payload) => {
              if (!selectedSong) return;
              await omipClient.updateBpm(selectedSong.id, payload);
              await refreshSongs();
            }}
            loopA={loopA}
            loopB={loopB}
            onSetLoopA={() => {
              const a = Math.max(0, currentTime);
              setLoopA(a);
              if (loopB !== null && loopB <= a + 0.15) setLoopB(null);
            }}
            onSetLoopB={() => {
              const b = Math.max(0, currentTime);
              if (loopA === null) {
                setLoopA(Math.max(0, b - 4));
                setLoopB(b);
              } else if (b > loopA + 0.15) {
                setLoopB(b);
              } else {
                setLoopA(b);
                setLoopB(null);
              }
            }}
            onClearLoopAB={() => {
              setLoopA(null);
              setLoopB(null);
            }}
            backingMode={selectedSong ? Boolean(backingModeBySong[selectedSong.id]) : false}
            backingBusy={backingBusy}
            onToggleBackingMode={() => void handleToggleBackingMode()}
            externalHoldPause={rollViewMode === "waterfall" && waitHoldPause}
          />

          {/* 工作区实时任务进度条（分离 / 转写 / 渲染进行中时立即显示） */}
          {activeSongTask && (
            <div className="border-b border-line bg-elevated/90 shrink-0">
              <div className="h-[3px] w-full bg-canvas overflow-hidden">
                <div
                  className="h-full bg-primary transition-all duration-200 ease-spring"
                  style={{
                    width: `${Math.min(100, Math.max(3, Math.round((activeSongTask.progress ?? 0) * 100)))}%`,
                  }}
                />
              </div>
              <div className="px-3 py-1.5 flex items-center justify-between gap-3 text-[12px]">
                <div className="flex items-center gap-2 min-w-0">
                  <WaveLoader size="sm" tone="primary" />
                  <span className="font-semibold text-ink-primary truncate">
                    {activeSongTask.title}
                  </span>
                  {activeSongTask.stage && (
                    <span className="px-1.5 py-px rounded bg-primary/15 text-primary text-[11px] font-medium shrink-0">
                      {activeSongTask.stage}
                    </span>
                  )}
                  {activeSongTask.message && (
                    <span className="text-ink-secondary truncate text-[11px]">
                      {activeSongTask.message}
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2.5 shrink-0">
                  <span className="font-mono tabular-nums text-primary font-semibold">
                    {Math.round((activeSongTask.progress ?? 0) * 100)}%
                  </span>
                  <button
                    type="button"
                    onClick={() => void omipClient.cancelTask(activeSongTask.id)}
                    className="px-2 py-0.5 rounded-[5px] border border-line bg-canvas text-[11px] text-ink-secondary hover:text-status-error hover:border-status-error/50 transition-colors"
                  >
                    {t("common.cancel")}
                  </button>
                </div>
              </div>
            </div>
          )}

          {!selectedSong ? (
            <div className="flex-1 flex items-center justify-center p-8">
              <div className="w-full max-w-lg space-y-4">
                <Dropzone
                  onPickFiles={() => void handlePickFiles()}
                  isDragging={isDragging}
                  loading={importing}
                  errorMessage={importError}
                  title={t("app.dropTitle")}
                  subtitle={t("app.dropSub")}
                />
                <div className="flex items-center justify-center gap-3 text-[13px] text-ink-secondary">
                  <button
                    type="button"
                    onClick={() => setActiveTab("models")}
                    className="inline-flex items-center gap-1.5 hover:text-primary transition-colors"
                  >
                    <Layers className="w-4 h-4" /> {t("app.goCheckModels")}
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex-1 flex flex-col min-h-0">
              <WaveformCanvas
                peaks={waveformPeaks}
                duration={selectedSong.duration}
                currentTime={currentTime}
                viewStart={viewStart}
                viewDuration={viewDuration}
                onChangeView={(s, d) => {
                  setViewStart(s);
                  setViewDuration(d);
                }}
                onManualPan={() => setFollowPlayhead(false)}
                onScrubStart={handleScrubStart}
                onSeek={handleScrubMove}
                onScrubEnd={handleScrubEnd}
                onScrubbingChange={handleScrubbingChange}
                label={
                  selectedSong.is_midi_only
                    ? t("app.midiOnlyLabel")
                    : `${selectedSong.sample_rate} Hz · ${selectedSong.channels}ch`
                }
              />
              {rollViewMode === "waterfall" ? (
                <WaterfallCanvas
                  songId={selectedSong.id}
                  project={
                    arrangePreview && arrangePreview.songId === selectedSong.id
                      ? arrangePreview.project
                      : midiData?.project ?? null
                  }
                  currentTime={currentTime}
                  duration={selectedSong.duration}
                  playing={mainPlaying}
                  onSwitchToRoll={() => setRollViewMode("roll")}
                  onSwitchToScore={() => {
                    void midiEditor.flushPendingPersist().finally(() => setRollViewMode("score"));
                  }}
                  isArrangedPreview={Boolean(arrangePreview && arrangePreview.songId === selectedSong.id)}
                  arrangedRange={
                    arrangePreview && arrangePreview.songId === selectedSong.id
                      ? [arrangePreview.stats.min_pitch, arrangePreview.stats.max_pitch]
                      : null
                  }
                  onExitArrangePreview={() => setArrangePreview(null)}
                  onWaitHoldChange={setWaitHoldPause}
                  onSeek={(sec) => {
                    setCurrentTime(sec);
                    setSeekNonce((n) => n + 1);
                  }}
                />
              ) : rollViewMode === "score" ? (
                <SheetScoreView
                  songId={selectedSong.id}
                  project={
                    arrangePreview && arrangePreview.songId === selectedSong.id
                      ? arrangePreview.project
                      : midiData?.project ?? null
                  }
                  currentTime={currentTime}
                  arrangedPreset={
                    arrangePreview && arrangePreview.songId === selectedSong.id
                      ? arrangePreview.stats.preset
                      : ""
                  }
                  savedRevision={midiEditor.savedRevision}
                  onSeek={(sec) => {
                    setCurrentTime(sec);
                    setSeekNonce((n) => n + 1);
                  }}
                  onSwitchToRoll={() => setRollViewMode("roll")}
                  onSwitchToWaterfall={() => setRollViewMode("waterfall")}
                />
              ) : (
                <PianoRollCanvas
                  songId={selectedSong.id}
                  project={
                    selectedSong && streamDraftBySong[selectedSong.id]
                      ? streamDraftBySong[selectedSong.id].project
                      : arrangePreview && arrangePreview.songId === selectedSong.id
                        ? arrangePreview.project
                        : midiData?.project ?? null
                  }
                  engine={midiData?.engine ?? selectedSong.transcribe_engine}
                  duration={selectedSong.duration}
                  currentTime={currentTime}
                  viewStart={viewStart}
                  viewDuration={viewDuration}
                  followPlayhead={followPlayhead}
                  onToggleFollowPlayhead={handleToggleFollowPlayhead}
                  onManualPan={() => setFollowPlayhead(false)}
                  onChangeView={(s, d) => {
                    setViewStart(s);
                    setViewDuration(d);
                  }}
                  onScrubStart={handleScrubStart}
                  onSeek={(sec) => {
                    handleScrubMove(sec);
                  }}
                  onScrubEnd={(sec) => {
                    handleScrubEnd(sec);
                    setSeekNonce((n) => n + 1);
                  }}
                  onScrubbingChange={handleScrubbingChange}
                  radar={radar}
                  toolMode={midiEditor.toolMode}
                  onChangeToolMode={midiEditor.setToolMode}
                  snapGrid={midiEditor.snapGrid}
                  onChangeSnapGrid={midiEditor.setSnapGrid}
                  selectedKeys={midiEditor.selectedKeys}
                  onChangeSelectedKeys={midiEditor.setSelectedKeys}
                  canUndo={midiEditor.canUndo}
                  canRedo={midiEditor.canRedo}
                  onUndo={midiEditor.undo}
                  onRedo={midiEditor.redo}
                  savingEdits={midiEditor.saving}
                  hasManualEdits={midiEditor.hasManualEdits}
                  onDeleteSelected={midiEditor.deleteSelectedNotes}
                  onAddNote={(s, p, d, ti) => midiEditor.addNoteAt(s, p, d, 86, ti)}
                  onDuplicateSelected={midiEditor.duplicateSelectedNotes}
                  onSelectAll={midiEditor.selectAllNotes}
                  onClearSelection={midiEditor.clearSelection}
                  onNudgeSelected={midiEditor.nudgeSelectedNotes}
                  onCommitDragProject={midiEditor.replaceNotesLivePreview}
                  transcribers={systemInfo?.transcribers ?? []}
                  defaultRegionEngine={transcribeEngine}
                  regionBusy={Boolean(activeSongTask)}
                  isMidiOnly={Boolean(selectedSong.is_midi_only)}
                  onTranscribeRegion={(s, e, eng) => void handleTranscribeRegion(s, e, eng)}
                  systemInfo={systemInfo}
                  models={models}
                  muscriptorStatus={muscriptorStatus}
                  ggufStatus={ggufStatus}
                  onOpenModelsPage={(key) => openModelsForKey(key)}
                  repairMarks={midiEditor.repairMarks}
                  highlightRepairedNotes={Boolean(settings?.highlight_repaired_notes)}
                  onRollbackRepairMark={(markId) => {
                    const mark = midiEditor.rollbackRegionRepairMark(markId);
                    if (mark) {
                      setToastInfo(
                        t("roll.repairMarkRolledBackToast", {
                          start: mark.startSec.toFixed(1),
                          end: mark.endSec.toFixed(1),
                        })
                      );
                      void omipClient
                        .getPitchRadar(selectedSong.id)
                        .then((r) => setRadar(r))
                        .catch(() => {});
                    }
                  }}
                  auditioningRegion={Boolean(auditionRange && mainPlaying)}
                  onAuditionRegion={handleAuditionRegion}
                  onStopAuditionRegion={handleStopAuditionRegion}
                  loopA={loopA}
                  loopB={loopB}
                  onSwitchToWaterfall={() => setRollViewMode("waterfall")}
                  onSwitchToScore={() => {
                    void midiEditor.flushPendingPersist().finally(() => setRollViewMode("score"));
                  }}
                  onReplaceTrackCc64={midiEditor.replaceTrackCc64}
                  onTransposeTrack={midiEditor.transposeTrack}
                  onMergeTracksToPiano={midiEditor.mergeTracksToPiano}
                  isArrangedPreview={Boolean(arrangePreview && arrangePreview.songId === selectedSong.id)}
                  onExitArrangePreview={() => setArrangePreview(null)}
                  streamPreview={
                    selectedSong && streamDraftBySong[selectedSong.id]
                      ? {
                          cursorSec: streamDraftBySong[selectedSong.id].cursorSec,
                          totalNotes: streamDraftBySong[selectedSong.id].totalNotes,
                          backend: streamDraftBySong[selectedSong.id].backend,
                          onPauseStream: () =>
                            void omipClient.cancelTask(streamDraftBySong[selectedSong.id].taskId),
                        }
                      : null
                  }
                />
              )}
            </div>
          )}
        </main>

        <PostprocessDrawer
          open={drawerOpen}
          onToggleOpen={() => setDrawerOpen((v) => !v)}
          params={midiData?.postprocess_params ?? DEFAULT_POSTPROCESS_PARAMS}
          project={midiData?.project ?? null}
          stems={selectedSong?.stems ?? []}
          applying={applyingPost || midiEditor.saving}
          hasManualEdits={midiEditor.hasManualEdits}
          onResetManualEdits={() => void midiEditor.resetEdits()}
          onApply={(p, base) => void handleApplyPostprocess(p, base)}
          onExportMidi={(m) => void handleExportMidi(m)}
          onExportStem={(k, ext) => void handleExportStem(k, ext)}
          isMidiOnlySong={Boolean(selectedSong?.is_midi_only)}
          recommendation={selectedSong ? recommendationsBySong[selectedSong.id] ?? null : null}
          recommendationLoading={Boolean(selectedSong && recLoadingSongId === selectedSong.id)}
          systemInfo={systemInfo}
          onApplyRecommendationPlan={(plan, kind) => applyRecommendationPlan(plan, kind)}
          arrangePreviewStats={
            arrangePreview && arrangePreview.songId === selectedSong?.id
              ? arrangePreview.stats
              : null
          }
          arrangeBusy={arrangeBusy}
          onPreviewArrange={(p) => void handlePreviewArrange(p)}
          onClearArrangePreview={() => setArrangePreview(null)}
          onExportArrange={(p) => void handleExportArrange(p)}
          onExportMusicXml={() => void handleExportMusicXml()}
        />
      </div>

      {activeTab === "models" && (
        <div key="models" className="ojo-page-enter flex-1 flex min-h-0">
          <ModelsPage
            models={models}
            modelDir={modelDir}
            muscriptorStatus={muscriptorStatus}
            ggufStatus={ggufStatus}
            tasks={tasks}
            activePresetId={activePresetId}
            onApplyWorkflowPreset={(preset) => handleApplyWorkflowPreset(preset, true)}
            highlightModelKey={highlightModelKey}
            onClearHighlight={() => setHighlightModelKey(null)}
            onDownloadModel={async (key) => {
              try {
                const { task } = await omipClient.downloadModel(key);
                setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
              } catch (err) {
                setToastError(err instanceof Error ? err.message : "提交模型下载失败");
              }
            }}
            onCancelModel={async (key) => {
              try {
                await omipClient.cancelModelDownload(key);
              } catch (err) {
                setToastError(err instanceof Error ? err.message : "取消模型下载失败");
              }
            }}
            onDeleteModel={async (key) => {
              try {
                await omipClient.deleteModel(key);
                await Promise.all([refreshModels(), refreshCache()]);
                setToastInfo(`已删除模型：${key}`);
              } catch (err) {
                setToastError(err instanceof Error ? err.message : "删除模型失败");
              }
            }}
            onInstallMuScriptorRuntime={async () => {
              try {
                const { task } = await omipClient.installMuScriptorRuntime();
                setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
              } catch (err) {
                setToastError(err instanceof Error ? err.message : "安装 MuScriptor 运行组件失败");
              }
            }}
            onRefreshModels={refreshModels}
            onRefreshMuScriptor={refreshModels}
          />
        </div>
      )}

      {activeTab === "tasks" && (
        <div key="tasks" className="ojo-page-enter flex-1 flex min-h-0">
          <TasksPage
            tasks={tasks}
            logs={logs}
            cacheStats={cacheStats}
            systemInfo={systemInfo}
            onCancelTask={async (id) => {
              await omipClient.cancelTask(id);
            }}
            onClearFinished={async () => {
              await omipClient.clearTasks();
              const tRes = await omipClient.listTasks();
              setTasks(tRes.tasks);
            }}
            onForceKillBackend={async () => {
              setMainPlaying(false);
              setStemPlaying(false);
              lastLoadedSongIdRef.current = null;
              setWaveformPeaks([]);
              setMidiData(null);
              setSourceDiagnosis(null);
              await omipClient.forceKillAndRestartBackend();
              const [tRes, sys] = await Promise.all([
                omipClient.listTasks(),
                omipClient.getSystemInfo(),
                refreshSongs(),
              ]);
              setTasks(tRes.tasks);
              setSystemInfo(sys);
              setToastInfo("已强制清理 Python 后端并释空显存，新后端已就绪重连。");
            }}
            onRefreshCache={refreshCache}
            onCleanCache={handleCleanCache}
          />
        </div>
      )}

      {activeTab === "settings" && (
        <div key="settings" className="ojo-page-enter flex-1 flex min-h-0">
          <SettingsPage
            settings={settings}
            systemInfo={systemInfo}
            models={models}
            muscriptorStatus={muscriptorStatus}
            ggufStatus={ggufStatus}
            cacheStats={cacheStats}
            updateCheck={updateCheck}
            checkingUpdate={checkingUpdate}
            downloadingUpdate={downloadingUpdate}
            updateDownloadProgress={updateDownloadProgress}
            updateDownloadStage={updateDownloadStage}
            readyInstallerPath={readyInstallerPath}
            installingUpdate={installingUpdate}
            updateMsg={updateMsg}
            onSaveSettings={handleSaveSettings}
            onCleanCache={async (cats) => {
              await handleCleanCache(cats);
            }}
            onCheckUpdate={handleCheckUpdate}
            onDownloadUpdate={handleDownloadUpdate}
            onRequestImmediateUpdate={() => setUpdateConfirmOpen(true)}
            ffmpegStatus={ffmpegStatus}
            ffmpegTask={tasks.find((tk) => tk.kind === "ffmpeg_install") ?? null}
            onInstallFfmpeg={handleInstallFfmpeg}
            onCancelFfmpeg={handleCancelFfmpeg}
          />
        </div>
      )}

      {/* 发现新版本轻提示卡 */}
      {updateCheck?.available && !updateBannerDismissed && activeTab !== "settings" && (
        <div className="ojo-modal-enter fixed bottom-4 left-4 z-40 max-w-sm rounded-[10px] border border-primary/45 bg-surface px-3.5 py-2.5 shadow-dropdown flex items-center gap-3 text-[12px]">
          <Sparkles className="w-4 h-4 text-primary shrink-0" />
          <div className="min-w-0 flex-1">
            <div className="font-semibold text-ink-primary">
              {t("settings.foundVer", { ver: updateCheck.latest_version ?? "" })}
            </div>
            <div className="text-[11px] text-ink-secondary">
              {readyInstallerPath ? t("app.updateReadyDesc") : t("app.updateCheckDesc")}
            </div>
          </div>
          <Button
            size="sm"
            variant={readyInstallerPath ? "secondary" : "primary"}
            onClick={() => {
              if (readyInstallerPath) {
                setUpdateConfirmOpen(true);
              } else {
                setActiveTab("settings");
              }
              setUpdateBannerDismissed(true);
            }}
          >
            {readyInstallerPath ? t("settings.installUpdate") : t("app.updateNow")}
          </Button>
          <button
            type="button"
            onClick={() => setUpdateBannerDismissed(true)}
            className="p-1 text-ink-secondary hover:text-ink-primary shrink-0"
            aria-label={t("app.updateLater")}
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* 软件静默更新二次确认弹窗（下载完弹出 / 点击「立即更新」弹出） */}
      {updateConfirmOpen && readyInstallerPath && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="omip-update-confirm-title"
        >
          <div className="ojo-modal-enter w-full max-w-md rounded-[12px] border border-line-strong bg-surface p-5 shadow-modal space-y-4">
            <div className="flex items-start gap-3">
              <div className="h-9 w-9 rounded-[9px] bg-primary/15 border border-primary/35 flex items-center justify-center shrink-0">
                <ArrowUpCircle className="w-5 h-5 text-primary" />
              </div>
              <div className="min-w-0 flex-1">
                <h3
                  id="omip-update-confirm-title"
                  className="text-[15px] font-semibold text-ink-primary"
                >
                  {t("app.updateConfirmTitle", {
                    ver: readyUpdateVersion ?? updateCheck?.latest_version ?? "",
                  })}
                </h3>
                <p className="text-[12px] text-ink-secondary mt-0.5">
                  {t("app.updateConfirmSub")}
                </p>
              </div>
            </div>

            <div className="rounded-[9px] border border-status-warning/45 bg-status-warning/10 p-3 flex items-start gap-2.5 text-[12px] text-status-warning leading-relaxed">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <div>
                <strong>{t("app.updateWarnBold")}</strong>
                {t("app.updateWarnBody")}
              </div>
            </div>

            <p className="text-[12px] text-ink-secondary leading-relaxed">
              {t("app.updatePreserve")}
            </p>

            <div className="flex items-center justify-end gap-2.5 pt-1">
              <Button
                size="sm"
                variant="outline"
                disabled={installingUpdate}
                onClick={() => setUpdateConfirmOpen(false)}
              >
                {t("common.cancel")}
              </Button>
              <Button
                size="sm"
                variant="primary"
                feedback={installingUpdate ? "loading" : "idle"}
                disabled={installingUpdate}
                onClick={() => void handleConfirmImmediateUpdate()}
              >
                {installingUpdate ? t("app.preparingUpdate") : t("settings.installUpdate")}
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* 缺模型直达下载 & 硬件超载保护前置弹窗 */}
      <PreflightGuardModal
        guard={preflightGuard}
        onClose={() => setPreflightGuard(null)}
        onGoModels={(fk) => openModelsForKey(fk)}
      />

      {/* 全局正向成功提示 Toast */}
      {toastInfo && (
        <div className="ojo-modal-enter fixed bottom-16 right-4 z-50 max-w-md rounded-[10px] border border-status-success/45 bg-surface px-3.5 py-2.5 shadow-modal flex items-center justify-between gap-3 text-[12px]">
          <span className="text-status-success font-medium break-words">{toastInfo}</span>
          <button
            type="button"
            onClick={() => setToastInfo(null)}
            className="p-1 text-ink-secondary hover:text-ink-primary shrink-0"
            aria-label={t("app.closeNotice")}
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* 全局错误轻提示 Toast */}
      {toastError && (
        <div className="ojo-modal-enter fixed bottom-4 right-4 z-50 max-w-md rounded-[10px] border border-line-strong bg-surface px-3.5 py-2.5 shadow-modal flex items-center justify-between gap-2.5 text-[12px]">
          <span className="text-ink-primary break-words flex-1">{toastError}</span>
          {toastErrorAction && (
            <Button
              size="sm"
              variant="primary"
              className="shrink-0"
              onClick={() => {
                toastErrorAction.onClick();
                setToastError(null);
                setToastErrorAction(null);
              }}
            >
              {toastErrorAction.label}
            </Button>
          )}
          <button
            type="button"
            onClick={() => {
              setToastError(null);
              setToastErrorAction(null);
            }}
            className="p-1 text-ink-secondary hover:text-ink-primary shrink-0"
            aria-label={t("app.closeTip")}
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
};

export default App;
