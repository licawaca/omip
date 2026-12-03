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
import { getModelReadinessInfo } from "./constants/modelColors";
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
  ModelInfo,
  MuScriptorStatus,
  PostprocessParams,
  SongMidiResponse,
  SongSummary,
  StemPianoDiagnosis,
  SystemInfo,
  TaskRecord,
  UpdateCheckResult,
} from "./types/api";

export const App: React.FC = () => {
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
  const [allowedSources, setAllowedSources] = useState<string[]>(["original"]);
  const [sourceDiagnosis, setSourceDiagnosis] = useState<StemPianoDiagnosis | null>(null);

  const [tasks, setTasks] = useState<TaskRecord[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelDir, setModelDir] = useState("");
  const [muscriptorStatus, setMuscriptorStatus] = useState<MuScriptorStatus | null>(null);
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
  const [workflowMode, setWorkflowMode] = useState<WorkflowMode>("stem_first");
  const [sepModelKey, setSepModelKey] = useState("bs_roformer_6s");
  const [transcribeSource, setTranscribeSource] = useState("piano");
  const [transcribeEngine, setTranscribeEngine] = useState("ensemble_pro");
  const [drawerOpen, setDrawerOpen] = useState(true);

  // 播放试听与时间轴（顶部原曲/MIDI 与左下角分轨波形完全独立、互不混用，切换页面不断音）
  const [currentTime, setCurrentTime] = useState(0);
  const [mainPlaying, setMainPlaying] = useState(false);
  const [mainPauseNonce, setMainPauseNonce] = useState(0);
  const [stemPlaying, setStemPlaying] = useState(false);
  const [stemPauseNonce, setStemPauseNonce] = useState(0);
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

  const selectedSong = useMemo(
    () => songs.find((s) => s.id === selectedSongId) ?? null,
    [songs, selectedSongId]
  );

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
    const [mRes, ms] = await Promise.all([
      omipClient.listModels(),
      omipClient.getMuScriptorStatus(),
    ]);
    setModels(mRes.models);
    setModelDir(mRes.model_dir);
    setMuscriptorStatus(ms);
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
      setAllowedSources(["original"]);
      setSourceDiagnosis(null);
      setFollowPlayhead(true);
      setViewStart(0);
      setViewDuration(Math.max(4, song.duration || 60));
    }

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

    if (song.has_midi) {
      try {
        const midi = await omipClient.getMidi(song.id);
        if (reqId !== detailReqIdRef.current) return;
        setMidiData(midi);
      } catch {
        if (reqId !== detailReqIdRef.current) return;
        setMidiData(null);
      }
    } else {
      setMidiData(null);
    }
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
    selectedSongStemSig,
    loadSelectedSongDetails,
  ]);

  // 切歌时将顶部主走带游标归零并暂停双侧播放器
  useEffect(() => {
    setCurrentTime(0);
    setMainPlaying(false);
    setStemPlaying(false);
    setFollowPlayhead(true);
  }, [selectedSongId]);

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
        setSettings(cfg);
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
              setTasks((prev) => [ev.task, ...prev.filter((t) => t.id !== ev.task.id)]);
              } else if (ev.type === "task_updated") {
              setTasks((prev) => {
                const idx = prev.findIndex((t) => t.id === ev.task.id);
                if (idx === -1) return [ev.task, ...prev];
                const next = [...prev];
                next[idx] = ev.task;
                return next;
              });
              if (ev.task.kind === "update_download") {
                activeUpdateTaskIdRef.current = ev.task.id;
                setDownloadingUpdate(true);
                setUpdateDownloadProgress(ev.task.progress ?? 0);
                setUpdateDownloadStage(ev.task.stage || "正在下载安装包...");
              }
            } else if (ev.type === "task_finished") {
              setTasks((prev) => {
                const idx = prev.findIndex((t) => t.id === ev.task.id);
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
                void refreshSongs();
                void refreshModels();
                void refreshCache();
              } else if (ev.task.status === "failed" && ev.task.error) {
                setToastError(`${ev.task.title} 失败：${ev.task.error}`);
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

  const handleSeparate = async () => {
    if (!selectedSong) return;
    const sepCheck = getModelReadinessInfo("sep", sepModelKey, models, muscriptorStatus);
    if (!sepCheck.ready) {
      setToastError(sepCheck.actionMessage || "所选分轨模型尚未下载，请先前往「模型中心」下载。");
      return;
    }
    manualSourceBySongRef.current[selectedSong.id] = false;
    try {
      const { task } = await omipClient.separateSong(selectedSong.id, sepModelKey);
      setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "提交分轨任务失败");
    }
  };

  const handleTranscribe = async () => {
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
    const transCheck = getModelReadinessInfo("trans", transcribeEngine, models, muscriptorStatus);
    if (!transCheck.ready) {
      setToastError(
        transCheck.actionMessage || "所选转写模型尚未就绪，请先前往「模型中心」配置或下载。"
      );
      return;
    }
    const src = workflowMode === "direct_orig" ? "original" : transcribeSource;
    try {
      const { task } = await omipClient.transcribeSong(selectedSong.id, {
        engine: transcribeEngine,
        source: src,
        muscriptor_instruments:
          transcribeEngine === "muscriptor_medium" ? ["acoustic_piano"] : undefined,
      });
      setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "提交转写任务失败");
    }
  };

  const handleApplyPostprocess = async (params: PostprocessParams) => {
    if (!selectedSong) return;
    setApplyingPost(true);
    try {
      const res = await omipClient.applyPostprocess(selectedSong.id, params);
      setMidiData((prev) =>
        prev ? { ...prev, postprocess_params: params, project: res.project } : null
      );
      if (res.render_task) {
        const rt = res.render_task;
        setTasks((prev) => [rt, ...prev.filter((t) => t.id !== rt.id)]);
      }
      await refreshSongs();
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "应用后处理失败");
    } finally {
      setApplyingPost(false);
    }
  };

  const handleRenderMidi = async () => {
    if (!selectedSong) return;
    try {
      const { task } = await omipClient.renderSongMidi(
        selectedSong.id,
        settings?.soundfont || undefined
      );
      setTasks((prev) => [task, ...prev.filter((t) => t.id !== task.id)]);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "提交音频渲染任务失败");
    }
  };

  const handleExportMidi = async (merged: boolean) => {
    if (!selectedSong) return;
    const stemBase = selectedSong.name.replace(/\.[^.]+$/, "");
    const outPath = await omipClient.pickSavePath(
      `${stemBase}${merged ? "_merged" : ""}.mid`,
      "MIDI 文件",
      ["mid", "midi"]
    );
    if (!outPath) return;
    try {
      const res = await omipClient.exportMidi(selectedSong.id, outPath, merged);
      setToastError(`已导出 MIDI (${res.note_count} 音符): ${res.path}`);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "导出 MIDI 失败");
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
    }
    setMainPlaying(next);
  }, []);

  const handleStemPlayingChange = useCallback((next: boolean) => {
    if (next) {
      setMainPlaying(false);
      setMainPauseNonce((n) => n + 1);
    }
    setStemPlaying(next);
  }, []);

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
  }, []);

  const handleScrubMove = useCallback((sec: number) => {
    setCurrentTime(sec);
  }, []);

  const handleScrubEnd = useCallback((sec: number) => {
    setCurrentTime(sec);
    isScrubbingRef.current = false;
    setMainScrubbing(false);
  }, []);

  const handleCheckUpdate = useCallback(async () => {
    setCheckingUpdate(true);
    setUpdateMsg(null);
    try {
      const res = await omipClient.checkUpdate();
      setUpdateCheck(res);
      if (!res.available) {
        setReadyInstallerPath(null);
        setReadyUpdateVersion(null);
        setUpdateMsg(`当前已是最新版本 v${res.current_version}`);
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

  const runningTaskCount = tasks.filter(
    (t) => t.status === "running" || t.status === "queued"
  ).length;

  const activeSongTask = selectedSong
    ? tasks.find(
        (t) =>
          (t.song_id === selectedSong.id || t.meta?.song_id === selectedSong.id) &&
          (t.status === "running" || t.status === "queued")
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
          <div className="text-[15px] font-medium text-ink-primary">正在唤醒 omip AI 推理后端...</div>
          <div className="text-[13px] text-ink-secondary">
            正在检查本地虚拟环境、CUDA 加速与模型索引
          </div>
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
          <div className="text-[16px] font-semibold text-ink-primary">无法连接本地 AI 后端</div>
          <div className="text-[13px] text-ink-secondary max-w-md">{bootError}</div>
          <Button onClick={() => window.location.reload()}>重新连接</Button>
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
          models={models}
          muscriptorStatus={muscriptorStatus}
          stemPlaying={stemPlaying}
          onStemPlayingChange={handleStemPlayingChange}
          stemPauseNonce={stemPauseNonce}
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
            scrubbing={mainScrubbing}
            onScrubbingChange={handleScrubbingChange}
            playing={mainPlaying}
            onPlayingChange={handleMainPlayingChange}
            pauseNonce={mainPauseNonce}
            rendering={tasks.some(
              (t) =>
                t.kind === "render" &&
                (t.song_id === selectedSong?.id || t.meta?.song_id === selectedSong?.id) &&
                (t.status === "running" || t.status === "queued")
            )}
            onRenderMidi={() => void handleRenderMidi()}
            onUpdateBpm={async (payload) => {
              if (!selectedSong) return;
              await omipClient.updateBpm(selectedSong.id, payload);
              await refreshSongs();
            }}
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
                    取消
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
                  title="拖入音频文件开始分轨与转写"
                  subtitle="流行/多乐器混奏请保持默认「先分轨再转写」，纯钢琴独奏可在左侧切换「原曲直转」"
                />
                <div className="flex items-center justify-center gap-3 text-[13px] text-ink-secondary">
                  <button
                    type="button"
                    onClick={() => setActiveTab("models")}
                    className="inline-flex items-center gap-1.5 hover:text-primary transition-colors"
                  >
                    <Layers className="w-4 h-4" /> 前往模型中心查看模型下载状态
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
                label={`${selectedSong.sample_rate} Hz · ${selectedSong.channels}ch`}
              />
              <PianoRollCanvas
                project={midiData?.project ?? null}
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
                onSeek={handleScrubMove}
                onScrubEnd={handleScrubEnd}
                onScrubbingChange={handleScrubbingChange}
              />
            </div>
          )}
        </main>

        <PostprocessDrawer
          open={drawerOpen}
          onToggleOpen={() => setDrawerOpen((v) => !v)}
          params={midiData?.postprocess_params ?? DEFAULT_POSTPROCESS_PARAMS}
          project={midiData?.project ?? null}
          stems={selectedSong?.stems ?? []}
          applying={applyingPost}
          onApply={(p) => void handleApplyPostprocess(p)}
          onExportMidi={(m) => void handleExportMidi(m)}
          onExportStem={(k, ext) => void handleExportStem(k, ext)}
        />
      </div>

      {activeTab === "models" && (
        <div key="models" className="ojo-page-enter flex-1 flex min-h-0">
          <ModelsPage
            models={models}
            modelDir={modelDir}
            muscriptorStatus={muscriptorStatus}
            tasks={tasks}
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
                setToastError(`已删除模型：${key}`);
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
              setToastError("已强制清理 Python 后端并释空显存，新后端已就绪重连。");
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
          />
        </div>
      )}

      {/* 发现新版本轻提示卡 */}
      {updateCheck?.available && !updateBannerDismissed && activeTab !== "settings" && (
        <div className="ojo-modal-enter fixed bottom-4 left-4 z-40 max-w-sm rounded-[10px] border border-primary/45 bg-surface px-3.5 py-2.5 shadow-dropdown flex items-center gap-3 text-[12px]">
          <Sparkles className="w-4 h-4 text-primary shrink-0" />
          <div className="min-w-0 flex-1">
            <div className="font-semibold text-ink-primary">
              发现新版本 v{updateCheck.latest_version}
            </div>
            <div className="text-[11px] text-ink-secondary">
              {readyInstallerPath
                ? "更新包已下载完毕，点击即可静默更新"
                : "已完成开机检查，可前往「设置与更新」无损升级"}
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
            {readyInstallerPath ? "立即更新" : "前往更新"}
          </Button>
          <button
            type="button"
            onClick={() => setUpdateBannerDismissed(true)}
            className="p-1 text-ink-secondary hover:text-ink-primary shrink-0"
            aria-label="稍后提醒"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* 软件静默更新二次确认弹窗（下载完弹出 / 点击「立即更新」弹出） */}
      {updateConfirmOpen && readyInstallerPath && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-xs p-4"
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
                  是否现在立即更新到 v{readyUpdateVersion ?? updateCheck?.latest_version ?? "新版"}？
                </h3>
                <p className="text-[12px] text-ink-secondary mt-0.5">
                  新版安装包已通过 Ed25519 与 SHA256 安全校验，准备就绪。
                </p>
              </div>
            </div>

            <div className="rounded-[9px] border border-status-warning/45 bg-status-warning/10 p-3 flex items-start gap-2.5 text-[12px] text-status-warning leading-relaxed">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <div>
                <strong>注意：立即更新将会清除当前工程</strong>
                （重启应用后，工作区当前的曲目队列、未导出的 MIDI 与分轨编辑状态将被清空，请确保已导出需要的成果）。
              </div>
            </div>

            <p className="text-[12px] text-ink-secondary leading-relaxed">
              您的已下载 AI 模型、软件设置与 CUDA 运行环境将 100% 保留。确认后软件将关闭并在后台全程静默升级（无安装向导界面），更新完成后自动重新打开新版本。
            </p>

            <div className="flex items-center justify-end gap-2.5 pt-1">
              <Button
                size="sm"
                variant="outline"
                disabled={installingUpdate}
                onClick={() => setUpdateConfirmOpen(false)}
              >
                取消
              </Button>
              <Button
                size="sm"
                variant="primary"
                feedback={installingUpdate ? "loading" : "idle"}
                disabled={installingUpdate}
                onClick={() => void handleConfirmImmediateUpdate()}
              >
                {installingUpdate ? "正在准备升级..." : "立即更新"}
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* 全局轻提示 Toast */}
      {toastError && (
        <div className="ojo-modal-enter fixed bottom-4 right-4 z-50 max-w-md rounded-[10px] border border-line-strong bg-surface px-3.5 py-2.5 shadow-modal flex items-center justify-between gap-3 text-[12px]">
          <span className="text-ink-primary break-words">{toastError}</span>
          <button
            type="button"
            onClick={() => setToastError(null)}
            className="p-1 text-ink-secondary hover:text-ink-primary shrink-0"
            aria-label="关闭提示"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
};

export default App;
