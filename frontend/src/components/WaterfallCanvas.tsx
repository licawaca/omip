import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FileMusic, Grid3X3, Keyboard, PauseCircle, RotateCcw, Volume2, VolumeX } from "lucide-react";
import { Select } from "./ui";
import type { MidiNote, MidiProject } from "../types/api";
import { previewMidiNote } from "../utils/notePreviewSynth";
import { useWebMidi } from "../hooks/useWebMidi";
import { useI18n } from "../i18n";

export interface WaterfallCanvasProps {
  songId?: string | null;
  project: MidiProject | null;
  currentTime: number;
  duration: number;
  playing?: boolean;
  onSwitchToRoll: () => void;
  onSwitchToScore?: () => void;
  isArrangedPreview?: boolean;
  arrangedRange?: [number, number] | null;
  onExitArrangePreview?: () => void;
  onWaitHoldChange?: (holding: boolean) => void;
  onSeek?: (sec: number) => void;
}

const MIN_PITCH = 21; // A0
const MAX_PITCH = 108; // C8
const BLACK_PCS = new Set([1, 3, 6, 8, 10]);

interface KeyRect {
  pitch: number;
  x0: number;
  x1: number;
  isBlack: boolean;
}

function buildKeyRects(width: number): Map<number, KeyRect> {
  const whites: number[] = [];
  for (let p = MIN_PITCH; p <= MAX_PITCH; p++) {
    if (!BLACK_PCS.has(p % 12)) whites.push(p);
  }
  const whiteW = width / whites.length;
  const rects = new Map<number, KeyRect>();
  const wIdxMap = new Map<number, number>();
  whites.forEach((p, idx) => {
    wIdxMap.set(p, idx);
    rects.set(p, {
      pitch: p,
      x0: idx * whiteW,
      x1: (idx + 1) * whiteW,
      isBlack: false,
    });
  });

  const blackW = Math.max(3, whiteW * 0.62);
  for (let p = MIN_PITCH; p <= MAX_PITCH; p++) {
    if (BLACK_PCS.has(p % 12)) {
      const leftIdx = wIdxMap.get(p - 1) ?? 0;
      const boundary = (leftIdx + 1) * whiteW;
      const x0 = Math.max(0, boundary - blackW / 2);
      rects.set(p, {
        pitch: p,
        x0,
        x1: Math.min(width, x0 + blackW),
        isBlack: true,
      });
    }
  }
  return rects;
}

interface TargetCluster {
  startSec: number;
  notes: MidiNote[];
  pitches: number[];
}

export const WaterfallCanvas: React.FC<WaterfallCanvasProps> = ({
  songId = null,
  project,
  currentTime,
  playing = false,
  onSwitchToRoll,
  onSwitchToScore,
  isArrangedPreview = false,
  arrangedRange = null,
  onExitArrangePreview,
  onWaitHoldChange,
  onSeek,
}) => {
  const { t } = useI18n();
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [lookaheadSec, setLookaheadSec] = useState<number>(3.0);
  const [waitMode, setWaitMode] = useState<boolean>(false);
  const [showFingering, setShowFingering] = useState<boolean>(true);
  const [localMonitor, setLocalMonitor] = useState<boolean>(true);
  const [waitHold, setWaitHold] = useState<boolean>(false);
  const [clusterCursor, setClusterCursor] = useState<number>(0);
  const [matchedInCluster, setMatchedInCluster] = useState<Set<number>>(() => new Set());
  const [wrongFlashMap, setWrongFlashMap] = useState<Map<number, number>>(() => new Map());
  const [hitCount, setHitCount] = useState<number>(0);
  const [wrongCount, setWrongCount] = useState<number>(0);
  const [combo, setCombo] = useState<number>(0);

  const flatNotes = useMemo(() => {
    if (!project) return [] as MidiNote[];
    const arr: MidiNote[] = [];
    for (const tr of project.tracks) {
      if (tr.is_drum) continue;
      for (const n of tr.notes) {
        if (n.pitch < MIN_PITCH || n.pitch > MAX_PITCH) continue;
        arr.push(n);
      }
    }
    arr.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
    return arr;
  }, [project]);

  const clusters = useMemo<TargetCluster[]>(() => {
    if (!flatNotes.length) return [];
    const list: TargetCluster[] = [];
    let curGroup: MidiNote[] = [flatNotes[0]];
    let anchor = flatNotes[0].start;
    for (let i = 1; i < flatNotes.length; i++) {
      const n = flatNotes[i];
      if (n.start - anchor <= 0.045) {
        curGroup.push(n);
      } else {
        const pset = Array.from(new Set(curGroup.map((x) => x.pitch))).sort((a, b) => a - b);
        list.push({ startSec: anchor, notes: curGroup, pitches: pset });
        curGroup = [n];
        anchor = n.start;
      }
    }
    const pset = Array.from(new Set(curGroup.map((x) => x.pitch))).sort((a, b) => a - b);
    list.push({ startSec: anchor, notes: curGroup, pitches: pset });
    return list;
  }, [flatNotes]);

  const waitStateRef = useRef({
    waitMode,
    waitHold,
    clusterCursor,
    matchedInCluster,
    clusters,
    currentTime,
  });
  waitStateRef.current = {
    waitMode,
    waitHold,
    clusterCursor,
    matchedInCluster,
    clusters,
    currentTime,
  };

  const handleUserNoteOn = useCallback((pitch: number) => {
    const st = waitStateRef.current;
    if (!st.waitMode || !st.clusters.length) return;
    const cl = st.clusters[st.clusterCursor];
    if (!cl) return;

    // 仅在等待暂停态，或播放头临近目标簇前 0.25s 内判定命中与错音
    const delta = cl.startSec - st.currentTime;
    if (!st.waitHold && delta > 0.25) return;

    if (cl.pitches.includes(pitch)) {
      const nextSet = new Set(st.matchedInCluster);
      if (!nextSet.has(pitch)) {
        nextSet.add(pitch);
        const allDone = cl.pitches.every((p) => nextSet.has(p));
        if (allDone) {
          setHitCount((c) => c + cl.pitches.length);
          setCombo((c) => c + 1);
          setMatchedInCluster(new Set());
          setClusterCursor((idx) => Math.min(st.clusters.length, idx + 1));
          setWaitHold(false);
        } else {
          setMatchedInCluster(nextSet);
        }
      }
    } else if (st.waitHold || Math.abs(delta) <= 0.16) {
      setWrongCount((c) => c + 1);
      setCombo(0);
      setWrongFlashMap((prev) => {
        const next = new Map(prev);
        next.set(pitch, performance.now() + 260);
        return next;
      });
    }
  }, []);

  const webMidi = useWebMidi({
    enabled: true,
    localMonitor,
    onNoteOn: handleUserNoteOn,
  });

  // 切歌 / 重置 / 跳转时同步校准等待游标
  const resetPractice = useCallback(() => {
    const idx = clusters.findIndex((c) => c.startSec >= Math.max(0, currentTime - 0.04));
    setClusterCursor(idx >= 0 ? idx : clusters.length);
    setMatchedInCluster(new Set());
    setWaitHold(false);
    setHitCount(0);
    setWrongCount(0);
    setCombo(0);
  }, [clusters, currentTime]);

  useEffect(() => {
    resetPractice();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [songId, project?.note_count]);

  // 检测用户手动往回拖进度条时重定位游标
  const prevTimeRef = useRef(currentTime);
  useEffect(() => {
    const prevT = prevTimeRef.current;
    prevTimeRef.current = currentTime;
    if (currentTime < prevT - 0.3 || currentTime > prevT + 0.8) {
      const idx = clusters.findIndex((c) => c.startSec >= Math.max(0, currentTime - 0.04));
      setClusterCursor(idx >= 0 ? idx : clusters.length);
      setMatchedInCluster(new Set());
      setWaitHold(false);
    }
  }, [currentTime, clusters]);

  // Wait Mode 播放头到达判定：到达目标簇时刻未全数按对 -> 立刻冻结播放等待弹对
  useEffect(() => {
    if (!waitMode || !playing) {
      if (waitHold) setWaitHold(false);
      return;
    }
    const cl = clusters[clusterCursor];
    if (!cl) {
      if (waitHold) setWaitHold(false);
      return;
    }
    if (currentTime >= cl.startSec - 0.02) {
      const allDone = cl.pitches.every((p) => matchedInCluster.has(p));
      if (!allDone && !waitHold) {
        onWaitHoldChange?.(true);
        setWaitHold(true);
        if (currentTime > cl.startSec + 0.08) {
          onSeek?.(cl.startSec);
        }
      }
    }
  }, [waitMode, playing, clusters, clusterCursor, matchedInCluster, currentTime, waitHold, onSeek, onWaitHoldChange]);

  useEffect(() => {
    onWaitHoldChange?.(waitMode && waitHold);
  }, [waitMode, waitHold, onWaitHoldChange]);

  useEffect(() => {
    return () => {
      onWaitHoldChange?.(false);
    };
  }, [onWaitHoldChange]);

  // 定时清理错音红色闪烁状态
  useEffect(() => {
    if (wrongFlashMap.size === 0) return;
    const t = window.setTimeout(() => {
      const now = performance.now();
      setWrongFlashMap((prev) => {
        const next = new Map<number, number>();
        prev.forEach((exp, p) => {
          if (exp > now) next.set(p, exp);
        });
        return next;
      });
    }, 140);
    return () => window.clearTimeout(t);
  }, [wrongFlashMap]);

  const waitTargetsMap = useMemo(() => {
    const map = new Map<number, { finger: number; matched: boolean }>();
    if (!waitMode) return map;
    const cl = clusters[clusterCursor];
    if (!cl) return map;
    if (cl.startSec - currentTime <= 0.35 || waitHold) {
      for (const n of cl.notes) {
        map.set(n.pitch, {
          finger: n.finger ?? 0,
          matched: matchedInCluster.has(n.pitch),
        });
      }
    }
    return map;
  }, [waitMode, clusters, clusterCursor, currentTime, waitHold, matchedInCluster]);

  const activeChord = useMemo(() => {
    const chords = project?.chords ?? [];
    for (let i = 0; i < chords.length; i++) {
      if (currentTime >= chords[i].start && currentTime <= chords[i].end) {
        return {
          current: chords[i].symbol,
          next: chords[i + 1]?.symbol ?? "",
        };
      }
    }
    return { current: "", next: "" };
  }, [project?.chords, currentTime]);

  const firstTs = project?.time_signatures?.[0];
  const tsText = firstTs ? `${firstTs.numerator}/${firstTs.denominator}` : "4/4";

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    const draw = () => {
      const width = container.clientWidth;
      const height = container.clientHeight;
      if (width <= 10 || height <= 10) return;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const pw = Math.floor(width * dpr);
      const ph = Math.floor(height * dpr);
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const kbH = Math.max(66, Math.min(118, Math.round(height * 0.2)));
      const rollH = Math.max(60, height - kbH);
      const pxPerSec = rollH / lookaheadSec;
      const rects = buildKeyRects(width);

      // 背景
      ctx.fillStyle = "#0b0e14";
      ctx.fillRect(0, 0, width, height);

      // 61 键等适配音域边界外暗幕
      if (arrangedRange) {
        const [loP, hiP] = arrangedRange;
        const rLo = rects.get(loP);
        const rHi = rects.get(hiP);
        ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
        if (rLo && rLo.x0 > 0) {
          ctx.fillRect(0, 0, rLo.x0, rollH);
        }
        if (rHi && rHi.x1 < width) {
          ctx.fillRect(rHi.x1, 0, width - rHi.x1, rollH);
        }
      }

      // 八度垂直参照线
      ctx.strokeStyle = "#1a2130";
      ctx.lineWidth = 1;
      for (let p = MIN_PITCH; p <= MAX_PITCH; p++) {
        if (p % 12 === 0) {
          const r = rects.get(p);
          if (r) {
            ctx.beginPath();
            ctx.moveTo(r.x0, 0);
            ctx.lineTo(r.x0, rollH);
            ctx.stroke();
          }
        }
      }

      // 滚动小节线
      const downbeats = project?.downbeats ?? [];
      if (downbeats.length > 0) {
        ctx.strokeStyle = "#263144";
        ctx.lineWidth = 1;
        for (const db of downbeats) {
          if (db >= currentTime && db <= currentTime + lookaheadSec) {
            const y = rollH - (db - currentTime) * pxPerSec;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(width, y);
            ctx.stroke();
          }
        }
      }

      // 下落音符条（统一钢琴蓝 #5b9dff）
      const tMax = currentTime + lookaheadSec;
      const activeKeys = new Set<number>();

      for (const n of flatNotes) {
        if (n.start > tMax) break;
        if (n.end < currentTime) continue;
        const r = rects.get(n.pitch);
        if (!r) continue;

        const yBot = rollH - (n.start - currentTime) * pxPerSec;
        const yTop = rollH - (n.end - currentTime) * pxPerSec;
        const drawTop = Math.max(0, yTop);
        const drawBot = Math.min(rollH, yBot);
        const barH = drawBot - drawTop;

        if (barH > 0.5) {
          const pad = r.x1 - r.x0 > 5 ? 1 : 0.3;
          const bx = r.x0 + pad;
          const bw = Math.max(2, r.x1 - r.x0 - pad * 2);
          ctx.fillStyle = "#5b9dff";
          ctx.fillRect(bx, drawTop, bw, barH);
          ctx.strokeStyle = "#a4cbff";
          ctx.lineWidth = 0.8;
          ctx.strokeRect(bx, drawTop, bw, Math.max(1, barH));
          if (showFingering && n.finger && n.finger >= 1 && n.finger <= 5 && barH >= 13 && bw >= 8) {
            ctx.fillStyle = "#0b0e14";
            ctx.font = "bold 10px monospace";
            ctx.textAlign = "center";
            ctx.fillText(String(n.finger), bx + bw / 2, drawBot - 3);
            ctx.textAlign = "left";
          }
        }

        if (n.start <= currentTime && n.end >= currentTime) {
          activeKeys.add(n.pitch);
        }
      }

      // 击键准星亮线（Wait Mode 冻结时高亮提醒）
      ctx.fillStyle = waitHold ? "#f5c451" : "#33405a";
      ctx.fillRect(0, rollH - 2, width, waitHold ? 3 : 2);

      // 绘制底部 88 键白键
      for (let p = MIN_PITCH; p <= MAX_PITCH; p++) {
        const r = rects.get(p);
        if (!r || r.isBlack) continue;
        const hit = activeKeys.has(p);
        const userPressed = webMidi.activePitches.has(p);
        const wrongFlash = wrongFlashMap.has(p);
        const waitTgt = waitTargetsMap.get(p);
        const inRange = !arrangedRange || (p >= arrangedRange[0] && p <= arrangedRange[1]);
        if (wrongFlash) {
          ctx.fillStyle = "#e87979";
        } else if (userPressed) {
          ctx.fillStyle = "#34d399";
        } else if (waitTgt && !waitTgt.matched) {
          ctx.fillStyle = "#93c5fd";
        } else if (hit) {
          ctx.fillStyle = "#5b9dff";
        } else {
          ctx.fillStyle = inRange ? "#dde3ee" : "#555d6e";
        }
        ctx.fillRect(r.x0, rollH, Math.max(1, r.x1 - r.x0 - 0.8), kbH);
        ctx.strokeStyle = waitTgt && !waitTgt.matched ? "#f5c451" : "#1b2230";
        ctx.lineWidth = waitTgt && !waitTgt.matched ? 1.5 : 0.8;
        ctx.strokeRect(r.x0, rollH, Math.max(1, r.x1 - r.x0 - 0.8), kbH);
        if (waitTgt && waitTgt.finger >= 1 && r.x1 - r.x0 >= 9) {
          ctx.fillStyle = "#0b0e14";
          ctx.font = "bold 11px monospace";
          ctx.textAlign = "center";
          ctx.fillText(String(waitTgt.finger), (r.x0 + r.x1) / 2, rollH + kbH - 16);
          ctx.textAlign = "left";
        } else if (p % 12 === 0 && r.x1 - r.x0 >= 9) {
          ctx.fillStyle = hit ? "#0b0e14" : "#4b5568";
          ctx.font = "9px monospace";
          ctx.fillText(`C${Math.floor(p / 12) - 1}`, r.x0 + 2, height - 5);
        }
      }

      // 绘制底部黑键
      const blackH = Math.round(kbH * 0.62);
      for (let p = MIN_PITCH; p <= MAX_PITCH; p++) {
        const r = rects.get(p);
        if (!r || !r.isBlack) continue;
        const hit = activeKeys.has(p);
        const userPressed = webMidi.activePitches.has(p);
        const wrongFlash = wrongFlashMap.has(p);
        const waitTgt = waitTargetsMap.get(p);
        if (wrongFlash) {
          ctx.fillStyle = "#e87979";
        } else if (userPressed) {
          ctx.fillStyle = "#10b981";
        } else if (waitTgt && !waitTgt.matched) {
          ctx.fillStyle = "#60a5fa";
        } else if (hit) {
          ctx.fillStyle = "#3c7ee0";
        } else {
          ctx.fillStyle = "#171c27";
        }
        ctx.fillRect(r.x0, rollH, r.x1 - r.x0, blackH);
        ctx.strokeStyle = waitTgt && !waitTgt.matched ? "#f5c451" : hit || userPressed ? "#ffffff" : "#2d374c";
        ctx.lineWidth = waitTgt && !waitTgt.matched ? 1.4 : 0.8;
        ctx.strokeRect(r.x0, rollH, r.x1 - r.x0, blackH);
        if (waitTgt && waitTgt.finger >= 1 && r.x1 - r.x0 >= 8) {
          ctx.fillStyle = "#0b0e14";
          ctx.font = "bold 9px monospace";
          ctx.textAlign = "center";
          ctx.fillText(String(waitTgt.finger), (r.x0 + r.x1) / 2, rollH + blackH - 5);
          ctx.textAlign = "left";
        }
      }
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [
    flatNotes,
    project?.downbeats,
    currentTime,
    lookaheadSec,
    arrangedRange,
    showFingering,
    waitHold,
    webMidi.activePitches,
    wrongFlashMap,
    waitTargetsMap,
  ]);

  const handleKeyboardClick = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const kbH = Math.max(66, Math.min(118, Math.round(rect.height * 0.2)));
    const rollH = rect.height - kbH;
    if (y < rollH) return;

    const rects = buildKeyRects(rect.width);
    const blackH = Math.round(kbH * 0.62);
    if (y <= rollH + blackH) {
      for (let p = MIN_PITCH; p <= MAX_PITCH; p++) {
        const r = rects.get(p);
        if (r && r.isBlack && x >= r.x0 && x <= r.x1) {
          previewMidiNote(p, 92, 0.25);
          return;
        }
      }
    }
    for (let p = MIN_PITCH; p <= MAX_PITCH; p++) {
      const r = rects.get(p);
      if (r && !r.isBlack && x >= r.x0 && x <= r.x1) {
        previewMidiNote(p, 92, 0.25);
        return;
      }
    }
  };

  return (
    <div className="flex-1 flex flex-col min-h-0 bg-canvas">
      {/* 瀑布流工具栏 */}
      <div className="min-h-8 px-3 py-1 border-b border-line bg-surface flex items-center justify-between gap-2 text-[11px] shrink-0 flex-wrap">
        <div className="flex items-center gap-2 flex-wrap">
          <button
            type="button"
            onClick={onSwitchToRoll}
            className="h-5 px-2 rounded-[5px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 text-[10px] transition-colors"
            title={t("wf.roll")}
          >
            <Grid3X3 className="w-3 h-3" /> {t("wf.roll")}
          </button>
          {onSwitchToScore && (
            <button
              type="button"
              onClick={onSwitchToScore}
              className="h-5 px-2 rounded-[5px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 text-[10px] transition-colors"
              title={t("wf.score")}
            >
              <FileMusic className="w-3 h-3" /> {t("wf.score")}
            </button>
          )}

          {/* USB / 蓝牙 MIDI 琴 & 键盘模拟 & Wait Mode */}
          <div className="flex items-center gap-1 rounded-[5px] border border-line bg-canvas px-1.5 h-5 text-[10px]">
            <span
              className={[
                "inline-block w-1.5 h-1.5 rounded-full shrink-0",
                webMidi.connectedCount > 0 || webMidi.keyboardSim
                  ? "bg-status-success"
                  : "bg-ink-muted",
              ].join(" ")}
            />
            {webMidi.devices.length > 0 ? (
              <Select
                size="xs"
                ariaLabel="MIDI Input Device"
                value={webMidi.selectedDeviceId}
                options={[
                  { value: "all", label: t("wf.allMidi", { count: webMidi.devices.length }) },
                  ...webMidi.devices.map((d) => ({ value: d.id, label: d.name })),
                ]}
                onChange={(val) => webMidi.setSelectedDeviceId(val)}
                menuMinWidth={180}
                className="max-w-[125px]"
              />
            ) : (
              <span className="text-ink-secondary" title={webMidi.permissionError || t("wf.noMidi")}>
                {t("wf.noMidi")}
              </span>
            )}
            <button
              type="button"
              onClick={() => webMidi.setKeyboardSim((v) => !v)}
              className={[
                "px-1 rounded text-[10px] inline-flex items-center gap-0.5 transition-colors",
                webMidi.keyboardSim
                  ? "bg-primary/20 text-primary font-semibold"
                  : "text-ink-secondary hover:text-ink-primary",
              ].join(" ")}
              title={t("wf.kbdHint")}
            >
              <Keyboard className="w-3 h-3" /> {t("wf.kbdPlay")}
            </button>
            <button
              type="button"
              onClick={() => setLocalMonitor((v) => !v)}
              className="px-1 text-ink-secondary hover:text-ink-primary"
              title={localMonitor ? t("wf.monitorTipOn") : t("wf.monitorTipOff")}
            >
              {localMonitor ? <Volume2 className="w-3 h-3" /> : <VolumeX className="w-3 h-3" />}
            </button>
          </div>

          <button
            type="button"
            onClick={() => setWaitMode((v) => !v)}
            className={[
              "h-5 px-2 rounded-[5px] border inline-flex items-center gap-1 text-[10px] font-medium transition-colors",
              waitMode
                ? waitHold
                  ? "border-status-warning bg-status-warning/20 text-status-warning"
                  : "border-primary bg-primary/20 text-primary"
                : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
            ].join(" ")}
            title={t("wf.waitMode")}
          >
            <PauseCircle className="w-3 h-3" />
            {waitMode ? (waitHold ? t("wf.waitHolding") : t("wf.waitActive")) : t("wf.waitMode")}
          </button>

          <button
            type="button"
            onClick={() => setShowFingering((v) => !v)}
            className={[
              "h-5 px-1.5 rounded-[5px] border text-[10px] transition-colors",
              showFingering
                ? "border-primary/45 bg-primary/15 text-primary"
                : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
            ].join(" ")}
            title={t("wf.fingering")}
          >
            {t("wf.fingering")}
          </button>

          {isArrangedPreview && onExitArrangePreview && (
            <div className="inline-flex items-center gap-1.5 rounded-[5px] border border-status-warning/50 bg-status-warning/15 px-2 h-5 text-[10px] text-status-warning font-semibold">
              <span>{t("roll.arrangePreview")}</span>
              <button
                type="button"
                onClick={onExitArrangePreview}
                className="underline hover:text-ink-primary"
              >
                {t("roll.exitPreview")}
              </button>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2.5 text-[11px] font-mono tabular-nums">
          {(waitMode || hitCount > 0 || wrongCount > 0) && (
            <div className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[5px] border border-line bg-canvas text-[10px]">
              <span className="text-status-success">
                {t("wf.hit", {
                  pct: hitCount + wrongCount > 0 ? Math.round((hitCount * 100) / (hitCount + wrongCount)) : 100,
                })}
              </span>
              <span className="text-primary">{t("wf.combo", { count: combo })}</span>
              {wrongCount > 0 && (
                <span className="text-status-error">{t("wf.wrong", { count: wrongCount })}</span>
              )}
              <button
                type="button"
                onClick={resetPractice}
                className="text-ink-secondary hover:text-ink-primary ml-0.5"
                title={t("common.reset")}
              >
                <RotateCcw className="w-2.5 h-2.5" />
              </button>
            </div>
          )}
          {activeChord.current && (
            <span className="px-2 py-0.5 rounded-[5px] border border-primary/40 bg-primary/15 text-primary font-semibold">
              {t("wf.chord")} {activeChord.current}
              {activeChord.next ? ` → ${activeChord.next}` : ""}
            </span>
          )}
          <span className="text-ink-secondary">
            {tsText} · {Math.round(project?.tempo ?? 120)} BPM
          </span>
          <div className="flex items-center gap-1 rounded-[5px] border border-line bg-canvas p-0.5 text-[10px]">
            {[2.0, 3.0, 4.0].map((sec) => (
              <button
                key={sec}
                type="button"
                onClick={() => setLookaheadSec(sec)}
                className={[
                  "h-5 px-1.5 rounded-[4px]",
                  Math.abs(lookaheadSec - sec) < 0.05
                    ? "bg-elevated text-ink-primary font-semibold"
                    : "text-ink-secondary hover:text-ink-primary",
                ].join(" ")}
                title={`${sec}s`}
              >
                {sec}s
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Canvas 主体 */}
      <div ref={containerRef} className="flex-1 min-h-[220px] relative overflow-hidden">
        <canvas
          ref={canvasRef}
          onPointerDown={handleKeyboardClick}
          className="block w-full h-full cursor-pointer"
        />
        {webMidi.keyboardSim && (
          <div className="pointer-events-none absolute top-2 left-1/2 -translate-x-1/2 z-10 rounded-[6px] border border-primary/40 bg-surface/90 px-2.5 py-0.5 text-[10px] font-mono text-ink-secondary shadow-sm whitespace-nowrap">
            {t("wf.kbdHint")}
          </div>
        )}
        {!project && (
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
            <div className="rounded-[8px] border border-line bg-surface px-4 py-2.5 text-[12px] text-ink-secondary shadow-panel">
              {t("wf.emptyHint")}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
