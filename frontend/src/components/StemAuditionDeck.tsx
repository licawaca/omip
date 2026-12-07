// 左下角独立分轨波形播放器（图 14 蓝框）：
// 拥有独立 <audio> 池、独立进度游标、独立循环开关与可拖动蓝色竖线的真实分轨波形画布；
// 彻底与顶部「原曲 ↔ MIDI」主走带解耦，并在开始播放时自动互斥暂停顶部走带。
import React, { useEffect, useMemo, useRef, useState } from "react";
import { Play, Pause, Square, Repeat, AudioLines } from "lucide-react";
import { omipClient } from "../api/client";
import {
  attachAudioElement,
  cancelAudioRamp,
  detachAudioElement,
  rampAudioVolume,
  resumeAudioContext,
  setAudioVolumeSmooth,
  sleepMs,
  waitForAudioSeeked,
} from "../utils/audioRamp";
import type { StemMixerState } from "./TransportBar";
import { useI18n } from "../i18n";
import type { SongSummary, StemSummary } from "../types/api";

export interface StemAuditionDeckProps {
  song: SongSummary | null;
  stems: StemSummary[];
  stemMixerMap: Record<string, StemMixerState>;
  playing: boolean;
  onPlayingChange: (playing: boolean) => void;
  pauseNonce: number;
  spaceBound?: boolean;
  stemLabelMap?: Record<string, { label: string; color: string }>;
}

function fmtTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.0";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const tenths = Math.floor((sec % 1) * 10);
  return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}.${tenths}`;
}

export const StemAuditionDeck: React.FC<StemAuditionDeckProps> = ({
  song,
  stems,
  stemMixerMap,
  playing,
  onPlayingChange,
  pauseNonce,
  spaceBound: _spaceBound = false,
  stemLabelMap,
}) => {
  const { t } = useI18n();
  const poolRef = useRef<Map<string, HTMLAudioElement>>(new Map());
  const waveContainerRef = useRef<HTMLDivElement>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement>(null);

  const [stemTime, setStemTime] = useState(0);
  const stemTimeRef = useRef(0);
  const lastResyncRef = useRef<Map<string, number>>(new Map());
  const [stemLoop, setStemLoop] = useState(false);
  const [scrubbing, setScrubbing] = useState(false);
  const scrubbingRef = useRef(false);
  const scrubBusyRef = useRef(false);
  const pauseFadeBusyRef = useRef(false);
  const postSeekGuardUntilRef = useRef(0);
  const scrubOpIdRef = useRef(0);
  const playSessionIdRef = useRef(0);
  const fadeOutPromiseRef = useRef<Promise<void>>(Promise.resolve());
  const playingRef = useRef(playing);
  playingRef.current = playing;
  const stemMixerRef = useRef(stemMixerMap);
  stemMixerRef.current = stemMixerMap;
  const audibleKeysRef = useRef<string[]>([]);
  const isStemAudioBusy = () => scrubBusyRef.current || pauseFadeBusyRef.current;
  const [peaks, setPeaks] = useState<[number, number][]>([]);
  const [loadingWave, setLoadingWave] = useState(false);

  const selectedKeys = useMemo(
    () =>
      stems
        .filter((s) => stemMixerMap[s.key]?.selected ?? true)
        .map((s) => s.key),
    [stems, stemMixerMap]
  );
  const audibleKeys = useMemo(() => {
    const selectedStems = stems.filter((st) => stemMixerMap[st.key]?.selected ?? true);
    const anySolo = selectedStems.some((st) => stemMixerMap[st.key]?.solo);
    return selectedStems
      .filter((st) => {
        const m = stemMixerMap[st.key] ?? {
          selected: true,
          volume: 0.9,
          muted: false,
          solo: false,
        };
        return !m.muted && (!anySolo || m.solo) && m.volume > 0.001;
      })
      .map((st) => st.key);
  }, [stems, stemMixerMap]);
  const selectedSignature = selectedKeys.join(",");
  const audibleSignature = audibleKeys.join(",");
  audibleKeysRef.current = audibleKeys;
  const hasStems = stems.length > 0;
  const duration = useMemo(
    () => Math.max(song?.duration ?? 0, ...stems.map((s) => s.duration || 0), 0.1),
    [song?.duration, stems]
  );

  // 计算当前试听波形主色（单轨用其轨色，多轨混合用琥珀标识色）
  const waveColor = useMemo(() => {
    if (selectedKeys.length === 1 && stemLabelMap?.[selectedKeys[0].toLowerCase()]) {
      return stemLabelMap[selectedKeys[0].toLowerCase()].color;
    }
    return "var(--color-audio-stem)";
  }, [selectedKeys, stemLabelMap]);

  // 维护当前曲目的独立分轨 <audio> 池
  useEffect(() => {
    const pool = poolRef.current;
    const valid = new Set(stems.map((s) => s.key));

    for (const [k, el] of pool.entries()) {
      if (!valid.has(k)) {
        el.pause();
        detachAudioElement(el);
        el.removeAttribute("src");
        pool.delete(k);
      }
    }

    for (const st of stems) {
      const url = omipClient.mediaUrl(st.media_url);
      let el = pool.get(st.key);
      if (!el) {
        el = new Audio();
        el.crossOrigin = "anonymous";
        el.preload = "none";
        attachAudioElement(el);
        pool.set(st.key, el);
      } else if (!el.crossOrigin) {
        el.crossOrigin = "anonymous";
      }
      if (url && el.src !== url) {
        el.src = url;
        el.currentTime = 0;
      }
    }
  }, [song?.id, stems]);

  useEffect(() => {
    return () => {
      scrubOpIdRef.current += 1;
      playSessionIdRef.current += 1;
      for (const el of poolRef.current.values()) {
        cancelAudioRamp(el);
        el.pause();
        detachAudioElement(el);
        el.removeAttribute("src");
      }
      poolRef.current.clear();
    };
  }, []);

  const getDesiredStemVol = (key: string): number => {
    const m = stemMixerRef.current[key];
    return m ? Math.min(1, Math.max(0, m.volume)) : 0.9;
  };

  const beginSmoothScrubMute = (fadeMs = 20) => {
    const pool = poolRef.current;
    scrubBusyRef.current = true;
    const playingEls: HTMLAudioElement[] = [];
    for (const el of pool.values()) {
      attachAudioElement(el);
      if (!el.paused) playingEls.push(el);
      else {
        cancelAudioRamp(el);
        setAudioVolumeSmooth(el, 0, 0);
      }
    }
    if (playingEls.length === 0) {
      fadeOutPromiseRef.current = Promise.resolve();
      return;
    }
    fadeOutPromiseRef.current = (async () => {
      await Promise.all(playingEls.map((el) => rampAudioVolume(el, 0, fadeMs)));
      await sleepMs(14);
      for (const el of playingEls) {
        if (!el.paused) el.pause();
      }
    })();
  };

  const commitSmoothSeek = async (targetSec: number, withFadeOut = false) => {
    const opId = ++scrubOpIdRef.current;
    scrubBusyRef.current = true;
    const clamped = Math.max(0, Math.min(duration, targetSec));
    stemTimeRef.current = clamped;
    lastResyncRef.current.clear();

    const pool = poolRef.current;
    if (withFadeOut) {
      beginSmoothScrubMute(20);
    }
    await fadeOutPromiseRef.current;
    if (opId !== scrubOpIdRef.current) return;

    const targetKeys = audibleKeysRef.current.length > 0 ? audibleKeysRef.current : stems.map((s) => s.key);
    const seekJobs: Promise<void>[] = [];
    for (const key of targetKeys) {
      const el = pool.get(key);
      if (!el) continue;
      attachAudioElement(el);
      cancelAudioRamp(el);
      setAudioVolumeSmooth(el, 0, 0);
      seekJobs.push(waitForAudioSeeked(el, clamped, 260));
    }
    await Promise.all(seekJobs);
    if (opId !== scrubOpIdRef.current) return;

    if (playingRef.current && audibleKeysRef.current.length > 0) {
      void resumeAudioContext();
      const activePairs = audibleKeysRef.current
        .map((k) => [k, pool.get(k)] as const)
        .filter((pair): pair is readonly [string, HTMLAudioElement] => Boolean(pair[1]));
      await Promise.all(
        activePairs.map(([, el]) => (el.paused ? el.play().catch(() => {}) : Promise.resolve()))
      );
      if (opId !== scrubOpIdRef.current) return;
      await sleepMs(24);
      if (opId !== scrubOpIdRef.current) return;
      await Promise.all(
        activePairs.map(([k, el]) => rampAudioVolume(el, getDesiredStemVol(k), 30))
      );
    } else {
      for (const key of targetKeys) {
        const el = pool.get(key);
        if (el) setAudioVolumeSmooth(el, getDesiredStemVol(key), 0);
      }
    }

    if (opId === scrubOpIdRef.current) {
      postSeekGuardUntilRef.current = performance.now() + 220;
      scrubBusyRef.current = false;
    }
  };

  // 切歌时停止分轨播放并归零
  useEffect(() => {
    scrubOpIdRef.current += 1;
    playSessionIdRef.current += 1;
    scrubBusyRef.current = false;
    pauseFadeBusyRef.current = false;
    scrubbingRef.current = false;
    onPlayingChange(false);
    stemTimeRef.current = 0;
    lastResyncRef.current.clear();
    setStemTime(0);
    for (const el of poolRef.current.values()) {
      cancelAudioRamp(el);
      el.pause();
      if (el.readyState >= 1) {
        el.currentTime = 0;
      }
    }
  }, [song?.id]);

  // 外部互斥暂停指令（例如顶部主播放开播时仅暂停分轨、不归零游标）
  const lastPauseNonceRef = useRef(pauseNonce);
  useEffect(() => {
    if (pauseNonce === lastPauseNonceRef.current) return;
    lastPauseNonceRef.current = pauseNonce;
    scrubOpIdRef.current += 1;
    playSessionIdRef.current += 1;
    scrubBusyRef.current = false;
    const sessionId = playSessionIdRef.current;
    const pool = poolRef.current;
    void (async () => {
      pauseFadeBusyRef.current = true;
      try {
        const playingEntries = [...pool.entries()].filter(([, el]) => !el.paused);
        await Promise.all(playingEntries.map(([, el]) => rampAudioVolume(el, 0, 18)));
        await sleepMs(12);
        if (sessionId !== playSessionIdRef.current || playingRef.current) return;
        for (const [k, el] of pool.entries()) {
          el.pause();
          setAudioVolumeSmooth(el, getDesiredStemVol(k), 0);
        }
      } finally {
        if (sessionId === playSessionIdRef.current) {
          pauseFadeBusyRef.current = false;
        }
      }
    })();
    if (playing) onPlayingChange(false);
  }, [pauseNonce, playing, onPlayingChange]);

  // 拉取已选分轨组合的真实波形峰值（防竞态 + 切歌瞬间清空）
  const waveReqIdRef = useRef(0);
  useEffect(() => {
    const reqId = ++waveReqIdRef.current;
    if (!song || stems.length === 0) {
      setPeaks([]);
      setLoadingWave(false);
      return;
    }
    const keysToFetch = selectedKeys.length > 0 ? selectedKeys : stems.map((s) => s.key);
    setLoadingWave(true);
    void omipClient
      .getStemsWaveform(song.id, keysToFetch, 300)
      .then((res) => {
        if (reqId !== waveReqIdRef.current) return;
        setPeaks(Array.isArray(res.peaks) ? res.peaks : []);
      })
      .catch(() => {
        if (reqId !== waveReqIdRef.current) return;
        setPeaks([]);
      })
      .finally(() => {
        if (reqId === waveReqIdRef.current) setLoadingWave(false);
      });
  }, [song?.id, stems.length, selectedSignature]);

  // 实时同步每条分轨音量 / M / S / 勾选状态（拖动或淡入淡出期间不打断斜坡）
  useEffect(() => {
    if (scrubbingRef.current || isStemAudioBusy()) return;
    const audibleSet = new Set(audibleKeys);
    for (const st of stems) {
      const el = poolRef.current.get(st.key);
      if (!el) continue;
      attachAudioElement(el);
      const mixState = stemMixerMap[st.key] ?? {
        selected: true,
        volume: 0.9,
        muted: false,
        solo: false,
      };
      const audible = audibleSet.has(st.key);
      el.muted = !audible;
      setAudioVolumeSmooth(el, audible ? Math.min(1, Math.max(0, mixState.volume)) : 0, 8);
      if (!audible && !el.paused) {
        el.pause();
      }
    }
  }, [stems, stemMixerMap, audibleSignature]);

  // 响应 playing 与可发声分轨集合启停对应 <audio>（带淡入淡出，避免启停爆音）
  useEffect(() => {
    const sessionId = ++playSessionIdRef.current;
    const pool = poolRef.current;
    if (!playing || !song || !hasStems || audibleKeys.length === 0) {
      void (async () => {
        pauseFadeBusyRef.current = true;
        try {
          const playingEls = [...pool.values()].filter((el) => !el.paused);
          if (playingEls.length > 0) {
            await Promise.all(playingEls.map((el) => rampAudioVolume(el, 0, 18)));
            await sleepMs(12);
          }
          if (sessionId !== playSessionIdRef.current || playingRef.current) return;
          for (const [k, el] of pool.entries()) {
            el.pause();
            setAudioVolumeSmooth(el, getDesiredStemVol(k), 0);
          }
        } finally {
          if (sessionId === playSessionIdRef.current && !playingRef.current) {
            pauseFadeBusyRef.current = false;
          }
        }
      })();
      return;
    }

    pauseFadeBusyRef.current = false;
    void resumeAudioContext();

    const audibleSet = new Set(audibleKeys);
    for (const [key, el] of pool.entries()) {
      if (!audibleSet.has(key)) {
        cancelAudioRamp(el);
        el.pause();
      }
    }

    const cleanups: Array<() => void> = [];
    const target = stemTimeRef.current;

    for (const key of audibleKeys) {
      const el = pool.get(key);
      if (!el) continue;
      attachAudioElement(el, 0);
      el.muted = false;

      const startPlayback = () => {
        if (!playingRef.current || sessionId !== playSessionIdRef.current || scrubbingRef.current) return;
        const curT = stemTimeRef.current;
        const doStart = () => {
          if (!playingRef.current || sessionId !== playSessionIdRef.current || scrubbingRef.current) return;
          cancelAudioRamp(el);
          setAudioVolumeSmooth(el, 0, 0);
          if (el.paused) {
            void el.play().then(() => {
              if (playingRef.current && sessionId === playSessionIdRef.current && !scrubbingRef.current) {
                void rampAudioVolume(el, getDesiredStemVol(key), 26);
              }
            }).catch(() => {});
          } else {
            void rampAudioVolume(el, getDesiredStemVol(key), 26);
          }
        };
        if (el.readyState >= 1 && Math.abs((el.currentTime || 0) - curT) > 0.08) {
          cancelAudioRamp(el);
          setAudioVolumeSmooth(el, 0, 0);
          void waitForAudioSeeked(el, curT, 240).then(doStart);
        } else {
          doStart();
        }
      };

      if (target > 0.05 && el.readyState < 1) {
        cancelAudioRamp(el);
        setAudioVolumeSmooth(el, 0, 0);
        const onLoaded = () => {
          el.removeEventListener("loadedmetadata", onLoaded);
          startPlayback();
        };
        el.addEventListener("loadedmetadata", onLoaded);
        cleanups.push(() => el.removeEventListener("loadedmetadata", onLoaded));
        el.load();
      } else {
        cancelAudioRamp(el);
        setAudioVolumeSmooth(el, 0, 0);
        startPlayback();
      }
    }

    return () => {
      for (const fn of cleanups) fn();
    };
  }, [playing, song?.id, hasStems, audibleSignature]);

  useEffect(() => {
    if (playing && audibleKeys.length === 0) {
      onPlayingChange(false);
    }
  }, [playing, audibleKeys.length, onPlayingChange]);

  // 高帧率时间同步与多轨防漂移（避开尚未缓冲完成的轨道，防止首播反复 seek 消音）
  useEffect(() => {
    if (!playing || !hasStems || audibleKeys.length === 0) return;
    let rafId = 0;
    const tick = () => {
      if (scrubbingRef.current || isStemAudioBusy() || performance.now() < postSeekGuardUntilRef.current) {
        rafId = window.requestAnimationFrame(tick);
        return;
      }
      const pool = poolRef.current;
      const activePairs = audibleKeys
        .map((k) => [k, pool.get(k)] as const)
        .filter((pair): pair is readonly [string, HTMLAudioElement] => Boolean(pair[1]));

      const leaderPair =
        activePairs.find(([, el]) => !el.paused && !el.seeking && el.readyState >= 2) ??
        activePairs[0];

      if (leaderPair) {
        const [leaderKey, leader] = leaderPair;
        if (leader.ended) {
          if (stemLoop) {
            stemTimeRef.current = 0;
            lastResyncRef.current.clear();
            setStemTime(0);
            void commitSmoothSeek(0, false);
          } else {
            for (const el of pool.values()) el.pause();
            onPlayingChange(false);
            stemTimeRef.current = 0;
            lastResyncRef.current.clear();
            setStemTime(0);
            return;
          }
        } else if (!leader.paused && !leader.seeking) {
          const masterTime = leader.currentTime;
          stemTimeRef.current = masterTime;
          setStemTime(masterTime);
          const nowMs = performance.now();
          for (const [key, el] of activePairs) {
            if (key === leaderKey || el.paused || el.seeking || el.readyState < 3) continue;
            const lastMs = lastResyncRef.current.get(key) ?? 0;
            if (Math.abs(el.currentTime - masterTime) > 0.22 && nowMs - lastMs > 900) {
              lastResyncRef.current.set(key, nowMs);
              void (async () => {
                await rampAudioVolume(el, 0, 18);
                await sleepMs(10);
                if (!playingRef.current || scrubbingRef.current || isStemAudioBusy()) return;
                await waitForAudioSeeked(el, masterTime, 200);
                if (!playingRef.current || scrubbingRef.current) return;
                await sleepMs(18);
                void rampAudioVolume(el, getDesiredStemVol(key), 26);
              })();
            }
          }
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [playing, stemLoop, hasStems, audibleSignature, onPlayingChange]);

  // 绘制分轨独立波形与蓝色可拖动竖线
  useEffect(() => {
    const container = waveContainerRef.current;
    const canvas = waveCanvasRef.current;
    if (!container || !canvas) return;

    const draw = () => {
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
      const bg = cs.getPropertyValue("--color-bg").trim() || "#0b0e14";
      const border = cs.getPropertyValue("--color-border").trim() || "#232b3a";
      const playheadColor = cs.getPropertyValue("--color-audio-playhead").trim() || "#5b9dff";
      const inkDisabled = cs.getPropertyValue("--color-text-disabled").trim() || "#6f7a8c";

      let resolvedWave = "#f5c451";
      if (waveColor.startsWith("var(")) {
        const varName = waveColor.slice(4, -1).trim();
        resolvedWave = cs.getPropertyValue(varName).trim() || resolvedWave;
      } else {
        resolvedWave = waveColor;
      }

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, width, height);

      const midY = height / 2;
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(width, midY);
      ctx.stroke();

      if (hasStems && peaks.length > 0) {
        const total = peaks.length;
        ctx.fillStyle = resolvedWave;
        ctx.globalAlpha = selectedKeys.length === 0 ? 0.25 : 0.85;
        for (let px = 0; px < width; px += 2) {
          const idx = Math.min(total - 1, Math.max(0, Math.floor((px / width) * total)));
          const [lo, hi] = peaks[idx];
          const amp = Math.max(Math.abs(lo), Math.abs(hi));
          const barH = Math.max(2, amp * (height * 0.84));
          ctx.fillRect(px, midY - barH / 2, 1.5, barH);
        }
        ctx.globalAlpha = 1;
      } else {
        ctx.fillStyle = inkDisabled;
        ctx.font = "11px Inter, sans-serif";
        const msg = !hasStems
          ? t("deck.noStemsHint")
          : loadingWave
            ? t("deck.loadingWave")
            : t("deck.noWaveData");
        ctx.fillText(msg, 10, midY + 4);
      }

      if (hasStems && duration > 0) {
        const ratio = Math.min(1, Math.max(0, stemTime / duration));
        const x = ratio * width;
        ctx.fillStyle = playheadColor;
        ctx.beginPath();
        ctx.moveTo(x - 4, 0);
        ctx.lineTo(x + 4, 0);
        ctx.lineTo(x, 6);
        ctx.closePath();
        ctx.fill();

        ctx.strokeStyle = playheadColor;
        ctx.lineWidth = scrubbing ? 2 : 1.5;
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
  }, [peaks, stemTime, duration, hasStems, scrubbing, waveColor, selectedKeys.length, loadingWave, t]);

  const updateScrubPosition = (clientX: number) => {
    if (!waveContainerRef.current || !hasStems || duration <= 0) return;
    const rect = waveContainerRef.current.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)));
    const target = ratio * duration;
    stemTimeRef.current = target;
    setStemTime(target);
  };

  const stopStems = () => {
    onPlayingChange(false);
    stemTimeRef.current = 0;
    lastResyncRef.current.clear();
    setStemTime(0);
    void commitSmoothSeek(0, true);
  };

  const finishStemScrub = (e: React.PointerEvent<HTMLDivElement>) => {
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
    void commitSmoothSeek(stemTimeRef.current, false);
  };

  const activeDesc =
    !hasStems
      ? t("deck.noStems")
      : selectedKeys.length === 0
        ? t("deck.noChecked")
        : selectedKeys.length === 1
          ? stemLabelMap?.[selectedKeys[0].toLowerCase()]?.label ?? selectedKeys[0]
          : t("deck.selRatio", { done: selectedKeys.length, total: stems.length });

  return (
    <div className="p-2 border-t border-line bg-surface/95 space-y-1.5 shrink-0">
      <div className="flex items-center justify-between gap-1.5 text-[11px]">
        <div className="flex items-center gap-1 min-w-0">
          <button
            type="button"
            disabled={!hasStems || (!playing && audibleKeys.length === 0)}
            onClick={() => {
              void resumeAudioContext();
              onPlayingChange(!playing);
            }}
            title={
              !hasStems
                ? t("deck.noStems")
                : !playing && audibleKeys.length === 0
                  ? t("deck.noChecked")
                  : playing
                    ? t("transport.pause")
                    : t("transport.play")
            }
            aria-label={playing ? t("transport.pause") : t("transport.play")}
            className={[
              "h-6 px-2 rounded-[6px] border inline-flex items-center gap-1 font-medium transition-all duration-150 active:scale-95 disabled:opacity-40 disabled:pointer-events-none shrink-0",
              playing
                ? "border-primary/70 bg-primary/18 text-primary"
                : "border-line bg-canvas text-ink-primary hover:border-line-strong",
            ].join(" ")}
          >
            {playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            <span>{playing ? t("transport.pause") : t("transport.play")}</span>
          </button>

          <button
            type="button"
            disabled={!hasStems}
            onClick={stopStems}
            title={t("deck.stopTip")}
            aria-label={t("transport.stop")}
            className="h-6 w-6 rounded-[6px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary hover:border-line-strong inline-flex items-center justify-center transition-all duration-150 active:scale-95 disabled:opacity-40 disabled:pointer-events-none shrink-0"
          >
            <Square className="w-2.5 h-2.5" />
          </button>

          <button
            type="button"
            disabled={!hasStems}
            aria-pressed={stemLoop}
            onClick={() => setStemLoop((v) => !v)}
            title={stemLoop ? t("deck.loopOn") : t("deck.loopOff")}
            aria-label={t("transport.loop")}
            className={[
              "h-6 w-6 rounded-[6px] border inline-flex items-center justify-center transition-all duration-150 active:scale-95 disabled:opacity-40 disabled:pointer-events-none shrink-0",
              stemLoop
                ? "border-primary/60 bg-primary/15 text-primary"
                : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
            ].join(" ")}
          >
            <Repeat className="w-3 h-3" />
          </button>

          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-[5px] bg-canvas border border-line text-[10px] text-ink-secondary truncate max-w-[78px]">
            <AudioLines className="w-2.5 h-2.5 text-audio-stem shrink-0" />
            <span className="truncate">{activeDesc}</span>
          </span>
        </div>

        <span className="font-mono text-[10px] tabular-nums text-ink-secondary shrink-0">
          <span className="text-ink-primary font-medium">{fmtTime(stemTime)}</span> /{" "}
          {fmtTime(song?.duration ?? 0)}
        </span>
      </div>

      {/* 独立可拖动分轨波形画布 */}
      <div
        ref={waveContainerRef}
        onPointerDown={(e) => {
          if (e.button !== 0 || !hasStems) return;
          e.preventDefault();
          try {
            e.currentTarget.setPointerCapture(e.pointerId);
          } catch {
            // ignore
          }
          scrubbingRef.current = true;
          setScrubbing(true);
          scrubOpIdRef.current += 1;
          beginSmoothScrubMute(20);
          updateScrubPosition(e.clientX);
        }}
        onPointerMove={(e) => {
          if (!scrubbingRef.current) return;
          updateScrubPosition(e.clientX);
        }}
        onPointerUp={finishStemScrub}
        onPointerCancel={finishStemScrub}
        onLostPointerCapture={finishStemScrub}
        title={hasStems ? t("deck.scrubTip") : undefined}
        className={[
          "h-11 w-full rounded-[6px] border border-line bg-canvas overflow-hidden touch-none",
          hasStems ? (scrubbing ? "cursor-ew-resize" : "cursor-pointer") : "opacity-60",
        ].join(" ")}
      >
        <canvas ref={waveCanvasRef} className="block w-full h-full" />
      </div>
    </div>
  );
};
