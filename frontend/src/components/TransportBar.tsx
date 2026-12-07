// 顶部极简精工主走带：严格只控制「原曲 (ORIG) ↔ MIDI 合成」同步试听、左右混音滑轨与重渲控制；
// 分轨试听与波形播放已彻底拆离至左下角独立分轨播放器（StemAuditionDeck），互不干扰。
import React, { useEffect, useRef, useState } from "react";
import {
  Play,
  Pause,
  Square,
  Repeat,
  Volume2,
  VolumeX,
  RefreshCw,
  Gauge,
} from "lucide-react";
import { Button, Slider } from "./ui";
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
import type { SongSummary } from "../types/api";
import { useI18n } from "../i18n";

export interface StemMixerState {
  selected: boolean;
  volume: number;
  muted: boolean;
  solo: boolean;
}

export interface TransportBarProps {
  song: SongSummary | null;
  currentTime: number;
  onTimeChange: (sec: number) => void;
  seekNonce?: number;
  scrubbing?: boolean;
  onScrubbingChange?: (scrubbing: boolean) => void;
  playing: boolean;
  onPlayingChange: (playing: boolean) => void;
  pauseNonce?: number;
  spaceBound?: boolean;
  rendering: boolean;
  onRenderMidi: () => void;
  onUpdateBpm: (payload: { bpm?: number; detect?: boolean }) => Promise<void>;
  loopA?: number | null;
  loopB?: number | null;
  onSetLoopA?: () => void;
  onSetLoopB?: () => void;
  onClearLoopAB?: () => void;
  backingMode?: boolean;
  backingBusy?: boolean;
  onToggleBackingMode?: () => void;
  externalHoldPause?: boolean;
}

function fmtTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.0";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const tenths = Math.floor((sec % 1) * 10);
  return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}.${tenths}`;
}

export const TransportBar: React.FC<TransportBarProps> = ({
  song,
  currentTime,
  onTimeChange,
  seekNonce = 0,
  scrubbing = false,
  onScrubbingChange,
  playing,
  onPlayingChange,
  pauseNonce = 0,
  spaceBound = false,
  rendering,
  onRenderMidi,
  onUpdateBpm,
  loopA = null,
  loopB = null,
  onSetLoopA,
  onSetLoopB,
  onClearLoopAB,
  backingMode = false,
  backingBusy = false,
  onToggleBackingMode,
  externalHoldPause = false,
}) => {
  const origAudioRef = useRef<HTMLAudioElement>(null);
  const midiAudioRef = useRef<HTMLAudioElement>(null);

  const [loop, setLoop] = useState(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1.0);
  // 0 = 纯原曲 (ORIG), 0.5 = 柔和恒响度均衡混音 (~80:80), 1 = 纯 MIDI
  const [mix, setMix] = useState(0.5);
  const [masterVol, setMasterVol] = useState(1.0);
  const [masterMuted, setMasterMuted] = useState(false);

  const [bpmDraft, setBpmDraft] = useState("120");
  const [bpmBusy, setBpmBusy] = useState(false);
  const loopARef = useRef<number | null>(loopA);
  loopARef.current = loopA;
  const loopBRef = useRef<number | null>(loopB);
  loopBRef.current = loopB;
  const playbackRateRef = useRef<number>(playbackRate);
  playbackRateRef.current = playbackRate;
  const currentTimeRef = useRef(currentTime);
  currentTimeRef.current = currentTime;
  const effectivePlaying = playing && !externalHoldPause;
  const playingRef = useRef(effectivePlaying);
  playingRef.current = effectivePlaying;
  const propScrubbingRef = useRef(scrubbing);
  propScrubbingRef.current = scrubbing;
  const localScrubbingRef = useRef(false);
  const scrubBusyRef = useRef(false);
  const pauseFadeBusyRef = useRef(false);
  const discreteSeekTimerRef = useRef<number | null>(null);
  const discreteSeekActiveRef = useRef(false);
  const postSeekGuardUntilRef = useRef(0);
  const scrubOpIdRef = useRef(0);
  const playSessionIdRef = useRef(0);
  const fadeOutPromiseRef = useRef<Promise<void>>(Promise.resolve());
  const desiredGainsRef = useRef({ orig: 0.8, midi: 0.8 });

  const isScrubbingNow = () => propScrubbingRef.current || localScrubbingRef.current;
  const isAudioBusy = () => scrubBusyRef.current || pauseFadeBusyRef.current;

  const computeDesiredGains = (mixVal: number, masterVal: number, mutedVal: boolean) => {
    const effMaster = mutedVal ? 0 : masterVal;
    const origCurve = Math.pow(Math.max(0, Math.cos((mixVal * Math.PI) / 2)), 0.65);
    const midiCurve = Math.pow(Math.max(0, Math.sin((mixVal * Math.PI) / 2)), 0.65);
    return {
      orig: Math.min(1, Math.max(0, origCurve * effMaster)),
      midi: Math.min(1, Math.max(0, midiCurve * effMaster)),
    };
  };

  const origUrl = omipClient.mediaUrl(
    backingMode && song?.backing_url ? song.backing_url : song?.media_url
  );
  const midiUrl = omipClient.mediaUrl(song?.rendered_url);
  const effMix = !origUrl && midiUrl ? 1 : mix;

  const clearDiscreteSeekTimer = () => {
    if (discreteSeekTimerRef.current !== null) {
      window.clearTimeout(discreteSeekTimerRef.current);
      discreteSeekTimerRef.current = null;
    }
    discreteSeekActiveRef.current = false;
  };

  const beginSmoothScrubMute = (fadeMs = 20) => {
    const a = origAudioRef.current;
    const m = midiAudioRef.current;
    scrubBusyRef.current = true;
    if (a) attachAudioElement(a);
    if (m) attachAudioElement(m);
    const hasPlayingAudio = Boolean((a && !a.paused) || (m && !m.paused));
    if (!hasPlayingAudio) {
      if (a) {
        cancelAudioRamp(a);
        setAudioVolumeSmooth(a, 0, 0);
      }
      if (m) {
        cancelAudioRamp(m);
        setAudioVolumeSmooth(m, 0, 0);
      }
      fadeOutPromiseRef.current = Promise.resolve();
      return;
    }
    const p = (async () => {
      await Promise.all([
        a && !a.paused ? rampAudioVolume(a, 0, fadeMs) : Promise.resolve(),
        m && !m.paused ? rampAudioVolume(m, 0, fadeMs) : Promise.resolve(),
      ]);
      await sleepMs(14);
      if (a && !a.paused) a.pause();
      if (m && !m.paused) m.pause();
    })();
    fadeOutPromiseRef.current = p;
  };

  const commitSmoothSeek = async (targetSec: number, withFadeOut = false) => {
    const opId = ++scrubOpIdRef.current;
    scrubBusyRef.current = true;
    const clamped = Math.max(0, Math.min(song?.duration ?? targetSec, targetSec));
    currentTimeRef.current = clamped;

    const a = origAudioRef.current;
    const m = midiAudioRef.current;
    if (a) attachAudioElement(a);
    if (m) attachAudioElement(m);

    if (withFadeOut) {
      beginSmoothScrubMute(20);
    }
    await fadeOutPromiseRef.current;
    if (opId !== scrubOpIdRef.current) return;

    if (a) {
      cancelAudioRamp(a);
      setAudioVolumeSmooth(a, 0, 0);
    }
    if (m) {
      cancelAudioRamp(m);
      setAudioVolumeSmooth(m, 0, 0);
    }

    await Promise.all([
      a && origUrl ? waitForAudioSeeked(a, clamped, 260) : Promise.resolve(),
      m && midiUrl ? waitForAudioSeeked(m, clamped, 260) : Promise.resolve(),
    ]);
    if (opId !== scrubOpIdRef.current) return;

    if (playingRef.current) {
      void resumeAudioContext();
      const startJobs: Promise<unknown>[] = [];
      if (a && origUrl && a.paused) startJobs.push(a.play().catch(() => {}));
      if (m && midiUrl && m.paused) startJobs.push(m.play().catch(() => {}));
      if (startJobs.length > 0) {
        await Promise.all(startJobs);
      }
      if (opId !== scrubOpIdRef.current) return;
      await sleepMs(24);
      if (opId !== scrubOpIdRef.current) return;
      const g = desiredGainsRef.current;
      await Promise.all([
        a && origUrl ? rampAudioVolume(a, g.orig, 30) : Promise.resolve(),
        m && midiUrl ? rampAudioVolume(m, g.midi, 30) : Promise.resolve(),
      ]);
    } else {
      const g = desiredGainsRef.current;
      if (a) setAudioVolumeSmooth(a, g.orig, 0);
      if (m) setAudioVolumeSmooth(m, g.midi, 0);
    }

    if (opId === scrubOpIdRef.current) {
      postSeekGuardUntilRef.current = performance.now() + 220;
      scrubBusyRef.current = false;
    }
  };

  // 组件卸载清理定时器
  useEffect(() => {
    return () => {
      scrubOpIdRef.current += 1;
      playSessionIdRef.current += 1;
      clearDiscreteSeekTimer();
      cancelAudioRamp(origAudioRef.current);
      cancelAudioRamp(midiAudioRef.current);
      detachAudioElement(origAudioRef.current);
      detachAudioElement(midiAudioRef.current);
    };
  }, []);

  // 切歌重置主走带（保留用户偏好混音与总音量）
  useEffect(() => {
    scrubOpIdRef.current += 1;
    playSessionIdRef.current += 1;
    clearDiscreteSeekTimer();
    scrubBusyRef.current = false;
    pauseFadeBusyRef.current = false;
    localScrubbingRef.current = false;
    onPlayingChange(false);
    if (origAudioRef.current) {
      attachAudioElement(origAudioRef.current, desiredGainsRef.current.orig);
      cancelAudioRamp(origAudioRef.current);
      origAudioRef.current.pause();
      origAudioRef.current.currentTime = 0;
    }
    if (midiAudioRef.current) {
      attachAudioElement(midiAudioRef.current, desiredGainsRef.current.midi);
      cancelAudioRamp(midiAudioRef.current);
      midiAudioRef.current.pause();
      midiAudioRef.current.currentTime = 0;
    }
    const activeBpm = song?.bpm_user ?? song?.bpm_detected;
    setBpmDraft(activeBpm ? String(Math.round(activeBpm)) : "120");
  }, [song?.id]);

  // 外部互斥暂停指令（例如左侧分轨开始播放时暂停原曲/MIDI，但保留当前播放进度）
  const lastPauseNonceRef = useRef(pauseNonce);
  useEffect(() => {
    if (pauseNonce === lastPauseNonceRef.current) return;
    lastPauseNonceRef.current = pauseNonce;
    scrubOpIdRef.current += 1;
    playSessionIdRef.current += 1;
    clearDiscreteSeekTimer();
    scrubBusyRef.current = false;
    const sessionId = playSessionIdRef.current;
    const a = origAudioRef.current;
    const m = midiAudioRef.current;
    void (async () => {
      pauseFadeBusyRef.current = true;
      try {
        await Promise.all([
          a && !a.paused ? rampAudioVolume(a, 0, 18) : Promise.resolve(),
          m && !m.paused ? rampAudioVolume(m, 0, 18) : Promise.resolve(),
        ]);
        await sleepMs(12);
        if (sessionId !== playSessionIdRef.current || playingRef.current) return;
        a?.pause();
        m?.pause();
        const g = desiredGainsRef.current;
        if (a) setAudioVolumeSmooth(a, g.orig, 0);
        if (m) setAudioVolumeSmooth(m, g.midi, 0);
      } finally {
        if (sessionId === playSessionIdRef.current) {
          pauseFadeBusyRef.current = false;
        }
      }
    })();
    if (playing) onPlayingChange(false);
  }, [pauseNonce, playing, onPlayingChange]);

  useEffect(() => {
    const activeBpm = song?.bpm_user ?? song?.bpm_detected;
    if (activeBpm) setBpmDraft(String(Math.round(activeBpm)));
  }, [song?.bpm_user, song?.bpm_detected]);

  // 同步原曲与 MIDI 播放倍速（保持不变调 preservesPitch）
  useEffect(() => {
    const rate = Math.max(0.5, Math.min(1.5, playbackRate));
    for (const el of [origAudioRef.current, midiAudioRef.current]) {
      if (!el) continue;
      el.playbackRate = rate;
      if ("preservesPitch" in el) {
        (el as HTMLAudioElement & { preservesPitch: boolean }).preservesPitch = true;
      }
    }
  }, [playbackRate, origUrl, midiUrl, song?.id]);

  // 柔和恒响度同步原曲与 MIDI 双轨音量（包含音轨挂载切换；拖动/淡入淡出期间不打断包络）
  useEffect(() => {
    const gains = computeDesiredGains(effMix, masterVol, masterMuted);
    desiredGainsRef.current = gains;
    if (origAudioRef.current) attachAudioElement(origAudioRef.current);
    if (midiAudioRef.current) attachAudioElement(midiAudioRef.current);
    if (isScrubbingNow() || isAudioBusy() || discreteSeekActiveRef.current) return;
    if (origAudioRef.current) {
      setAudioVolumeSmooth(origAudioRef.current, gains.orig, 8);
    }
    if (midiAudioRef.current) {
      setAudioVolumeSmooth(midiAudioRef.current, gains.midi, 8);
    }
  }, [effMix, masterVol, masterMuted, origUrl, midiUrl]);

  // 监听外部画布（波形图 / 钢琴卷帘）开始与结束拖动蓝线
  const prevPropScrubbingRef = useRef(scrubbing);
  useEffect(() => {
    const prev = prevPropScrubbingRef.current;
    prevPropScrubbingRef.current = scrubbing;
    if (scrubbing && !prev) {
      clearDiscreteSeekTimer();
      scrubOpIdRef.current += 1;
      beginSmoothScrubMute(20);
    } else if (!scrubbing && prev) {
      void commitSmoothSeek(currentTimeRef.current, false);
    }
  }, [scrubbing]);

  // 外部一次性精准跳转请求（seekNonce 更新且非拖动态）
  const lastAppliedNonceRef = useRef(seekNonce);
  useEffect(() => {
    if (seekNonce === lastAppliedNonceRef.current) return;
    lastAppliedNonceRef.current = seekNonce;
    if (isScrubbingNow()) return;
    clearDiscreteSeekTimer();
    const a = origAudioRef.current;
    const m = midiAudioRef.current;
    const needSeek =
      (a && origUrl && Math.abs((a.currentTime || 0) - currentTime) > 0.02) ||
      (m && midiUrl && Math.abs((m.currentTime || 0) - currentTime) > 0.02);
    if (needSeek) {
      void commitSmoothSeek(currentTime, true);
    }
  }, [seekNonce, currentTime, origUrl, midiUrl]);

  // 响应 effectivePlaying 启停原曲 + MIDI（带淡入淡出保护，避免启停瞬间爆音与 busy 锁死；Wait Mode 冻结时只暂停不丢失 playing 状态）
  useEffect(() => {
    const sessionId = ++playSessionIdRef.current;
    const a = origAudioRef.current;
    const m = midiAudioRef.current;

    if (!effectivePlaying || !song) {
      void (async () => {
        pauseFadeBusyRef.current = true;
        try {
          await Promise.all([
            a && !a.paused ? rampAudioVolume(a, 0, 12) : Promise.resolve(),
            m && !m.paused ? rampAudioVolume(m, 0, 12) : Promise.resolve(),
          ]);
          await sleepMs(8);
          if (sessionId !== playSessionIdRef.current || playingRef.current) return;
          a?.pause();
          m?.pause();
          const g = desiredGainsRef.current;
          if (a) setAudioVolumeSmooth(a, g.orig, 0);
          if (m) setAudioVolumeSmooth(m, g.midi, 0);
        } finally {
          if (sessionId === playSessionIdRef.current && !playingRef.current) {
            pauseFadeBusyRef.current = false;
          }
        }
      })();
      return;
    }

    // 恢复播放时立即清理暂停态标记并解锁 AudioContext，绝不被历史异步收尾卡死播放头
    pauseFadeBusyRef.current = false;
    void resumeAudioContext();

    const cleanups: Array<() => void> = [];
    const startElement = (el: HTMLAudioElement | null, url: string, targetVolKey: "orig" | "midi") => {
      if (!el || !url) return;
      attachAudioElement(el, 0);
      const alignAndPlay = () => {
        if (!playingRef.current || sessionId !== playSessionIdRef.current || isScrubbingNow()) return;
        const target = currentTimeRef.current;
        const doStart = () => {
          if (!playingRef.current || sessionId !== playSessionIdRef.current || isScrubbingNow()) return;
          cancelAudioRamp(el);
          if (el.paused) {
            setAudioVolumeSmooth(el, 0, 0);
            void el.play().then(() => {
              if (playingRef.current && sessionId === playSessionIdRef.current && !isScrubbingNow()) {
                void rampAudioVolume(el, desiredGainsRef.current[targetVolKey], 26);
              }
            }).catch(() => {});
          } else {
            void rampAudioVolume(el, desiredGainsRef.current[targetVolKey], 16);
          }
        };
        if (el.readyState >= 1 && Math.abs((el.currentTime || 0) - target) > 0.08) {
          cancelAudioRamp(el);
          setAudioVolumeSmooth(el, 0, 0);
          void waitForAudioSeeked(el, target, 240).then(doStart);
        } else {
          doStart();
        }
      };

      if (el.readyState >= 1) {
        alignAndPlay();
      } else {
        let triggered = false;
        const onReady = () => {
          if (triggered) return;
          triggered = true;
          el.removeEventListener("loadedmetadata", onReady);
          el.removeEventListener("canplay", onReady);
          alignAndPlay();
        };
        el.addEventListener("loadedmetadata", onReady);
        el.addEventListener("canplay", onReady);
        cleanups.push(() => {
          el.removeEventListener("loadedmetadata", onReady);
          el.removeEventListener("canplay", onReady);
        });
        cancelAudioRamp(el);
        setAudioVolumeSmooth(el, 0, 0);
        el.load();
      }
    };

    startElement(a, origUrl, "orig");
    startElement(m, midiUrl, "midi");

    return () => {
      for (const fn of cleanups) fn();
    };
  }, [effectivePlaying, song?.id, origUrl, midiUrl]);

  // 暂停状态下切换单/双手缓存（仅 midiUrl 变更，song?.id 不变）时，提前将新 MIDI 音频对齐到当前游标
  useEffect(() => {
    const m = midiAudioRef.current;
    if (!m || !midiUrl || effectivePlaying) return;
    const syncPausedTime = () => {
      const target = currentTimeRef.current;
      if (target > 0.02 && Math.abs((m.currentTime || 0) - target) > 0.05) {
        try {
          m.currentTime = target;
        } catch {
          // ignore
        }
      }
    };
    if (m.readyState >= 1) {
      syncPausedTime();
      return;
    }
    m.addEventListener("loadedmetadata", syncPausedTime, { once: true });
    return () => m.removeEventListener("loadedmetadata", syncPausedTime);
  }, [midiUrl, effectivePlaying]);

  // 高帧率时钟驱动（拖动或跳转保护期间绝不回写 currentTime，防止蓝线无法拖动；同时无爆音消除漂移）
  const lastMidiResyncRef = useRef(0);
  const lastRecoveryRef = useRef(0);
  useEffect(() => {
    let rafId = 0;
    const tick = () => {
      const a = origAudioRef.current;
      const m = midiAudioRef.current;

      if (
        isScrubbingNow() ||
        isAudioBusy() ||
        discreteSeekActiveRef.current ||
        performance.now() < postSeekGuardUntilRef.current
      ) {
        if (playing) {
          rafId = window.requestAnimationFrame(tick);
        }
        return;
      }

      const primaryEl = origUrl ? a : m;
      const driverEl =
        origUrl && a && !a.paused
          ? a
          : midiUrl && m && !m.paused
            ? m
            : null;

      if (primaryEl?.ended) {
        if (loop) {
          void commitSmoothSeek(0, false);
          onTimeChange(0);
        } else {
          a?.pause();
          m?.pause();
          onPlayingChange(false);
          onTimeChange(0);
          return;
        }
      } else if (driverEl) {
        const curT = driverEl.currentTime;
        const aBound = loopARef.current;
        const bBound = loopBRef.current;
        if (
          aBound !== null &&
          bBound !== null &&
          bBound > aBound + 0.15 &&
          curT >= bBound
        ) {
          void commitSmoothSeek(aBound, false);
          onTimeChange(aBound);
          if (playing) rafId = window.requestAnimationFrame(tick);
          return;
        }
        onTimeChange(curT);
        const nowMs = performance.now();
        if (origUrl && midiUrl && a && m) {
          if (m.paused && !m.ended && m.readyState >= 2 && nowMs - lastRecoveryRef.current > 600) {
            lastRecoveryRef.current = nowMs;
            attachAudioElement(m, 0);
            setAudioVolumeSmooth(m, 0, 0);
            void waitForAudioSeeked(m, a.currentTime, 200).then(() => {
              if (!playingRef.current || isScrubbingNow()) return;
              void m.play().then(() => {
                void rampAudioVolume(m, desiredGainsRef.current.midi, 26);
              }).catch(() => {});
            });
          } else if (
            !m.paused &&
            !m.seeking &&
            m.readyState >= 3 &&
            Math.abs(a.currentTime - m.currentTime) > 0.22 &&
            nowMs - lastMidiResyncRef.current > 900
          ) {
            lastMidiResyncRef.current = nowMs;
            void (async () => {
              await rampAudioVolume(m, 0, 18);
              await sleepMs(10);
              if (!playingRef.current || isScrubbingNow() || isAudioBusy()) return;
              await waitForAudioSeeked(m, a.currentTime, 200);
              if (!playingRef.current || isScrubbingNow()) return;
              await sleepMs(18);
              void rampAudioVolume(m, desiredGainsRef.current.midi, 26);
            })();
          }
        }
      } else if (playing) {
        const nowMs = performance.now();
        if (nowMs - lastRecoveryRef.current > 600) {
          lastRecoveryRef.current = nowMs;
          const target = currentTimeRef.current;
          if (a && origUrl && a.paused && !a.ended && a.readyState >= 2) {
            attachAudioElement(a, 0);
            setAudioVolumeSmooth(a, 0, 0);
            void waitForAudioSeeked(a, target, 200).then(() => {
              if (!playingRef.current || isScrubbingNow()) return;
              void a.play().then(() => {
                void rampAudioVolume(a, desiredGainsRef.current.orig, 26);
              }).catch(() => {});
            });
          }
          if (m && midiUrl && m.paused && !m.ended && m.readyState >= 2) {
            attachAudioElement(m, 0);
            setAudioVolumeSmooth(m, 0, 0);
            void waitForAudioSeeked(m, target, 200).then(() => {
              if (!playingRef.current || isScrubbingNow()) return;
              void m.play().then(() => {
                void rampAudioVolume(m, desiredGainsRef.current.midi, 26);
              }).catch(() => {});
            });
          }
        }
      }
      if (playing) {
        rafId = window.requestAnimationFrame(tick);
      }
    };
    if (playing) {
      rafId = window.requestAnimationFrame(tick);
    }
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [playing, loop, origUrl, midiUrl, onTimeChange, onPlayingChange]);

  const handleProgressDragStart = () => {
    clearDiscreteSeekTimer();
    localScrubbingRef.current = true;
    onScrubbingChange?.(true);
    scrubOpIdRef.current += 1;
    beginSmoothScrubMute(20);
  };

  const handleProgressChange = (sec: number) => {
    const clamped = Math.max(0, Math.min(song?.duration ?? 0, sec));
    currentTimeRef.current = clamped;
    onTimeChange(clamped);
    if (!localScrubbingRef.current) {
      // 键盘方向键等离散快进/后退：首次立即平滑静音，连续按键合并防抖 75ms 后单次无爆音落位
      if (!discreteSeekActiveRef.current) {
        discreteSeekActiveRef.current = true;
        scrubOpIdRef.current += 1;
        beginSmoothScrubMute(18);
      }
      if (discreteSeekTimerRef.current !== null) {
        window.clearTimeout(discreteSeekTimerRef.current);
      }
      discreteSeekTimerRef.current = window.setTimeout(() => {
        discreteSeekTimerRef.current = null;
        discreteSeekActiveRef.current = false;
        void commitSmoothSeek(currentTimeRef.current, false);
      }, 75);
    }
  };

  const handleProgressDragEnd = (sec: number) => {
    clearDiscreteSeekTimer();
    localScrubbingRef.current = false;
    onScrubbingChange?.(false);
    const clamped = Math.max(0, Math.min(song?.duration ?? 0, sec));
    currentTimeRef.current = clamped;
    onTimeChange(clamped);
    void commitSmoothSeek(clamped, false);
  };

  const togglePlay = () => {
    if (!song) return;
    if (!playing && song.has_midi && !midiUrl && !rendering && effMix > 0.05) {
      onRenderMidi();
    }
    void resumeAudioContext();
    onPlayingChange(!playing);
  };

  const stopPlay = () => {
    clearDiscreteSeekTimer();
    onPlayingChange(false);
    currentTimeRef.current = 0;
    onTimeChange(0);
    void commitSmoothSeek(0, true);
  };

  const handleApplyBpm = async () => {
    const val = Number(bpmDraft);
    if (!song || !Number.isFinite(val) || val < 20 || val > 320) return;
    setBpmBusy(true);
    try {
      await onUpdateBpm({ bpm: val });
    } finally {
      setBpmBusy(false);
    }
  };

  const handleDetectBpm = async () => {
    if (!song) return;
    setBpmBusy(true);
    try {
      await onUpdateBpm({ detect: true });
    } finally {
      setBpmBusy(false);
    }
  };

  const duration = Math.max(song?.duration ?? 0, 0.1);
  const { orig: origDisp, midi: midiDisp } = computeDesiredGains(effMix, 1.0, false);
  const origPct = Math.round(origDisp * 100);
  const midiPct = Math.round(midiDisp * 100);
  const { t } = useI18n();
  const mixLabel = !origUrl && midiUrl
    ? t("transport.pureMidi")
    : effMix <= 0.02
      ? t("transport.pureOrig")
      : effMix >= 0.98
        ? t("transport.pureMidi")
        : `${origPct}:${midiPct}`;

  return (
    <section
      aria-label={t("transport.orig")}
      className="border-b border-line bg-surface px-3 py-1.5 flex flex-col gap-1.5 shrink-0 ojo-surface-luster"
    >
      {origUrl ? (
        <audio ref={origAudioRef} src={origUrl} crossOrigin="anonymous" preload="metadata" />
      ) : null}
      {midiUrl ? (
        <audio ref={midiAudioRef} src={midiUrl} crossOrigin="anonymous" preload="metadata" />
      ) : null}

      {/* 第一行：播放/停止/循环 + 时间码 + 蓝色主进度滑轨 + 重渲试听 + BPM */}
      <div className="flex items-center flex-wrap gap-x-2 gap-y-1.5 min-w-0">
        <div className="flex items-center gap-1 shrink-0">
          <Button
            size="sm"
            variant="primary"
            disabled={!song}
            icon={playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            onClick={togglePlay}
            title={spaceBound ? t("transport.spaceBoundTip") : undefined}
          >
            {playing ? t("transport.pause") : t("transport.play")}
          </Button>
          <button
            type="button"
            disabled={!song}
            onClick={stopPlay}
            aria-label={t("transport.stop")}
            title={t("transport.stop")}
            className="h-7 w-7 rounded-[7px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary hover:border-line-strong inline-flex items-center justify-center transition-all duration-150 ease-spring active:scale-95 disabled:opacity-45 disabled:pointer-events-none"
          >
            <Square className="w-3 h-3" />
          </button>
          <button
            type="button"
            disabled={!song}
            aria-pressed={loop}
            onClick={() => setLoop((v) => !v)}
            aria-label={t("transport.loop")}
            title={t("transport.loop")}
            className={[
              "h-7 w-7 rounded-[7px] border inline-flex items-center justify-center transition-all duration-150 ease-spring active:scale-95 disabled:opacity-45 disabled:pointer-events-none",
              loop
                ? "border-primary/60 bg-primary/15 text-primary"
                : "border-line bg-canvas text-ink-secondary hover:text-ink-primary hover:border-line-strong",
            ].join(" ")}
          >
            <Repeat className="w-3.5 h-3.5" />
          </button>
        </div>

        <span className="font-mono text-[11px] tabular-nums text-ink-secondary shrink-0">
          <span className="text-ink-primary font-medium">{fmtTime(currentTime)}</span> /{" "}
          {fmtTime(song?.duration ?? 0)}
        </span>

        <div className="flex-1 min-w-[64px] px-0.5">
          <Slider
            value={Math.min(duration, currentTime)}
            min={0}
            max={duration}
            step={0.05}
            disabled={!song}
            variant="playhead"
            ariaLabel={t("transport.play")}
            onDragStart={handleProgressDragStart}
            onChange={handleProgressChange}
            onDragEnd={handleProgressDragEnd}
          />
        </div>

        <div className="flex items-center gap-1.5 flex-wrap max-w-full">
          <Button
            size="sm"
            variant="outline"
            disabled={!song?.has_midi}
            feedback={rendering ? "loading" : "idle"}
            icon={<RefreshCw className="w-3.5 h-3.5 text-audio-midi" />}
            onClick={onRenderMidi}
            title={t("transport.rerender")}
          >
            {rendering ? t("transport.rerendering") : t("transport.rerender")}
          </Button>

          <div className="flex items-center gap-1 rounded-[7px] border border-line bg-canvas px-2 h-7 shrink-0">
            <Gauge className="w-3.5 h-3.5 text-ink-secondary shrink-0" />
            <input
              type="number"
              min={20}
              max={320}
              value={bpmDraft}
              disabled={!song || bpmBusy}
              onChange={(e) => setBpmDraft(e.target.value)}
              onBlur={() => void handleApplyBpm()}
              onKeyDown={(e) => {
                if (e.key === "Enter") void handleApplyBpm();
              }}
              aria-label="BPM"
              className="w-12 bg-transparent text-right font-mono text-[12px] tabular-nums text-ink-primary focus:outline-none"
            />
            <span className="text-[10px] text-ink-disabled">BPM</span>
            <button
              type="button"
              disabled={!song || bpmBusy}
              onClick={() => void handleDetectBpm()}
              className="ml-0.5 rounded-[5px] bg-elevated border border-line px-1.5 py-0.5 text-[11px] text-ink-secondary hover:text-ink-primary hover:border-line-strong transition-colors disabled:opacity-45 whitespace-nowrap"
              title={t("transport.detectBpm")}
            >
              {t("transport.detectBpm")}
            </button>
          </div>
        </div>
      </div>

      {/* 第二行：ORIG↔MIDI 混音 + 倍速不变调 + A-B 区间循环 + 总音量 */}
      <div className="flex items-center justify-between gap-x-2 gap-y-1.5 pt-1 border-t border-line/60 flex-wrap">
        <div className="flex items-center gap-1.5 flex-1 min-w-[200px] max-w-full flex-wrap">
          <button
            type="button"
            disabled={!song || !origUrl}
            onClick={() => setMix(0)}
            className={[
              "h-6 px-2 rounded-[5px] border font-mono text-[11px] font-semibold transition-all duration-150 ease-spring active:scale-95 shrink-0 disabled:opacity-45 whitespace-nowrap",
              origUrl && effMix <= 0.15
                ? "border-audio-orig/60 bg-audio-orig/16 text-audio-orig"
                : "border-line bg-canvas text-ink-secondary hover:text-audio-orig",
            ].join(" ")}
          >
            {backingMode && song?.backing_url ? t("transport.backing") : t("transport.orig")}
          </button>

          <div className="flex-1 min-w-[72px] max-w-[180px]">
            <Slider
              value={effMix}
              min={0}
              max={1}
              step={0.01}
              disabled={!song || !origUrl}
              variant="crossfader"
              centerDetent={0.5}
              ariaLabel="ORIG-MIDI Mix"
              onChange={setMix}
              onDoubleClickReset={() => setMix(0.5)}
            />
          </div>

          <button
            type="button"
            disabled={!song?.has_midi}
            onClick={() => {
              setMix(1);
              if (!midiUrl && !rendering) {
                onRenderMidi();
              }
            }}
            className={[
              "h-6 px-2 rounded-[5px] border font-mono text-[11px] font-semibold transition-all duration-150 ease-spring active:scale-95 shrink-0 disabled:opacity-45 whitespace-nowrap",
              effMix >= 0.85 && song?.has_midi
                ? "border-audio-midi/60 bg-audio-midi/16 text-audio-midi"
                : "border-line bg-canvas text-ink-secondary hover:text-audio-midi",
            ].join(" ")}
          >
            {t("transport.midi")}
          </button>

          {song?.has_midi && !midiUrl ? (
            <button
              type="button"
              disabled={rendering}
              onClick={onRenderMidi}
              className="px-2 h-6 inline-flex items-center rounded-[5px] border border-audio-midi/50 bg-audio-midi/12 hover:bg-audio-midi/20 font-mono text-[11px] tabular-nums text-audio-midi font-medium shrink-0 transition-colors disabled:opacity-60 whitespace-nowrap"
            >
              {rendering ? t("transport.renderingMid") : t("transport.renderBtnMid")}
            </button>
          ) : (
            <span className="px-2 h-6 inline-flex items-center rounded-[5px] border border-line bg-canvas font-mono text-[11px] tabular-nums text-ink-secondary shrink-0 whitespace-nowrap">
              {song && !midiUrl ? t("transport.unrenderedMidi") : mixLabel}
            </span>
          )}

          {song?.has_piano_stem && onToggleBackingMode && (
            <button
              type="button"
              disabled={backingBusy}
              aria-pressed={backingMode}
              onClick={onToggleBackingMode}
              className={[
                "h-6 px-2 rounded-[5px] border text-[11px] font-medium transition-colors shrink-0 disabled:opacity-45 whitespace-nowrap",
                backingMode
                  ? "border-secondary/60 bg-secondary/15 text-secondary font-semibold"
                  : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
              ].join(" ")}
            >
              {backingBusy
                ? t("transport.backingBusy")
                : backingMode
                  ? t("transport.backingOn")
                  : t("transport.backingOff")}
            </button>
          )}
        </div>

        {/* 倍速 + A-B 区间循环 */}
        <div className="flex items-center gap-2 min-w-0 max-w-full flex-wrap">
          <div className="flex items-center rounded-[5px] border border-line bg-canvas p-0.5 gap-0.5">
            {[0.5, 0.75, 1.0, 1.25].map((r) => (
              <button
                key={r}
                type="button"
                disabled={!song}
                onClick={() => setPlaybackRate(r)}
                className={[
                  "h-5 px-1.5 rounded-[4px] font-mono text-[10px] tabular-nums transition-colors disabled:opacity-45",
                  Math.abs(playbackRate - r) < 0.01
                    ? "bg-primary text-canvas font-semibold"
                    : "text-ink-secondary hover:text-ink-primary",
                ].join(" ")}
              >
                {r === 1 ? "1x" : `${r}x`}
              </button>
            ))}
          </div>

          {onSetLoopA && onSetLoopB && onClearLoopAB && (
            <div className="flex items-center rounded-[5px] border border-line bg-canvas p-0.5 gap-0.5 font-mono text-[10px] tabular-nums">
              <button
                type="button"
                disabled={!song}
                onClick={onSetLoopA}
                className={[
                  "h-5 px-1.5 rounded-[4px] transition-colors disabled:opacity-45 whitespace-nowrap",
                  loopA !== null
                    ? "bg-audio-stem/20 text-audio-stem font-semibold"
                    : "text-ink-secondary hover:text-ink-primary",
                ].join(" ")}
                title={t("transport.setA")}
              >
                {loopA !== null ? `A ${fmtTime(loopA).slice(0, 5)}` : t("transport.setA")}
              </button>
              <button
                type="button"
                disabled={!song}
                onClick={onSetLoopB}
                className={[
                  "h-5 px-1.5 rounded-[4px] transition-colors disabled:opacity-45 whitespace-nowrap",
                  loopB !== null
                    ? "bg-audio-stem/20 text-audio-stem font-semibold"
                    : "text-ink-secondary hover:text-ink-primary",
                ].join(" ")}
                title={t("transport.setB")}
              >
                {loopB !== null ? `B ${fmtTime(loopB).slice(0, 5)}` : t("transport.setB")}
              </button>
              {(loopA !== null || loopB !== null) && (
                <button
                  type="button"
                  onClick={onClearLoopAB}
                  className="h-5 px-1.5 rounded-[4px] text-ink-disabled hover:text-status-error transition-colors"
                  title={t("transport.clearAB")}
                >
                  {t("transport.clearAbShort")}
                </button>
              )}
            </div>
          )}
        </div>

        {/* 总音量 MASTER */}
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setMasterMuted((v) => !v)}
            aria-label={masterMuted ? t("transport.unmuteAll") : t("transport.muteAll")}
            title={masterMuted ? t("transport.unmuteAll") : t("transport.muteAll")}
            className="h-6 px-1 rounded-[5px] inline-flex items-center gap-1 text-[11px] text-ink-secondary hover:text-ink-primary hover:bg-elevated transition-colors"
          >
            {masterMuted ? (
              <VolumeX className="w-3.5 h-3.5 text-status-error" />
            ) : (
              <Volume2 className="w-3.5 h-3.5 text-ink-primary" />
            )}
          </button>

          <div className="w-20">
            <Slider
              value={masterMuted ? 0 : masterVol}
              min={0}
              max={1}
              step={0.02}
              size="sm"
              tone="primary"
              ariaLabel={t("transport.master")}
              onChange={(v) => {
                setMasterMuted(false);
                setMasterVol(v);
              }}
            />
          </div>

          <span className="w-9 text-right font-mono text-[11px] tabular-nums text-ink-secondary shrink-0">
            {masterMuted ? t("transport.muteAll") : `${Math.round(masterVol * 100)}%`}
          </span>
        </div>
      </div>
    </section>
  );
};
