import React, { useEffect, useMemo, useRef, useState } from "react";
import { ZoomIn, ZoomOut, RotateCcw, Crosshair } from "lucide-react";
import type { MidiNote, MidiProject } from "../types/api";

export interface PianoRollCanvasProps {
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
}

const DEFAULT_MIN_PITCH = 21; // A0
const DEFAULT_MAX_PITCH = 108; // C8
const ROW_HEIGHT = 11; // px / 半音，保证高清清晰且上下可完整滚动查看全部音域
const V_PAD = 8; // 顶部与底部留白，防止最高/最低音符被边缘裁切
const PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

function pitchName(pitch: number): string {
  const octave = Math.floor(pitch / 12) - 1;
  return `${PITCH_NAMES[pitch % 12]}${octave}`;
}

export const PianoRollCanvas: React.FC<PianoRollCanvasProps> = ({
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
}) => {
  const rollContainerRef = useRef<HTMLDivElement>(null);
  const rollCanvasRef = useRef<HTMLCanvasElement>(null);
  const pedalContainerRef = useRef<HTMLDivElement>(null);
  const pedalCanvasRef = useRef<HTMLCanvasElement>(null);

  const [hoveredNote, setHoveredNote] = useState<{ note: MidiNote; x: number; y: number } | null>(
    null
  );
  const [scrubbing, setScrubbing] = useState(false);
  const scrubbingRef = useRef(false);
  const lastScrubTimeRef = useRef(currentTime);
  const [panning, setPanning] = useState(false);
  const [scrollY, setScrollY] = useState(0);
  const scrollYRef = useRef(0);
  scrollYRef.current = scrollY;
  const panStateRef = useRef<{ startX: number; startViewStart: number } | null>(null);

  const effectiveDuration = Math.max(duration, project?.duration ?? 0, 1);

  const { allNotes, cc64Events, minPitch, maxPitch, medianPitch } = useMemo(() => {
    if (!project) {
      return {
        allNotes: [] as MidiNote[],
        cc64Events: [] as { time: number; value: number }[],
        minPitch: DEFAULT_MIN_PITCH,
        maxPitch: DEFAULT_MAX_PITCH,
        medianPitch: 60,
      };
    }
    const notes: MidiNote[] = [];
    const cc: { time: number; value: number }[] = [];
    let lo = 127;
    let hi = 0;
    for (const tr of project.tracks) {
      notes.push(...tr.notes);
      for (const n of tr.notes) {
        if (n.pitch < lo) lo = n.pitch;
        if (n.pitch > hi) hi = n.pitch;
      }
      for (const c of tr.control_changes ?? []) {
        if (c.number === 64) {
          cc.push({ time: c.time, value: c.value });
        }
      }
    }
    cc.sort((a, b) => a.time - b.time);
    const effMin = notes.length > 0 ? Math.max(0, Math.min(DEFAULT_MIN_PITCH, lo - 2)) : DEFAULT_MIN_PITCH;
    const effMax = notes.length > 0 ? Math.min(127, Math.max(DEFAULT_MAX_PITCH, hi + 2)) : DEFAULT_MAX_PITCH;
    let med = 60;
    if (notes.length > 0) {
      const sortedPitches = notes.map((n) => n.pitch).sort((a, b) => a - b);
      med = sortedPitches[Math.floor(sortedPitches.length / 2)];
    }
    return { allNotes: notes, cc64Events: cc, minPitch: effMin, maxPitch: effMax, medianPitch: med };
  }, [project]);

  const pitchSpan = maxPitch - minPitch + 1;
  const totalVirtualHeight = pitchSpan * ROW_HEIGHT + V_PAD * 2;

  const clampScrollY = (y: number, viewH: number) => {
    const maxScroll = Math.max(0, totalVirtualHeight - Math.max(1, viewH));
    return Math.max(0, Math.min(maxScroll, y));
  };

  const centerScrollOnPitch = (pitch: number, viewH: number) => {
    const virtY = V_PAD + (maxPitch - pitch + 0.5) * ROW_HEIGHT;
    return clampScrollY(virtY - viewH / 2, viewH);
  };

  // 加载/切换 MIDI 工程时自动将音符中位音高居于视窗中央，确保上下音符完整可见
  useEffect(() => {
    const h = rollContainerRef.current?.clientHeight || 420;
    setScrollY(centerScrollOnPitch(medianPitch, h));
  }, [project, minPitch, maxPitch, medianPitch]);

  const viewStateRef = useRef({
    viewStart,
    viewDuration,
    effectiveDuration,
    onChangeView,
    onManualPan,
    onSeek,
    totalVirtualHeight,
  });
  viewStateRef.current = {
    viewStart,
    viewDuration,
    effectiveDuration,
    onChangeView,
    onManualPan,
    onSeek,
    totalVirtualHeight,
  };

  // 鼠标滚轮直接上下滚动音高视窗（Ctrl+滚轮缩放时间轴；Shift+滚轮或横滑平移时间）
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

      // 普通鼠标滚轮：上下查看完整音域，彻底解决上下部音符被遮挡的问题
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
      const inkPri = cs.getPropertyValue("--color-text-primary").trim() || "#e9edf5";
      const inkSec = cs.getPropertyValue("--color-text-secondary").trim() || "#a8b2c2";

      const keyColW = 46;
      const plotW = Math.max(1, width - keyColW);
      const curScrollY = Math.max(0, Math.min(Math.max(0, totalVirtualHeight - height), scrollYRef.current));

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, width, height);

      // 音高横条纹与黑键区分（基于固定清晰行高 + 垂直滚动位置）
      for (let p = minPitch; p <= maxPitch; p++) {
        const y = V_PAD + (maxPitch - p) * ROW_HEIGHT - curScrollY;
        if (y + ROW_HEIGHT < 0 || y > height) continue;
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

      // 时间网格线
      if (viewDuration > 0) {
        const secStep = viewDuration <= 15 ? 1 : viewDuration <= 60 ? 5 : 15;
        const firstTick = Math.ceil(viewStart / secStep) * secStep;
        ctx.strokeStyle = border;
        ctx.lineWidth = 0.75;
        for (let t = firstTick; t <= viewStart + viewDuration; t += secStep) {
          const x = keyColW + ((t - viewStart) / viewDuration) * plotW;
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, height);
          ctx.stroke();
        }
      }

      // 音符矩形（力度映射透明与高亮）
      if (viewDuration > 0) {
        const vEnd = viewStart + viewDuration;
        const hoveredRef = hoveredNote?.note ?? null;
        for (const n of allNotes) {
          if (n.end < viewStart || n.start > vEnd) continue;
          if (n.pitch < minPitch || n.pitch > maxPitch) continue;
          const y = V_PAD + (maxPitch - n.pitch) * ROW_HEIGHT - curScrollY;
          if (y + ROW_HEIGHT < 0 || y > height) continue;
          const x1 = keyColW + ((Math.max(n.start, viewStart) - viewStart) / viewDuration) * plotW;
          const x2 = keyColW + ((Math.min(n.end, vEnd) - viewStart) / viewDuration) * plotW;
          const noteW = Math.max(2, x2 - x1);
          const noteH = Math.max(2, ROW_HEIGHT - 1.5);
          const velRatio = Math.min(1, Math.max(0.25, n.velocity / 127));
          ctx.fillStyle = midiColor;
          ctx.globalAlpha = 0.42 + velRatio * 0.58;
          ctx.fillRect(x1, y + 0.75, noteW, noteH);

          if (hoveredRef === n) {
            ctx.globalAlpha = 1;
            ctx.strokeStyle = inkPri;
            ctx.lineWidth = 1.25;
            ctx.strokeRect(x1, y + 0.75, noteW, noteH);
          }
        }
        ctx.globalAlpha = 1;
      }

      // 左侧微缩琴键标尺栏
      ctx.fillStyle = elevated;
      ctx.fillRect(0, 0, keyColW, height);
      for (let p = minPitch; p <= maxPitch; p++) {
        const y = V_PAD + (maxPitch - p) * ROW_HEIGHT - curScrollY;
        if (y + ROW_HEIGHT < 0 || y > height) continue;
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

      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(keyColW, 0);
      ctx.lineTo(keyColW, height);
      ctx.stroke();

      ctx.fillStyle = inkSec;
      ctx.font = "10px 'JetBrains Mono', monospace";
      for (let p = minPitch; p <= maxPitch; p++) {
        if (p % 12 === 0 || p === minPitch || p === maxPitch) {
          const y = V_PAD + (maxPitch - p) * ROW_HEIGHT - curScrollY;
          if (y + ROW_HEIGHT < -8 || y > height + 8) continue;
          ctx.fillText(pitchName(p), 25, Math.min(height - 2, Math.max(10, y + ROW_HEIGHT - 1)));
        }
      }

      // 右侧垂直滚动位置指示条
      if (totalVirtualHeight > height) {
        const maxScroll = Math.max(1, totalVirtualHeight - height);
        const trackH = height - 8;
        const thumbH = Math.max(26, (height / totalVirtualHeight) * trackH);
        const thumbY = 4 + (curScrollY / maxScroll) * Math.max(0, trackH - thumbH);
        ctx.fillStyle = "rgba(168, 178, 194, 0.28)";
        ctx.fillRect(width - 5, thumbY, 3, thumbH);
      }

      // 蓝色播放指针（钳位在琴键右侧区域内 + 柔和底光与顶部指针帽，防止 t=0 时被左侧分界线遮挡）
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
  }, [allNotes, currentTime, viewStart, viewDuration, hoveredNote, scrollY, minPitch, maxPitch, totalVirtualHeight, scrubbing]);

  // 绘制 CC64 延音踏板轨画布（独立钴蓝色）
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
      const bg = cs.getPropertyValue("--color-surface").trim() || "#11151d";
      const border = cs.getPropertyValue("--color-border").trim() || "#232b3a";
      const pedalColor = cs.getPropertyValue("--color-audio-pedal").trim() || "#7db2ff";
      const playheadColor = cs.getPropertyValue("--color-audio-playhead").trim() || "#5b9dff";
      const inkSec = cs.getPropertyValue("--color-text-secondary").trim() || "#a8b2c2";

      const keyColW = 46;
      const plotW = Math.max(1, width - keyColW);

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, width, height);

      // 左标尺文字
      ctx.fillStyle = pedalColor;
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.fillText("CC64", 8, height / 2 + 4);
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(keyColW, 0);
      ctx.lineTo(keyColW, height);
      ctx.stroke();

      // 64 阈值参考虚线
      ctx.strokeStyle = border;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(keyColW, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();
      ctx.setLineDash([]);

      if (cc64Events.length > 0 && viewDuration > 0) {
        const vEnd = viewStart + viewDuration;
        let currentVal = 0;
        for (const ev of cc64Events) {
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
        for (const ev of cc64Events) {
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

        // 半透明钴蓝填充踏板踩下区间
        ctx.globalAlpha = 0.24;
        ctx.beginPath();
        ctx.moveTo(keyColW, height);
        for (const pt of points) {
          ctx.lineTo(pt.x, pt.y);
        }
        ctx.lineTo(width, height);
        ctx.closePath();
        ctx.fill();

        // 阶梯包络线
        ctx.globalAlpha = 1;
        ctx.beginPath();
        ctx.moveTo(points[0].x, points[0].y);
        for (let i = 1; i < points.length; i++) {
          ctx.lineTo(points[i].x, points[i].y);
        }
        ctx.stroke();
      } else {
        ctx.fillStyle = inkSec;
        ctx.font = "12px Inter, sans-serif";
        const msg =
          engine === "muscriptor_medium"
            ? "MuScriptor 模型不单独输出 CC64 踏板（延音已直接融入音符时值）；如需踏板曲线请使用 Ensemble Pro / Transkun / Aria-AMT / ByteDance"
            : "暂无 CC64 延音踏板事件";
        ctx.fillText(msg, keyColW + 12, height / 2 + 4);
      }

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
  }, [cc64Events, currentTime, viewStart, viewDuration, engine]);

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
    if (scrubbingRef.current || panStateRef.current) return;
    const rect = rollContainerRef.current?.getBoundingClientRect();
    if (!rect || viewDuration <= 0 || allNotes.length === 0) {
      setHoveredNote(null);
      return;
    }
    const keyColW = 46;
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (x < keyColW) {
      setHoveredNote(null);
      return;
    }
    const plotW = Math.max(1, rect.width - keyColW);
    const t = viewStart + ((x - keyColW) / plotW) * viewDuration;
    const curScrollY = Math.max(0, Math.min(Math.max(0, totalVirtualHeight - rect.height), scrollYRef.current));
    const virtY = y + curScrollY;
    const p = maxPitch - Math.floor((virtY - V_PAD) / ROW_HEIGHT);
    const hit = allNotes.find((n) => n.pitch === p && t >= n.start && t <= n.end) ?? null;
    setHoveredNote(hit ? { note: hit, x: e.clientX - rect.left, y: e.clientY - rect.top } : null);
  };

  useEffect(() => {
    return () => {
      if (scrubbingRef.current) {
        scrubbingRef.current = false;
        onScrubbingChange?.(false);
      }
    };
  }, [onScrubbingChange]);

  const makeScrubHandlers = (ref: React.RefObject<HTMLDivElement | null>) => {
    const finishInteraction = (e: React.PointerEvent<HTMLDivElement>) => {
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
      onContextMenu: (e: React.MouseEvent<HTMLDivElement>) => {
        e.preventDefault();
      },
      onPointerDown: (e: React.PointerEvent<HTMLDivElement>) => {
        const rect = ref.current?.getBoundingClientRect();
        if (!rect) return;
        if (e.button === 2) {
          e.preventDefault();
          try {
            e.currentTarget.setPointerCapture(e.pointerId);
          } catch {
            // ignore
          }
          setHoveredNote(null);
          panStateRef.current = {
            startX: e.clientX,
            startViewStart: viewStateRef.current.viewStart,
          };
          setPanning(true);
          return;
        }
        if (e.button !== 0 || e.clientX - rect.left < 46) return;
        e.preventDefault();
        try {
          e.currentTarget.setPointerCapture(e.pointerId);
        } catch {
          // ignore
        }
        setHoveredNote(null);
        scrubbingRef.current = true;
        setScrubbing(true);
        onScrubStart?.();
        onScrubbingChange?.(true);
        seekAtClientX(e.clientX, ref.current);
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
          const rect = ref.current?.getBoundingClientRect();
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
        if (!scrubbingRef.current) return;
        seekAtClientX(e.clientX, ref.current);
      },
      onPointerUp: finishInteraction,
      onPointerCancel: finishInteraction,
      onLostPointerCapture: finishInteraction,
    };
  };

  const rollScrub = makeScrubHandlers(rollContainerRef);
  const pedalScrub = makeScrubHandlers(pedalContainerRef);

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

  return (
    <div className="flex-1 flex flex-col min-h-0 bg-canvas">
      {/* Roll Toolbar（真实缩放大小滑块 + 倍率显示） */}
      <div className="h-8 px-3 border-b border-line bg-surface flex items-center justify-between gap-3 text-[11px] shrink-0">
        <div className="flex items-center gap-3 text-ink-secondary tabular-nums min-w-0">
          <span className="inline-flex items-center gap-1.5 font-medium text-ink-primary shrink-0">
            <span className="h-2 w-2 rounded-full bg-audio-midi" />
            钢琴卷帘
            <strong className="font-mono text-audio-midi">{allNotes.length}</strong>
          </span>
          <span className="inline-flex items-center gap-1.5 shrink-0">
            <span className="h-2 w-2 rounded-full bg-audio-pedal" />
            CC64 踏板
            <strong className="font-mono text-audio-pedal">{cc64Events.length}</strong>
          </span>
          <span className="hidden xl:inline text-ink-disabled">
            滚轮上下看音高 · 按住右键左右平移 · Ctrl+滚轮缩放 · 左键拖蓝线
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {onToggleFollowPlayhead && (
            <button
              type="button"
              onClick={onToggleFollowPlayhead}
              aria-pressed={followPlayhead}
              className={[
                "h-6 px-2 rounded-[4px] border text-[10px] font-medium inline-flex items-center gap-1 transition-all duration-150",
                followPlayhead
                  ? "border-primary bg-primary/15 text-primary"
                  : "border-line bg-elevated text-ink-secondary hover:text-ink-primary",
              ].join(" ")}
              title="播放时自动将蓝色进度线保持居中并滚动 MIDI 音轨"
            >
              <Crosshair className="w-3 h-3" />
              居中跟随
            </button>
          )}
          <span className="font-mono text-[10px] tabular-nums text-ink-secondary w-9 text-right">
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
            className="w-28 accent-primary cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            aria-label="缩放钢琴卷帘大小"
            title="左右拖动放大或缩小钢琴卷帘查看细节"
          />
          <button
            type="button"
            onClick={() => zoom(0.7)}
            className="h-6 w-6 rounded-[4px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            title="放大时间轴"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => zoom(1.4)}
            className="h-6 w-6 rounded-[4px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            title="缩小时间轴"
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
            className="h-6 w-6 rounded-[4px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            title="重置全局视角 (1.0x)"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Note Canvas */}
      <div
        ref={rollContainerRef}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoveredNote(null)}
        {...rollScrub}
        className={[
          "flex-1 min-h-[180px] relative overflow-hidden touch-none",
          panning ? "cursor-grabbing" : scrubbing ? "cursor-ew-resize" : "cursor-crosshair",
        ].join(" ")}
      >
        <canvas ref={rollCanvasRef} className="block w-full h-full" />
        {!project && (
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
            <div className="rounded-[8px] border border-line bg-surface/95 px-4 py-2.5 text-[12px] text-ink-secondary shadow-panel">
              选择左侧曲目并点击「开始转写」后，将在此显示 88 键钢琴卷帘与 CC64 延音曲线
            </div>
          </div>
        )}
        {hoveredNote && (
          <div
            className="pointer-events-none absolute z-10 rounded-[6px] border border-line bg-surface px-2.5 py-1.5 text-[11px] font-mono tabular-nums text-ink-primary shadow-panel"
            style={{
              left: Math.min(hoveredNote.x + 12, (rollContainerRef.current?.clientWidth ?? 400) - 180),
              top: Math.max(8, hoveredNote.y - 46),
            }}
          >
            <div className="text-audio-midi font-semibold">
              {pitchName(hoveredNote.note.pitch)} · Vel {hoveredNote.note.velocity}
            </div>
            <div className="text-ink-secondary">
              {hoveredNote.note.start.toFixed(3)}s – {hoveredNote.note.end.toFixed(3)}s
            </div>
          </div>
        )}
      </div>

      {/* CC64 Sustain Pedal Lane */}
      <div
        ref={pedalContainerRef}
        {...pedalScrub}
        className={[
          "h-14 shrink-0 border-t border-line overflow-hidden touch-none",
          panning ? "cursor-grabbing" : scrubbing ? "cursor-ew-resize" : "cursor-pointer",
        ].join(" ")}
        title="CC64 延音踏板曲线（左键点击/拖蓝线定位 · 长按右键左右平移）"
      >
        <canvas ref={pedalCanvasRef} className="block w-full h-full" />
      </div>

      {/* 放大后在底部展示水平视窗平移条 */}
      {isZoomed && (
        <div className="h-6 px-3 border-t border-line bg-surface flex items-center gap-2 text-[10px] text-ink-secondary shrink-0">
          <span className="shrink-0">水平视窗平移</span>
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
            aria-label="放大后水平平移时间视窗"
          />
          <span className="font-mono tabular-nums shrink-0">
            {viewStart.toFixed(1)}s – {(viewStart + viewDuration).toFixed(1)}s
          </span>
        </div>
      )}
    </div>
  );
};
