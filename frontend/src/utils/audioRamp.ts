// 音频 Web Audio 样本级包络与总线防削波限幅工具：
// 1. 通过 AudioContext + GainNode + 共享总线 DynamicsCompressorNode，消除双轨/多轨混音削波与 WASAPI 爆音；
// 2. 使用 cancelScheduledValues + setValueAtTime + linearRampToValueAtTime 实现无拉链噪微淡入淡出；
// 3. 在不支持 Web Audio 或跨域受限时自动无缝回退 HTMLAudioElement.volume 余弦斜坡。

interface WebAudioEntry {
  ctx: AudioContext;
  sourceNode: MediaElementAudioSourceNode;
  gainNode: GainNode;
  logicalVol: number;
}

const activeRamps = new WeakMap<HTMLAudioElement, number>();
const audioEntries = new WeakMap<HTMLAudioElement, WebAudioEntry>();
const failedAttach = new WeakSet<HTMLAudioElement>();

let sharedCtx: AudioContext | null = null;
let sharedLimiter: DynamicsCompressorNode | null = null;

function clampVol(v: number): number {
  return Math.min(1, Math.max(0, Number.isFinite(v) ? v : 0));
}

function getAudioBus(): { ctx: AudioContext; destination: AudioNode } | null {
  if (typeof window === "undefined") return null;
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) return null;

  if (!sharedCtx) {
    try {
      sharedCtx = new AudioCtx();
      const comp = sharedCtx.createDynamicsCompressor();
      comp.threshold.setValueAtTime(-1.5, sharedCtx.currentTime);
      comp.knee.setValueAtTime(3.0, sharedCtx.currentTime);
      comp.ratio.setValueAtTime(20.0, sharedCtx.currentTime);
      comp.attack.setValueAtTime(0.002, sharedCtx.currentTime);
      comp.release.setValueAtTime(0.08, sharedCtx.currentTime);
      comp.connect(sharedCtx.destination);
      sharedLimiter = comp;
    } catch {
      sharedCtx = null;
      sharedLimiter = null;
      return null;
    }
  }
  return { ctx: sharedCtx, destination: sharedLimiter ?? sharedCtx.destination };
}

export async function resumeAudioContext(): Promise<void> {
  const bus = getAudioBus();
  if (!bus) return;
  if (bus.ctx.state === "suspended") {
    try {
      await bus.ctx.resume();
    } catch {
      // ignore autoplay restriction outside user gesture
    }
  }
}

export function attachAudioElement(
  el: HTMLAudioElement | null | undefined,
  initialVol?: number
): WebAudioEntry | null {
  if (!el) return null;
  const existing = audioEntries.get(el);
  if (existing) {
    if (initialVol !== undefined) {
      const g = clampVol(initialVol);
      existing.logicalVol = g;
      const now = existing.ctx.currentTime;
      existing.gainNode.gain.cancelScheduledValues(now);
      existing.gainNode.gain.setValueAtTime(g, now);
    }
    return existing;
  }
  if (failedAttach.has(el)) return null;

  const bus = getAudioBus();
  if (!bus) return null;

  try {
    const src = bus.ctx.createMediaElementSource(el);
    const gainNode = bus.ctx.createGain();
    const startVol = clampVol(initialVol !== undefined ? initialVol : el.volume);
    gainNode.gain.setValueAtTime(startVol, bus.ctx.currentTime);
    src.connect(gainNode);
    gainNode.connect(bus.destination);
    el.volume = 1;
    const entry: WebAudioEntry = {
      ctx: bus.ctx,
      sourceNode: src,
      gainNode,
      logicalVol: startVol,
    };
    audioEntries.set(el, entry);
    return entry;
  } catch {
    failedAttach.add(el);
    return null;
  }
}

export function detachAudioElement(el: HTMLAudioElement | null | undefined): void {
  if (!el) return;
  cancelAudioRamp(el);
  const entry = audioEntries.get(el);
  if (entry) {
    try {
      entry.sourceNode.disconnect();
    } catch {
      // ignore disconnect errors on torn-down media nodes
    }
    try {
      entry.gainNode.disconnect();
    } catch {
      // ignore disconnect errors on torn-down gain nodes
    }
    audioEntries.delete(el);
  }
}

export function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

export function cancelAudioRamp(el: HTMLAudioElement | null | undefined): void {
  if (!el) return;
  const id = activeRamps.get(el);
  if (id !== undefined) {
    window.clearInterval(id);
    activeRamps.delete(el);
  }
  const entry = audioEntries.get(el);
  if (entry) {
    const now = entry.ctx.currentTime;
    const cur = entry.gainNode.gain.value;
    entry.gainNode.gain.cancelScheduledValues(now);
    entry.gainNode.gain.setValueAtTime(cur, now);
    entry.logicalVol = clampVol(cur);
  }
}

export function setAudioVolumeSmooth(
  el: HTMLAudioElement | null | undefined,
  targetVol: number,
  rampMs = 8
): void {
  if (!el) return;
  const goal = clampVol(targetVol);
  const entry = attachAudioElement(el) ?? audioEntries.get(el);
  if (entry) {
    el.volume = 1;
    const now = entry.ctx.currentTime;
    const cur = entry.gainNode.gain.value;
    entry.gainNode.gain.cancelScheduledValues(now);
    entry.gainNode.gain.setValueAtTime(cur, now);
    if (rampMs > 0) {
      entry.gainNode.gain.linearRampToValueAtTime(goal, now + rampMs / 1000);
    } else {
      entry.gainNode.gain.setValueAtTime(goal, now);
    }
    entry.logicalVol = goal;
    return;
  }

  cancelAudioRamp(el);
  el.volume = goal;
}

export function rampAudioVolume(
  el: HTMLAudioElement | null | undefined,
  targetVol: number,
  durationMs: number
): Promise<void> {
  if (!el) return Promise.resolve();
  const goal = clampVol(targetVol);
  const entry = attachAudioElement(el) ?? audioEntries.get(el);

  if (entry) {
    el.volume = 1;
    const now = entry.ctx.currentTime;
    const cur = entry.gainNode.gain.value;
    entry.gainNode.gain.cancelScheduledValues(now);
    entry.gainNode.gain.setValueAtTime(cur, now);
    if (durationMs <= 0 || Math.abs(goal - cur) < 0.001) {
      entry.gainNode.gain.setValueAtTime(goal, now);
      entry.logicalVol = goal;
      return Promise.resolve();
    }
    entry.gainNode.gain.linearRampToValueAtTime(goal, now + durationMs / 1000);
    entry.logicalVol = goal;
    // 目标为静音时多留少量余量等待 WASAPI 输出缓冲排空
    const waitMs = goal <= 0.001 ? durationMs + 14 : durationMs;
    return sleepMs(waitMs);
  }

  cancelAudioRamp(el);
  const startVol = clampVol(el.volume);
  if (durationMs <= 0 || Math.abs(goal - startVol) < 0.002) {
    el.volume = goal;
    return Promise.resolve();
  }

  return new Promise((resolve) => {
    const startTs = performance.now();
    const timer = window.setInterval(() => {
      if (activeRamps.get(el) !== timer) {
        window.clearInterval(timer);
        resolve();
        return;
      }
      const p = Math.min(1, Math.max(0, (performance.now() - startTs) / durationMs));
      const eased = 0.5 - 0.5 * Math.cos(Math.PI * p);
      el.volume = clampVol(startVol + (goal - startVol) * eased);
      if (p >= 1) {
        window.clearInterval(timer);
        activeRamps.delete(el);
        el.volume = goal;
        resolve();
      }
    }, 4);
    activeRamps.set(el, timer);
  });
}

export function waitForAudioSeeked(
  el: HTMLAudioElement | null | undefined,
  targetSec: number,
  timeoutMs = 260
): Promise<void> {
  if (!el || el.readyState < 1) return Promise.resolve();
  const safeTarget = Math.max(
    0,
    Number.isFinite(el.duration) && el.duration > 0
      ? Math.min(el.duration, targetSec)
      : targetSec
  );
  if (Math.abs((el.currentTime || 0) - safeTarget) <= 0.015 && !el.seeking && el.readyState >= 2) {
    return Promise.resolve();
  }

  return new Promise((resolve) => {
    let settled = false;
    let canplayTid: number | null = null;
    const finish = () => {
      if (settled) return;
      settled = true;
      window.clearTimeout(tid);
      if (canplayTid !== null) window.clearTimeout(canplayTid);
      el.removeEventListener("seeked", onSeeked);
      el.removeEventListener("canplay", finish);
      resolve();
    };
    const onSeeked = () => {
      if (el.readyState >= 2) {
        finish();
        return;
      }
      el.addEventListener("canplay", finish, { once: true });
      canplayTid = window.setTimeout(finish, 80);
    };
    const tid = window.setTimeout(finish, timeoutMs);
    el.addEventListener("seeked", onSeeked, { once: true });
    try {
      el.currentTime = safeTarget;
    } catch {
      finish();
    }
  });
}
