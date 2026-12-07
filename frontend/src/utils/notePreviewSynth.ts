// 轻量 Web Audio 钢琴泛音即时预听合成器：拖动音高、双击补音、键盘微调时毫秒级响应发声。

let previewCtx: AudioContext | null = null;
let previewGain: GainNode | null = null;
let lastTriggerMs = 0;
let lastTriggerPitch = -1;

function getPreviewBus(): { ctx: AudioContext; out: GainNode } | null {
  if (typeof window === "undefined") return null;
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) return null;
  if (!previewCtx) {
    try {
      previewCtx = new AudioCtx();
      const comp = previewCtx.createDynamicsCompressor();
      comp.threshold.setValueAtTime(-6, previewCtx.currentTime);
      comp.ratio.setValueAtTime(12, previewCtx.currentTime);
      comp.connect(previewCtx.destination);
      const g = previewCtx.createGain();
      g.gain.setValueAtTime(0.45, previewCtx.currentTime);
      g.connect(comp);
      previewGain = g;
    } catch {
      previewCtx = null;
      previewGain = null;
      return null;
    }
  }
  if (previewCtx.state === "suspended") {
    void previewCtx.resume().catch(() => {});
  }
  if (!previewGain) return null;
  return { ctx: previewCtx, out: previewGain };
}

export function previewMidiNote(pitch: number, velocity = 86, durationSec = 0.24): void {
  const clampedPitch = Math.max(21, Math.min(108, Math.round(pitch)));
  const nowMs = performance.now();
  if (clampedPitch === lastTriggerPitch && nowMs - lastTriggerMs < 48) {
    return;
  }
  lastTriggerPitch = clampedPitch;
  lastTriggerMs = nowMs;

  const bus = getPreviewBus();
  if (!bus) return;

  const { ctx, out } = bus;
  const now = ctx.currentTime;
  const freq = 440 * Math.pow(2, (clampedPitch - 69) / 12);
  const velGain = Math.max(0.12, Math.min(1, velocity / 127)) * 0.32;

  const noteGain = ctx.createGain();
  noteGain.gain.setValueAtTime(0.0001, now);
  noteGain.gain.linearRampToValueAtTime(velGain, now + 0.008);
  noteGain.gain.exponentialRampToValueAtTime(0.0008, now + durationSec);
  noteGain.connect(out);

  const partials: { ratio: number; weight: number; type: OscillatorType }[] = [
    { ratio: 1, weight: 0.72, type: "triangle" },
    { ratio: 2, weight: 0.22, type: "sine" },
    { ratio: 3, weight: 0.08, type: "sine" },
  ];

  for (const p of partials) {
    if (freq * p.ratio > 12000) continue;
    const osc = ctx.createOscillator();
    const pg = ctx.createGain();
    osc.type = p.type;
    osc.frequency.setValueAtTime(freq * p.ratio, now);
    pg.gain.setValueAtTime(p.weight, now);
    osc.connect(pg);
    pg.connect(noteGain);
    osc.start(now);
    osc.stop(now + durationSec + 0.02);
  }
}
