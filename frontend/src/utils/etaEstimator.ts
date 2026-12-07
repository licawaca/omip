import type { LocaleCode } from "../i18n";
import type { SystemInfo } from "../types/api";

export interface EtaRange {
  minSec: number;
  maxSec: number;
  calibrated: boolean;
}

const BASE_RTF_TABLE: Record<string, Record<string, number>> = {
  demucs: { cuda_8g: 0.05, cuda_6g: 0.07, cuda_4g: 0.11, rocm: 0.11, xpu: 0.14, cpu: 0.85 },
  demucs_ft: { cuda_8g: 0.12, cuda_6g: 0.16, cuda_4g: 0.26, rocm: 0.24, xpu: 0.3, cpu: 2.1 },
  bs_roformer_4s: { cuda_8g: 0.14, cuda_6g: 0.2, cuda_4g: 0.34, rocm: 0.3, xpu: 0.38, cpu: 3.4 },
  bs_roformer_6s: { cuda_8g: 0.18, cuda_6g: 0.26, cuda_4g: 0.44, rocm: 0.38, xpu: 0.48, cpu: 4.2 },
  bs_roformer_vocals: { cuda_8g: 0.16, cuda_6g: 0.22, cuda_4g: 0.38, rocm: 0.34, xpu: 0.42, cpu: 3.8 },
  bs_roformer_hyperace: { cuda_8g: 0.19, cuda_6g: 0.27, cuda_4g: 0.46, rocm: 0.4, xpu: 0.5, cpu: 4.4 },
  bs_roformer_resurrection: { cuda_8g: 0.19, cuda_6g: 0.27, cuda_4g: 0.46, rocm: 0.4, xpu: 0.5, cpu: 4.4 },
  bs_roformer_revive2: { cuda_8g: 0.18, cuda_6g: 0.25, cuda_4g: 0.42, rocm: 0.36, xpu: 0.45, cpu: 4.0 },
  bs_roformer_hyperace_2stage: { cuda_8g: 0.36, cuda_6g: 0.52, cuda_4g: 0.88, rocm: 0.76, xpu: 0.96, cpu: 8.4 },
  bs_roformer_resurrection_2stage: { cuda_8g: 0.36, cuda_6g: 0.52, cuda_4g: 0.88, rocm: 0.76, xpu: 0.96, cpu: 8.4 },
  bs_roformer_sw_2stage: { cuda_8g: 0.33, cuda_6g: 0.48, cuda_4g: 0.8, rocm: 0.7, xpu: 0.88, cpu: 7.8 },
  dereverb_mel_band_roformer: { cuda_8g: 0.16, cuda_6g: 0.23, cuda_4g: 0.38, rocm: 0.34, xpu: 0.42, cpu: 3.8 },
  transkun: { cuda_8g: 0.06, cuda_6g: 0.08, cuda_4g: 0.12, rocm: 0.12, xpu: 0.16, cpu: 0.65 },
  bytedance_hr: { cuda_8g: 0.05, cuda_6g: 0.07, cuda_4g: 0.11, rocm: 0.11, xpu: 0.15, cpu: 0.75 },
  aria_amt: { cuda_8g: 0.16, cuda_6g: 0.24, cuda_4g: 0.38, rocm: 0.36, xpu: 0.48, cpu: 2.9 },
  ensemble_pro: { cuda_8g: 0.28, cuda_6g: 0.4, cuda_4g: 0.62, rocm: 0.58, xpu: 0.78, cpu: 4.3 },
  ensemble_ultra: { cuda_8g: 0.52, cuda_6g: 0.75, cuda_4g: 1.25, rocm: 1.15, xpu: 1.45, cpu: 9.8 },
  muscriptor_medium: { cuda_8g: 0.26, cuda_6g: 0.4, cuda_4g: 0.75, rocm: 0.7, xpu: 0.9, cpu: 5.8 },
  muscriptor_large: { cuda_8g: 0.55, cuda_6g: 1.1, cuda_4g: 2.4, rocm: 1.9, xpu: 2.4, cpu: 14.0 },
  muscriptor_gguf: { cuda_8g: 0.18, cuda_6g: 0.26, cuda_4g: 0.4, rocm: 0.35, xpu: 0.42, vulkan: 0.45, cpu: 3.4 },
  muscriptor_gguf_small: { cuda_8g: 0.11, cuda_6g: 0.16, cuda_4g: 0.24, rocm: 0.22, xpu: 0.26, vulkan: 0.28, cpu: 1.85 },
  muscriptor_gguf_medium: { cuda_8g: 0.18, cuda_6g: 0.26, cuda_4g: 0.4, rocm: 0.35, xpu: 0.42, vulkan: 0.45, cpu: 3.4 },
  muscriptor_gguf_large: { cuda_8g: 0.34, cuda_6g: 0.54, cuda_4g: 0.9, rocm: 0.78, xpu: 0.92, vulkan: 0.95, cpu: 7.6 },
  vocal_rmvpe: { cuda_8g: 0.04, cuda_6g: 0.06, cuda_4g: 0.09, rocm: 0.09, xpu: 0.12, cpu: 0.5 },
  drum_adtof: { cuda_8g: 0.04, cuda_6g: 0.06, cuda_4g: 0.09, rocm: 0.09, xpu: 0.12, cpu: 0.45 },
};

export function resolveDeviceBucket(systemInfo?: SystemInfo | null): string {
  if (systemInfo?.device_bucket) return systemInfo.device_bucket;
  const gpu = systemInfo?.gpu;
  if (!gpu) return "cpu";
  const tier =
    typeof gpu.tier === "string"
      ? gpu.tier.toLowerCase()
      : typeof gpu.tier?.tier === "string"
        ? gpu.tier.tier.toLowerCase()
        : "cpu";
  const backend = String(gpu.backend || "cpu").toLowerCase();
  if (gpu.available && backend !== "cpu") {
    if (backend === "rocm") return "rocm";
    if (backend === "xpu") return "xpu";
    if (tier === "8g") return "cuda_8g";
    if (tier === "6g") return "cuda_6g";
    if (tier === "4g") return "cuda_4g";
  }
  if (gpu.vulkan_available) return "vulkan";
  return "cpu";
}

function effectiveBucket(modelKey: string, bucket: string): string {
  if (bucket === "vulkan" && !modelKey.startsWith("muscriptor_gguf")) return "cpu";
  return bucket || "cpu";
}

function estimateSingleModel(
  modelKey: string,
  durationSec: number,
  systemInfo?: SystemInfo | null,
  options?: { dereverb?: boolean; lowVramSafe?: boolean }
): EtaRange {
  const dur = Math.max(1, durationSec || 0);
  const rawBucket = resolveDeviceBucket(systemInfo);
  const effBucket = effectiveBucket(modelKey, rawBucket);
  const calMap = systemInfo?.eta_calibration;
  const calEntry = calMap?.[`${modelKey}::${effBucket}`];
  const calibrated = Boolean(calEntry && calEntry.count >= 1);

  const row = BASE_RTF_TABLE[modelKey];
  const baseRtf = calibrated
    ? Number(calEntry!.rtf)
    : Number(row?.[effBucket] ?? row?.cpu ?? (effBucket === "cpu" ? 1.8 : 0.25));

  let extraRtf = 0;
  let overhead = effBucket === "cpu" ? 4.0 : 3.0;
  if (options?.dereverb) {
    const drBucket = effectiveBucket("dereverb_mel_band_roformer", rawBucket);
    const drCal = calMap?.[`dereverb_mel_band_roformer::${drBucket}`];
    extraRtf +=
      drCal && drCal.count >= 1
        ? Number(drCal.rtf)
        : BASE_RTF_TABLE.dereverb_mel_band_roformer[drBucket] ?? 3.8;
    overhead += 2.0;
  }

  const safeMul = options?.lowVramSafe ? 1.25 : 1.0;
  const center = dur * (baseRtf + extraRtf) * safeMul + overhead;
  const [lo, hi] = calibrated ? [0.85, 1.2] : [0.75, 1.35];
  const minSec = Math.max(2, Math.round(center * lo));
  const maxSec = Math.max(minSec + 2, Math.round(center * hi));
  return { minSec, maxSec, calibrated };
}

export function estimateSeparationEta(
  sepModelKey: string,
  durationSec: number,
  systemInfo?: SystemInfo | null,
  dereverb = false,
  lowVramSafe = false
): EtaRange {
  return estimateSingleModel(sepModelKey, durationSec, systemInfo, { dereverb, lowVramSafe });
}

export function estimateTranscriptionEta(
  engineKey: string,
  durationSec: number,
  systemInfo?: SystemInfo | null,
  options?: { ggufVariant?: string; dereverb?: boolean; lowVramSafe?: boolean }
): EtaRange {
  const effectiveKey =
    engineKey === "muscriptor_gguf"
      ? `muscriptor_gguf_${options?.ggufVariant || "medium"}`
      : engineKey;
  return estimateSingleModel(effectiveKey, durationSec, systemInfo, {
    dereverb: Boolean(options?.dereverb),
    lowVramSafe: Boolean(options?.lowVramSafe),
  });
}

export function estimateRegionEta(
  engineKey: string,
  regionSec: number,
  systemInfo?: SystemInfo | null,
  ggufVariant = "medium"
): EtaRange {
  return estimateTranscriptionEta(engineKey, Math.max(2.5, regionSec + 3.0), systemInfo, {
    ggufVariant,
  });
}

export function estimateBatchEta(
  durationsSec: number[],
  mode: "separate" | "transcribe" | "separate_and_transcribe",
  sepModelKey: string,
  engineKey: string,
  systemInfo?: SystemInfo | null,
  options?: { dereverb?: boolean; ggufVariant?: string; lowVramSafe?: boolean }
): EtaRange {
  let minSec = 0;
  let maxSec = 0;
  let calibrated = false;
  for (const d of durationsSec) {
    if (mode === "separate" || mode === "separate_and_transcribe") {
      const s = estimateSeparationEta(
        sepModelKey,
        d,
        systemInfo,
        Boolean(options?.dereverb),
        Boolean(options?.lowVramSafe)
      );
      minSec += s.minSec;
      maxSec += s.maxSec;
      calibrated = calibrated || s.calibrated;
    }
    if (mode === "transcribe" || mode === "separate_and_transcribe") {
      const tr = estimateTranscriptionEta(engineKey, d, systemInfo, {
        ggufVariant: options?.ggufVariant,
        dereverb: mode === "transcribe" ? Boolean(options?.dereverb) : false,
        lowVramSafe: Boolean(options?.lowVramSafe),
      });
      minSec += tr.minSec;
      maxSec += tr.maxSec;
      calibrated = calibrated || tr.calibrated;
    }
  }
  return { minSec, maxSec, calibrated };
}

export function formatEtaRange(minSec: number, maxSec: number, locale: LocaleCode = "zh-CN"): string {
  const fmtUnit = (sec: number): string => {
    if (sec < 60) {
      if (locale === "en") return `${sec}s`;
      if (locale === "ja") return `${sec}秒`;
      if (locale === "ru") return `${sec}с`;
      return `${sec} 秒`;
    }
    const mins = Math.floor(sec / 60);
    const rem = sec % 60;
    if (sec >= 180) {
      const approxM = Math.max(1, Math.round(sec / 60));
      if (locale === "en") return `${approxM}m`;
      if (locale === "ja") return `${approxM}分`;
      if (locale === "ru") return `${approxM} мин`;
      return `${approxM} 分钟`;
    }
    if (locale === "en") return rem > 0 ? `${mins}m${rem}s` : `${mins}m`;
    if (locale === "ja") return rem > 0 ? `${mins}分${rem}秒` : `${mins}分`;
    if (locale === "ru") return rem > 0 ? `${mins}м ${rem}с` : `${mins} мин`;
    return rem > 0 ? `${mins}分${rem}秒` : `${mins} 分钟`;
  };

  if (minSec < 60 && maxSec < 60) {
    if (locale === "en") return `~${minSec}–${maxSec}s`;
    if (locale === "ja") return `約 ${minSec}–${maxSec} 秒`;
    if (locale === "ru") return `~${minSec}–${maxSec} с`;
    return `约 ${minSec}–${maxSec} 秒`;
  }
  if (minSec >= 120 && maxSec >= 120) {
    const m0 = Math.max(2, Math.floor(minSec / 60));
    const m1 = Math.max(m0 + 1, Math.ceil(maxSec / 60));
    if (locale === "en") return `~${m0}–${m1} min`;
    if (locale === "ja") return `約 ${m0}–${m1} 分`;
    if (locale === "ru") return `~${m0}–${m1} мин`;
    return `约 ${m0}–${m1} 分钟`;
  }
  const a = fmtUnit(minSec);
  const b = fmtUnit(maxSec);
  if (locale === "en") return `~${a}–${b}`;
  if (locale === "ja") return `約 ${a}–${b}`;
  if (locale === "ru") return `~${a}–${b}`;
  return `约 ${a}–${b}`;
}
