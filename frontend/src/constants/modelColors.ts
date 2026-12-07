// 统一 5 级模型颜色等级体系：全站所有页面用相同颜色标识相同模型等级
import type { LocaleCode } from "../i18n";
import { localizeModelTitle } from "../i18n";
import type {
  ModelInfo,
  MuScriptorGgufStatus,
  MuScriptorStatus,
  SeparationModelOption,
  SystemInfo,
} from "../types/api";

export type ModelTierKey = "S" | "A+" | "A" | "B" | "C";

export interface ModelTierMeta {
  tier: ModelTierKey;
  badge: string;
  shortLabel: string;
  color: string;
  bg: string;
  border: string;
  meaning: string;
  rank: number;
}

const TIER_TEXT_LOCALE: Record<
  ModelTierKey,
  Record<LocaleCode, { badge: string; shortLabel: string; meaning: string }>
> = {
  S: {
    "zh-CN": { badge: "S 旗舰", shortLabel: "S旗舰", meaning: "综合精度最高、抗漏音错音最强，日常首选" },
    en: { badge: "S Flagship", shortLabel: "S Top", meaning: "Highest accuracy & lowest errors; best all-around" },
    "zh-TW": { badge: "S 旗艦", shortLabel: "S旗艦", meaning: "綜合精度最高、抗漏音錯音最強，日常首選" },
    ja: { badge: "S 最上位", shortLabel: "S最上位", meaning: "最高精度・誤検出最少、日常の第一選択" },
    ru: { badge: "S Флагман", shortLabel: "S Топ", meaning: "Макс. точность и минимум ошибок, лучший выбор" },
  },
  "A+": {
    "zh-CN": { badge: "A+ 次旗舰", shortLabel: "A+次旗舰", meaning: "专项听感或超精分离直逼旗舰，强项表现拔尖" },
    en: { badge: "A+ Pro+", shortLabel: "A+", meaning: "Near-flagship specialized accuracy in target tasks" },
    "zh-TW": { badge: "A+ 次旗艦", shortLabel: "A+次旗艦", meaning: "專項聽感或超精分離直逼旗艦，強項表現拔尖" },
    ja: { badge: "A+ 上級+", shortLabel: "A+", meaning: "特定用途や高分離で最上位に迫る精度" },
    ru: { badge: "A+ Про+", shortLabel: "A+", meaning: "Околофлагманское качество в своей задаче" },
  },
  A: {
    "zh-CN": { badge: "A 专业", shortLabel: "A专业", meaning: "单模型高精度主力，速度快且起音精准" },
    en: { badge: "A Pro", shortLabel: "A Pro", meaning: "Fast high-accuracy single engine with crisp onsets" },
    "zh-TW": { badge: "A 專業", shortLabel: "A專業", meaning: "單模型高精度主力，速度快且起音精準" },
    ja: { badge: "A 専門", shortLabel: "A専門", meaning: "高速かつ正確な単体主力モデル" },
    ru: { badge: "A Про", shortLabel: "A Про", meaning: "Быстрый и точный одиночный движок" },
  },
  B: {
    "zh-CN": { badge: "B 标准", shortLabel: "B标准", meaning: "特定曲风/经典对比稳健，复杂混音偶有偏差" },
    en: { badge: "B Std", shortLabel: "B Std", meaning: "Reliable classic baseline; may slip on dense mixes" },
    "zh-TW": { badge: "B 標準", shortLabel: "B標準", meaning: "特定曲風/經典對比穩健，複雜混音偶有偏差" },
    ja: { badge: "B 標準", shortLabel: "B標準", meaning: "定番・特定ジャンルで安定（複雑混在時は差あり）" },
    ru: { badge: "B Станд.", shortLabel: "B", meaning: "Стабильный стандарт, в сложных миксах уступает S/A" },
  },
  C: {
    "zh-CN": { badge: "C 轻量", shortLabel: "C轻量", meaning: "体积小省显存，低配快速试听（允许少量漏音）" },
    en: { badge: "C Lite", shortLabel: "C Lite", meaning: "Tiny footprint for low VRAM / quick CPU previews" },
    "zh-TW": { badge: "C 輕量", shortLabel: "C輕量", meaning: "體積小省顯存，低配快速試聽（允許少量漏音）" },
    ja: { badge: "C 軽量", shortLabel: "C軽量", meaning: "最小容量・省VRAM、低スペック向け高速プレビュー" },
    ru: { badge: "C Лёгк.", shortLabel: "C", meaning: "Лёгкий и быстрый вариант для слабого ПК / CPU" },
  },
};

export const MODEL_TIER_META: Record<ModelTierKey, ModelTierMeta> = {
  S: {
    tier: "S",
    badge: "S 旗舰",
    shortLabel: "S旗舰",
    color: "#f5c451", // 鎏金琥珀
    bg: "rgba(245, 196, 81, 0.14)",
    border: "rgba(245, 196, 81, 0.38)",
    meaning: "综合精度最高、抗漏音错音最强，日常首选",
    rank: 0,
  },
  A: {
    tier: "A",
    badge: "A 专业",
    shortLabel: "A专业",
    color: "#5b9dff", // 通透天蓝
    bg: "rgba(91, 157, 255, 0.14)",
    border: "rgba(91, 157, 255, 0.38)",
    meaning: "单模型高精度主力，速度快且起音精准",
    rank: 2,
  },
  "A+": {
    tier: "A+",
    badge: "A+ 次旗舰",
    shortLabel: "A+次旗舰",
    color: "#a78bfa", // 雅致紫罗兰
    bg: "rgba(167, 139, 250, 0.15)",
    border: "rgba(167, 139, 250, 0.42)",
    meaning: "专项听感或超精分离直逼旗舰，强项表现拔尖",
    rank: 1,
  },
  B: {
    tier: "B",
    badge: "B 标准",
    shortLabel: "B标准",
    color: "#34d399", // 翡翠青绿
    bg: "rgba(52, 211, 153, 0.13)",
    border: "rgba(52, 211, 153, 0.36)",
    meaning: "特定曲风/经典对比稳健，复杂混音偶有偏差",
    rank: 3,
  },
  C: {
    tier: "C",
    badge: "C 轻量",
    shortLabel: "C轻量",
    color: "#94a3b8", // 钛岩银灰
    bg: "rgba(148, 163, 184, 0.14)",
    border: "rgba(148, 163, 184, 0.36)",
    meaning: "体积小省显存，低配快速试听（允许少量漏音）",
    rank: 4,
  },
};

export function getModelTierList(locale: LocaleCode = "zh-CN"): ModelTierMeta[] {
  return (["S", "A+", "A", "B", "C"] as ModelTierKey[]).map((k) => {
    const base = MODEL_TIER_META[k];
    const loc = TIER_TEXT_LOCALE[k][locale] ?? TIER_TEXT_LOCALE[k]["zh-CN"];
    return { ...base, ...loc };
  });
}

export const MODEL_TIER_LIST: ModelTierMeta[] = [
  MODEL_TIER_META.S,
  MODEL_TIER_META["A+"],
  MODEL_TIER_META.A,
  MODEL_TIER_META.B,
  MODEL_TIER_META.C,
];

export const MODEL_TIER_MAP: Record<string, ModelTierKey> = {
  // 分轨与预处理模型
  bs_roformer_hyperace_2stage: "S",
  bs_roformer_resurrection_2stage: "S",
  bs_roformer_hyperace: "S",
  bs_roformer_resurrection: "S",
  bs_roformer_revive2: "S",
  bs_roformer_sw_2stage: "S",
  bs_roformer_6s: "S",
  bs_roformer_vocals: "S",
  dereverb_mel_band_roformer: "S",
  bs_roformer_4s: "A+",
  demucs_ft: "B",
  demucs: "C",
  // 音频转 MIDI / 乐理模型
  ensemble_ultra: "S",
  ensemble_pro: "S",
  muscriptor_large: "S",
  muscriptor_medium: "S",
  muscriptor_gguf: "S",
  muscriptor_gguf_large: "S",
  muscriptor_gguf_medium: "A+",
  muscriptor_gguf_small: "B",
  transkun: "A",
  aria_amt: "A+",
  bytedance_hr: "B",
  beat_this: "A",
  btc_chord: "A+",
  vocal_rmvpe: "A+",
  drum_adtof: "A+",
};

const VALID_TIER_KEYS = new Set<ModelTierKey>(["S", "A+", "A", "B", "C"]);

export function getModelTier(
  key: string,
  serverTier?: string,
  locale: LocaleCode = "zh-CN"
): ModelTierMeta {
  const mapped = MODEL_TIER_MAP[key];
  const tierKey: ModelTierKey = mapped
    ? mapped
    : serverTier && VALID_TIER_KEYS.has(serverTier as ModelTierKey)
      ? (serverTier as ModelTierKey)
      : "B";
  const base = MODEL_TIER_META[tierKey];
  const loc = TIER_TEXT_LOCALE[tierKey][locale] ?? TIER_TEXT_LOCALE[tierKey]["zh-CN"];
  return { ...base, ...loc };
}

export function getModelTierRank(key: string, serverTier?: string): number {
  return getModelTier(key, serverTier).rank;
}

export function getSeparationModelColor(key: string): string {
  return getModelTier(key).color;
}

export function getTranscriberColor(key: string): string {
  return getModelTier(key).color;
}

export interface ModelReadinessInfo {
  ready: boolean;
  statusTag?: string;
  actionMessage?: string;
  missingKeys?: string[];
  missingLabels?: string[];
  focusModelKey?: string;
}

const MODEL_SIZE_HINTS: Record<string, string> = {
  bs_roformer_hyperace: "660 MB",
  bs_roformer_resurrection: "660 MB",
  bs_roformer_revive2: "660 MB",
  bs_roformer_6s: "699 MB",
  bs_roformer_vocals: "612 MB",
  bs_roformer_4s: "527 MB",
  dereverb_mel_band_roformer: "871 MB",
  demucs_ft: "320 MB",
  demucs: "80 MB",
  transkun: "54 MB",
  aria_amt: "446 MB",
  bytedance_hr: "165 MB",
  muscriptor_medium: "1.2 GB",
  muscriptor_large: "5.1 GB",
  muscriptor_gguf_small: "198 MB",
  muscriptor_gguf_medium: "615 MB",
  muscriptor_gguf_large: "2.8 GB",
  beat_this: "85 MB",
  btc_chord: "12 MB",
  vocal_rmvpe: "181 MB",
  drum_adtof: "35 MB",
};

export function formatMissingModelLabel(
  key: string,
  locale: LocaleCode = "zh-CN",
  models?: ModelInfo[]
): string {
  const info = models?.find((m) => m.key === key);
  const title = localizeModelTitle(key, info?.label || key, locale);
  const size = MODEL_SIZE_HINTS[key];
  return size ? `${title} (${size})` : title;
}

const READINESS_TAGS: Record<
  "pendingBuild" | "missing" | "missingPrereq" | "needMembers" | "need4th" | "needToken" | "needRuntime",
  Record<LocaleCode, string>
> = {
  pendingBuild: { "zh-CN": "缺运行程序", en: "Needs Binary", "zh-TW": "缺執行程式", ja: "実行ファイル未", ru: "Нет бинарника" },
  missing: { "zh-CN": "未下载", en: "Not Installed", "zh-TW": "未下載", ja: "未取得", ru: "Не скачано" },
  missingPrereq: { "zh-CN": "缺前置权重", en: "Missing Req.", "zh-TW": "缺前置權重", ja: "前提モデル不足", ru: "Нет баз. весов" },
  needMembers: { "zh-CN": "待补成员", en: "Need Members", "zh-TW": "待補成員", ja: "メンバー不足", ru: "Нет моделей" },
  need4th: { "zh-CN": "待补第4成员", en: "Need 4th Model", "zh-TW": "待補第4成員", ja: "第4モデル不足", ru: "Нужна 4-я модель" },
  needToken: { "zh-CN": "需密钥", en: "Needs HF Key", "zh-TW": "需金鑰", ja: "HF Token要", ru: "Нужен ключ HF" },
  needRuntime: { "zh-CN": "缺运行包", en: "No Runtime", "zh-TW": "缺執行套件", ja: "ランタイム不足", ru: "Нет среды" },
};

/** 根据后端模型中心状态判定工作台选定模型是否已可运行，并返回统一提示文案。 */
export function getModelReadinessInfo(
  kind: "sep" | "trans",
  key: string,
  models?: ModelInfo[],
  muscriptorStatus?: MuScriptorStatus | null,
  ggufStatus?: MuScriptorGgufStatus | null,
  locale: LocaleCode = "zh-CN"
): ModelReadinessInfo {
  const tag = (k: keyof typeof READINESS_TAGS) => READINESS_TAGS[k][locale] ?? READINESS_TAGS[k]["zh-CN"];

  if (kind === "trans" && key === "muscriptor_gguf") {
    const anyReady =
      ggufStatus?.any_weight_ready ||
      Boolean(
        models?.some(
          (m) =>
            (m.key === "muscriptor_gguf_small" ||
              m.key === "muscriptor_gguf_medium" ||
              m.key === "muscriptor_gguf_large") &&
            m.ready
        )
      );
    if (ggufStatus && !ggufStatus.binary_found) {
      const actionMsg = anyReady
        ? locale === "en"
          ? "GGUF weights are downloaded, but omip-muscriptor-gguf.exe is missing. Switch to PyTorch MuScriptor Large/Medium on NVIDIA GPUs or compile the Vulkan binary."
          : locale === "zh-TW"
            ? "GGUF 權重檔已下載完成，但缺少執行程式 omip-muscriptor-gguf.exe（N 卡可直接改用 PyTorch 版 MuScriptor Large / Medium 免編譯運行）。"
            : locale === "ja"
              ? "GGUF重みは取得済みですが、omip-muscriptor-gguf.exe が未配置です（NVIDIA GPUは PyTorch 版 MuScriptor をそのまま利用できます）。"
              : locale === "ru"
                ? "Веса GGUF скачаны, но не хватает omip-muscriptor-gguf.exe (для NVIDIA используйте PyTorch-версию MuScriptor без сборки)."
                : "GGUF 权重已下载，但缺少原生执行程序 omip-muscriptor-gguf.exe（N 卡可直接改用 PyTorch 版 MuScriptor Large / Medium 免编译运行）。"
        : locale === "en"
          ? "omip-muscriptor-gguf.exe not found. Check Vulkan setup in Models."
          : locale === "zh-TW"
            ? "未偵測到原生執行程式 omip-muscriptor-gguf.exe。請先在「模型中心」查看 Vulkan 原生部署或執行編譯腳本。"
            : locale === "ja"
              ? "omip-muscriptor-gguf.exe が未配置です。モデル管理でVulkan環境を確認してください。"
              : locale === "ru"
                ? "Не найден omip-muscriptor-gguf.exe. Проверьте раздел Vulkan в «Моделях»."
                : "未检测到原生执行程序 omip-muscriptor-gguf.exe。请先在「模型中心」查看 Vulkan 原生部署或运行编译脚本。";
      return {
        ready: false,
        statusTag: tag("pendingBuild"),
        focusModelKey: "muscriptor_gguf_medium",
        actionMessage: actionMsg,
      };
    }
    if (!anyReady) {
      const mKey = "muscriptor_gguf_medium";
      return {
        ready: false,
        statusTag: tag("missing"),
        missingKeys: [mKey],
        missingLabels: [formatMissingModelLabel(mKey, locale, models)],
        focusModelKey: mKey,
        actionMessage:
          locale === "en"
            ? "No GGUF weights found (Small / Medium / Large). Download one in Models (token-free)."
            : locale === "ja"
              ? "GGUF重みが未取得です。「モデル」画面からToken不要で取得してください。"
              : locale === "ru"
                ? "Веса GGUF не скачаны. Загрузите их без токена в «Моделях»."
                : "尚未下载 GGUF 多乐器权重（Small / Medium / Large），请先在「模型中心」免登录一键下载。",
      };
    }
    return { ready: true };
  }

  if (!models || models.length === 0) {
    return { ready: true };
  }
  const byKey = new Map(models.map((m) => [m.key, m]));

  const twoStageStage1Map: Record<string, { s1Key: string; s1Label: string; title: string }> = {
    bs_roformer_hyperace_2stage: {
      s1Key: "bs_roformer_hyperace",
      s1Label: "BS-RoFormer HyperACE v2",
      title: localizeModelTitle("bs_roformer_hyperace_2stage", "HyperACE v2 2-Stage", locale),
    },
    bs_roformer_resurrection_2stage: {
      s1Key: "bs_roformer_resurrection",
      s1Label: "BS-RoFormer Resurrection",
      title: localizeModelTitle("bs_roformer_resurrection_2stage", "Resurrection 2-Stage", locale),
    },
    bs_roformer_sw_2stage: {
      s1Key: "bs_roformer_vocals",
      s1Label: "BS-RoFormer ViperX 2-Stem",
      title: localizeModelTitle("bs_roformer_sw_2stage", "ViperX 2-Stage", locale),
    },
  };

  if (kind === "sep" && key in twoStageStage1Map) {
    const spec = twoStageStage1Map[key];
    const stage1Ready = Boolean(byKey.get(spec.s1Key)?.ready);
    const stem6Ready = Boolean(byKey.get("bs_roformer_6s")?.ready);
    if (!stage1Ready || !stem6Ready) {
      const missing: string[] = [];
      const missingKeys: string[] = [];
      if (!stage1Ready) {
        missing.push(spec.s1Label);
        missingKeys.push(spec.s1Key);
      }
      if (!stem6Ready) {
        missing.push("BS-RoFormer 6-Stem");
        missingKeys.push("bs_roformer_6s");
      }
      const actionMessage =
        locale === "en"
          ? `${spec.title} requires: ${missing.join(", ")}. Download in Models first.`
          : locale === "ja"
            ? `${spec.title} には ${missing.join("・")} が必要です。「モデル」画面で取得してください。`
            : locale === "ru"
              ? `Для ${spec.title} требуются: ${missing.join(", ")}. Скачайте их в «Моделях».`
              : `${spec.title} 缺少前置权重：${missing.join("、")}，请先前往「模型中心」下载。`;
      return {
        ready: false,
        statusTag: tag("missingPrereq"),
        missingKeys,
        missingLabels: missingKeys.map((mk) => formatMissingModelLabel(mk, locale, models)),
        focusModelKey: missingKeys[0],
        actionMessage,
      };
    }
    return { ready: true };
  }

  if (kind === "trans" && key === "ensemble_pro") {
    const ensembleKeys = ["transkun", "aria_amt", "bytedance_hr"];
    const missingKeys = ensembleKeys.filter((k) => !byKey.get(k)?.ready);
    const memberReady = ensembleKeys.length - missingKeys.length;
    if (memberReady < 2) {
      return {
        ready: false,
        statusTag: tag("needMembers"),
        missingKeys,
        missingLabels: missingKeys.map((mk) => formatMissingModelLabel(mk, locale, models)),
        focusModelKey: missingKeys[0] ?? "aria_amt",
        actionMessage:
          locale === "en"
            ? "Ensemble Pro requires >=2 base models (Transkun / Aria-AMT / ByteDance). Install them in Models."
            : locale === "ja"
              ? "Ensemble Pro には基礎モデル2つ以上（Transkun / Aria-AMT / ByteDance）が必要です。"
              : locale === "ru"
                ? "Для Ensemble Pro нужно ≥2 базовых моделей (Transkun / Aria-AMT / ByteDance)."
                : "Ensemble Pro 需要至少 2 个底层单模型（Transkun / Aria-AMT / ByteDance），请先前往「模型中心」下载。",
      };
    }
    return { ready: true };
  }

  if (kind === "trans" && key === "ensemble_ultra") {
    const baseKeys = ["transkun", "aria_amt", "bytedance_hr"];
    const missingBase = baseKeys.filter((k) => !byKey.get(k)?.ready);
    const baseReadyCount = baseKeys.length - missingBase.length;
    const msNativeReady = ["muscriptor_large", "muscriptor_medium"].some(
      (mk) =>
        Boolean(byKey.get(mk)?.ready) &&
        byKey.get(mk)?.package_installed !== false &&
        muscriptorStatus?.package_installed !== false
    );
    const msGgufReady =
      Boolean(ggufStatus?.binary_found) &&
      ["muscriptor_gguf_large", "muscriptor_gguf_medium"].some((mk) => Boolean(byKey.get(mk)?.ready));
    if (baseReadyCount < 2) {
      return {
        ready: false,
        statusTag: tag("needMembers"),
        missingKeys: missingBase,
        missingLabels: missingBase.map((mk) => formatMissingModelLabel(mk, locale, models)),
        focusModelKey: missingBase[0] ?? "aria_amt",
        actionMessage:
          locale === "en"
            ? "Ensemble Ultra requires >=2 physical-duration models (Transkun / Aria-AMT / ByteDance)."
            : locale === "ja"
              ? "Ensemble Ultra には基礎ピアノ2モデル以上が必要です。"
              : locale === "ru"
                ? "Для Ensemble Ultra нужно ≥2 базовых моделей пианино."
                : "Ensemble Ultra 需要至少 2 个物理键长模型（Transkun / Aria-AMT / ByteDance），请先前往「模型中心」下载。",
      };
    }
    if (!msNativeReady && !msGgufReady) {
      return {
        ready: false,
        statusTag: tag("need4th"),
        missingKeys: ["muscriptor_gguf_medium"],
        missingLabels: [formatMissingModelLabel("muscriptor_gguf_medium", locale, models)],
        focusModelKey: "muscriptor_gguf_medium",
        actionMessage:
          locale === "en"
            ? "Ensemble Ultra also needs 1 ready MuScriptor (Native or token-free GGUF Medium/Large) in Models."
            : locale === "ja"
              ? "Ensemble Ultra には追加で MuScriptor（ネイティブまたは Token不要 GGUF Medium/Large）が1つ必要です。"
              : locale === "ru"
                ? "Для Ensemble Ultra также нужен 1 готовый MuScriptor (нативный или GGUF Medium/Large)."
                : "Ensemble Ultra 还需 1 个已就绪的 MuScriptor（原生 Large/Medium 或免密钥 GGUF Large/Medium），请先在「模型中心」下载。",
      };
    }
    return { ready: true };
  }

  const info = byKey.get(key);
  if (!info) {
    return { ready: true };
  }

  if (key === "muscriptor_medium" || key === "muscriptor_large") {
    const label = key === "muscriptor_large" ? "MuScriptor Large (1.4B)" : "MuScriptor Medium";
    const sizeTxt = key === "muscriptor_large" ? "5.1 GB" : "1.2 GB";
    if (!info.ready) {
      if (muscriptorStatus?.has_token) {
        return {
          ready: false,
          statusTag: tag("missing"),
          missingKeys: [key],
          focusModelKey: key,
          actionMessage:
            locale === "en"
              ? `${label} weights (~${sizeTxt}) are not downloaded yet. Download in Models.`
              : locale === "ja"
                ? `${label} 重み（約${sizeTxt}）が未取得です。「モデル」画面でダウンロードしてください。`
                : locale === "ru"
                  ? `Веса ${label} (~${sizeTxt}) не скачаны. Загрузите их в «Моделях».`
                  : `${label} 模型权重尚未下载（约 ${sizeTxt}），请先前往「模型中心」点击下载。`,
        };
      }
      return {
        ready: false,
        statusTag: tag("needToken"),
        missingKeys: [key],
        missingLabels: [formatMissingModelLabel(key, locale, models)],
        focusModelKey: key,
        actionMessage:
          locale === "en"
            ? `${label} requires configuring your free Hugging Face Read Token in Models.`
            : locale === "ja"
              ? `${label} を使うには「モデル」画面で4ステップの HF Token 設定が必要です。`
              : locale === "ru"
                ? `Для ${label} настройте бесплатный HF Token в разделе «Модели».`
                : `${label} 尚未配置 HF 密钥并下载模型，请先前往「模型中心」完成 4 步配置密钥并下载。`,
      };
    }
    if (info.package_installed === false || muscriptorStatus?.package_installed === false) {
      return {
        ready: false,
        statusTag: tag("needRuntime"),
        missingKeys: [key],
        missingLabels: [formatMissingModelLabel(key, locale, models)],
        focusModelKey: key,
        actionMessage:
          locale === "en"
            ? `${label} weights are ready, but Python package muscriptor is missing. Click Install Runtime in Models.`
            : locale === "ja"
              ? `${label} の重みはありますが muscriptor ランタイムが未導入です。`
              : locale === "ru"
                ? `Веса ${label} скачаны, но не установлен пакет muscriptor.`
                : `${label} 模型权重已就绪，但缺少 muscriptor 运行包，请前往「模型中心」点击「补装运行组件」。`,
      };
    }
    return { ready: true };
  }

  if (!info.ready) {
    const labelStr = formatMissingModelLabel(key, locale, models);
    return {
      ready: false,
      statusTag: tag("missing"),
      missingKeys: [key],
      missingLabels: [labelStr],
      focusModelKey: key,
      actionMessage:
        locale === "en"
          ? `${labelStr} is not installed yet. Download it in Models first.`
          : locale === "ja"
            ? `${labelStr} は未取得です。先に「モデル」画面でダウンロードしてください。`
            : locale === "ru"
              ? `${labelStr} ещё не скачана. Загрузите её в «Моделях».`
              : `缺少模型「${labelStr}」，请先前往「模型中心」下载后再开始。`,
    };
  }
  return { ready: true };
}

const HW_TIER_RANK: Record<string, number> = {
  cpu: 0,
  "4g": 1,
  "6g": 2,
  "8g": 3,
};

export function getModelMinTier(
  kind: "sep" | "trans",
  key: string,
  separationModels?: SeparationModelOption[],
  ggufVariant = "medium"
): "cpu" | "4g" | "6g" | "8g" {
  if (kind === "sep") {
    const found = separationModels?.find((m) => m.key === key)?.min_tier;
    if (found && found in HW_TIER_RANK) return found as "cpu" | "4g" | "6g" | "8g";
    if (key === "demucs") return "4g";
    return "6g";
  }
  if (key === "transkun" || key === "vocal_rmvpe" || key === "drum_adtof") return "cpu";
  if (key === "aria_amt" || key === "bytedance_hr" || key === "ensemble_pro") return "4g";
  if (key === "muscriptor_medium") return "6g";
  if (key === "muscriptor_large" || key === "ensemble_ultra") return "8g";
  if (key === "muscriptor_gguf") {
    if (ggufVariant === "small") return "cpu";
    if (ggufVariant === "large") return "6g";
    return "4g";
  }
  if (key === "muscriptor_gguf_small") return "cpu";
  if (key === "muscriptor_gguf_medium") return "4g";
  if (key === "muscriptor_gguf_large") return "6g";
  return "4g";
}

export interface HardwareOverloadStatus {
  overloaded: boolean;
  severeRamRisk: boolean;
  currentTier: string;
  requiredTier: string;
  vulkanTip: boolean;
  freeRamGib: number;
}

export function checkHardwareOverload(args: {
  kind: "sep" | "trans";
  key: string;
  systemInfo?: SystemInfo | null;
  separationModels?: SeparationModelOption[];
  dereverb?: boolean;
  ggufVariant?: string;
}): HardwareOverloadStatus {
  const { kind, key, systemInfo, separationModels, dereverb, ggufVariant = "medium" } = args;
  const gpu = systemInfo?.gpu;
  const gpuAvailable = Boolean(gpu?.available);
  const rawTier =
    typeof gpu?.tier === "string"
      ? gpu.tier
      : typeof gpu?.tier?.tier === "string"
        ? gpu.tier.tier
        : "cpu";
  const currentTier = gpuAvailable ? rawTier.toLowerCase() : "cpu";
  const curRank = HW_TIER_RANK[currentTier] ?? 0;

  let reqTier = getModelMinTier(kind, key, separationModels, ggufVariant);
  if (dereverb && (HW_TIER_RANK[reqTier] ?? 0) < HW_TIER_RANK["6g"]) {
    reqTier = "6g";
  }
  const reqRank = HW_TIER_RANK[reqTier] ?? 0;

  const vulkanOk = Boolean(gpu?.vulkan_available);
  const isGguf = key.startsWith("muscriptor_gguf");
  const overloaded = isGguf && vulkanOk ? false : curRank < reqRank;

  const freeRamGib = Number(systemInfo?.ram?.free_gib ?? 0);
  const severeRamRisk = !gpuAvailable && reqRank >= 2 && freeRamGib > 0 && freeRamGib < 6.0;
  const vulkanTip = !gpuAvailable && vulkanOk && !isGguf && kind === "trans";

  return {
    overloaded,
    severeRamRisk,
    currentTier,
    requiredTier: reqTier,
    vulkanTip,
    freeRamGib,
  };
}
