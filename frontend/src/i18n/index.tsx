import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { omipClient } from "../api/client";
import { zhCN, type MessageKey } from "./zh-CN";
import { en } from "./en";
import { zhTW } from "./zh-TW";
import { ja } from "./ja";
import { ru } from "./ru";

export type LocaleCode = "zh-CN" | "en" | "zh-TW" | "ja" | "ru";

export type { MessageKey };

export const LOCALE_OPTIONS: Array<{
  code: LocaleCode;
  nativeLabel: string;
  shortLabel: string;
  htmlLang: string;
}> = [
  { code: "zh-CN", nativeLabel: "简体中文", shortLabel: "简", htmlLang: "zh-CN" },
  { code: "en", nativeLabel: "English", shortLabel: "EN", htmlLang: "en" },
  { code: "zh-TW", nativeLabel: "繁體中文", shortLabel: "繁", htmlLang: "zh-TW" },
  { code: "ja", nativeLabel: "日本語", shortLabel: "日", htmlLang: "ja" },
  { code: "ru", nativeLabel: "Русский", shortLabel: "RU", htmlLang: "ru" },
];

const DICTIONARIES: Record<LocaleCode, Record<MessageKey, string>> = {
  "zh-CN": zhCN,
  en,
  "zh-TW": zhTW,
  ja,
  ru,
};

const STORAGE_KEY = "omip.locale";

export function normalizeLocale(raw?: string | null): LocaleCode {
  if (!raw) return "zh-CN";
  const found = LOCALE_OPTIONS.find((opt) => opt.code.toLowerCase() === raw.trim().toLowerCase());
  return found ? found.code : "zh-CN";
}

function detectInitialLocale(): LocaleCode {
  try {
    const cached = window.localStorage.getItem(STORAGE_KEY);
    if (cached) return normalizeLocale(cached);
  } catch {
    // ignore storage errors
  }
  return "zh-CN";
}

function formatTemplate(template: string, params?: Record<string, string | number>): string {
  if (!params) return template;
  return template.replace(/\{(\w+)\}/g, (_, key: string) =>
    Object.prototype.hasOwnProperty.call(params, key) ? String(params[key]) : `{${key}}`
  );
}

// ── 动态后端字段本地化表（保证切换语种后 0 中英俄日混杂）──

const MODEL_TITLE_LOCALE: Record<string, Partial<Record<LocaleCode, string>>> = {
  bs_roformer_hyperace_2stage: {
    "zh-CN": "HyperACE v2 两阶段超净 6 轨",
    en: "HyperACE v2 2-Stage Clean 6-Stem",
    "zh-TW": "HyperACE v2 兩階段超淨 6 軌",
    ja: "HyperACE v2 2段階高純度6ステム",
    ru: "HyperACE v2 2-этап. 6-стем",
  },
  bs_roformer_resurrection_2stage: {
    "zh-CN": "Resurrection 两阶段超净 6 轨",
    en: "Resurrection 2-Stage Clean 6-Stem",
    "zh-TW": "Resurrection 兩階段超淨 6 軌",
    ja: "Resurrection 2段階高純度6ステム",
    ru: "Resurrection 2-этап. 6-стем",
  },
  bs_roformer_sw_2stage: {
    "zh-CN": "ViperX 两阶段兼容 6 轨",
    en: "ViperX 2-Stage 6-Stem",
    "zh-TW": "ViperX 兩階段相容 6 軌",
    ja: "ViperX 2段階 6ステム",
    ru: "ViperX 2-этап. 6-стем",
  },
  bs_roformer_hyperace: {
    "zh-CN": "BS-RoFormer HyperACE v2",
    en: "BS-RoFormer HyperACE v2",
    "zh-TW": "BS-RoFormer HyperACE v2",
    ja: "BS-RoFormer HyperACE v2",
    ru: "BS-RoFormer HyperACE v2",
  },
  bs_roformer_resurrection: {
    "zh-CN": "BS-RoFormer Resurrection",
    en: "BS-RoFormer Resurrection",
    "zh-TW": "BS-RoFormer Resurrection",
    ja: "BS-RoFormer Resurrection",
    ru: "BS-RoFormer Resurrection",
  },
  bs_roformer_revive2: {
    "zh-CN": "BS-RoFormer Revive 2",
    en: "BS-RoFormer Revive 2",
    "zh-TW": "BS-RoFormer Revive 2",
    ja: "BS-RoFormer Revive 2",
    ru: "BS-RoFormer Revive 2",
  },
  bs_roformer_vocals: {
    "zh-CN": "BS-RoFormer ViperX 2 轨",
    en: "BS-RoFormer ViperX 2-Stem",
    "zh-TW": "BS-RoFormer ViperX 2 軌",
    ja: "BS-RoFormer ViperX 2ステム",
    ru: "BS-RoFormer ViperX 2 стема",
  },
  dereverb_mel_band_roformer: {
    "zh-CN": "Mel-Band RoFormer 去混响",
    en: "Mel-Band RoFormer De-Reverb",
    "zh-TW": "Mel-Band RoFormer 去殘響",
    ja: "Mel-Band RoFormer 残響除去",
    ru: "Mel-Band RoFormer Де-реверб",
  },
  bs_roformer_6s: {
    "zh-CN": "BS-RoFormer 6 轨（含钢琴）",
    en: "BS-RoFormer 6-Stem (Isolated Piano)",
    "zh-TW": "BS-RoFormer 6 軌（含獨立鋼琴）",
    ja: "BS-RoFormer 6ステム (独立ピアノ)",
    ru: "BS-RoFormer 6 стемов (пиано)",
  },
  bs_roformer_4s: {
    "zh-CN": "BS-RoFormer 4 轨",
    en: "BS-RoFormer 4-Stem",
    "zh-TW": "BS-RoFormer 4 軌",
    ja: "BS-RoFormer 4ステム",
    ru: "BS-RoFormer 4 стема",
  },
  demucs_ft: {
    "zh-CN": "Demucs htdemucs_ft",
    en: "Demucs htdemucs_ft (4-Stem)",
    "zh-TW": "Demucs htdemucs_ft",
    ja: "Demucs htdemucs_ft",
    ru: "Demucs htdemucs_ft (4 стема)",
  },
  demucs: {
    "zh-CN": "Demucs htdemucs",
    en: "Demucs htdemucs (Light)",
    "zh-TW": "Demucs htdemucs",
    ja: "Demucs htdemucs (軽量)",
    ru: "Demucs htdemucs (лёгкий)",
  },
  ensemble_ultra: {
    "zh-CN": "Ensemble Ultra (四模型究极融合)",
    en: "Ensemble Ultra (4-Model Consensus)",
    "zh-TW": "Ensemble Ultra (四模型究極融合)",
    ja: "Ensemble Ultra (4モデル究極統合)",
    ru: "Ensemble Ultra (4-модельный финал)",
  },
  ensemble_pro: {
    "zh-CN": "Ensemble Pro v2 (免密钥极精)",
    en: "Ensemble Pro v2 (No-Token 3-Model)",
    "zh-TW": "Ensemble Pro v2 (免金鑰極精)",
    ja: "Ensemble Pro v2 (Token不要 3モデル)",
    ru: "Ensemble Pro v2 (3 модели без ключа)",
  },
  transkun: {
    "zh-CN": "Transkun 2.0",
    en: "Transkun 2.0 (Built-in Piano)",
    "zh-TW": "Transkun 2.0",
    ja: "Transkun 2.0 (内蔵ピアノ)",
    ru: "Transkun 2.0 (встроенный)",
  },
  aria_amt: {
    "zh-CN": "Aria-AMT",
    en: "Aria-AMT (Soft-Note Fixed)",
    "zh-TW": "Aria-AMT",
    ja: "Aria-AMT (弱音補正版)",
    ru: "Aria-AMT (исправление тихих нот)",
  },
  bytedance_hr: {
    "zh-CN": "ByteDance High-Res",
    en: "ByteDance High-Res",
    "zh-TW": "ByteDance High-Res",
    ja: "ByteDance High-Res",
    ru: "ByteDance High-Res",
  },
  muscriptor_medium: {
    "zh-CN": "MuScriptor Medium (307M)",
    en: "MuScriptor Medium (307M)",
    "zh-TW": "MuScriptor Medium (307M)",
    ja: "MuScriptor Medium (307M)",
    ru: "MuScriptor Medium (307M)",
  },
  muscriptor_large: {
    "zh-CN": "MuScriptor Large (1.4B · 旗舰)",
    en: "MuScriptor Large (1.4B Flagship)",
    "zh-TW": "MuScriptor Large (1.4B · 旗艦)",
    ja: "MuScriptor Large (1.4B 最上位)",
    ru: "MuScriptor Large (1.4B флагман)",
  },
  muscriptor_gguf: {
    "zh-CN": "MuScriptor GGUF (全显卡 Vulkan)",
    en: "MuScriptor GGUF (Cross-GPU Vulkan)",
    "zh-TW": "MuScriptor GGUF (全顯卡 Vulkan)",
    ja: "MuScriptor GGUF (全GPU Vulkan)",
    ru: "MuScriptor GGUF (Vulkan)",
  },
  muscriptor_gguf_small: {
    "zh-CN": "MuScriptor GGUF · Small",
    en: "MuScriptor GGUF · Small",
    "zh-TW": "MuScriptor GGUF · Small",
    ja: "MuScriptor GGUF · Small",
    ru: "MuScriptor GGUF · Small",
  },
  muscriptor_gguf_medium: {
    "zh-CN": "MuScriptor GGUF · Medium",
    en: "MuScriptor GGUF · Medium",
    "zh-TW": "MuScriptor GGUF · Medium",
    ja: "MuScriptor GGUF · Medium",
    ru: "MuScriptor GGUF · Medium",
  },
  muscriptor_gguf_large: {
    "zh-CN": "MuScriptor GGUF · Large",
    en: "MuScriptor GGUF · Large",
    "zh-TW": "MuScriptor GGUF · Large",
    ja: "MuScriptor GGUF · Large",
    ru: "MuScriptor GGUF · Large",
  },
  beat_this: {
    "zh-CN": "Beat This 节拍模型",
    en: "Beat This Beat Tracker",
    "zh-TW": "Beat This 節拍模型",
    ja: "Beat This ビート検出",
    ru: "Beat This (детектор долей)",
  },
  btc_chord: {
    "zh-CN": "BTC-ISMIR19 和弦模型",
    en: "BTC-ISMIR19 Chord Recognizer",
    "zh-TW": "BTC-ISMIR19 和弦模型",
    ja: "BTC-ISMIR19 コード認識",
    ru: "BTC-ISMIR19 (аккорды)",
  },
  vocal_rmvpe: {
    "zh-CN": "RMVPE 人声主旋律",
    en: "RMVPE Vocal Melody",
    "zh-TW": "RMVPE 人聲主旋律",
    ja: "RMVPE ボーカル主旋律",
    ru: "RMVPE (вокальная мелодия)",
  },
  drum_adtof: {
    "zh-CN": "ADTOF 架子鼓专精",
    en: "ADTOF Drum Transcriber",
    "zh-TW": "ADTOF 爵士鼓專精",
    ja: "ADTOF ドラム専用採譜",
    ru: "ADTOF (ударные GM)",
  },
};

const MODEL_ROLE_LOCALE: Record<string, Partial<Record<LocaleCode, string>>> = {
  bs_roformer_hyperace: {
    "zh-CN": "日常主力 2 轨（人声 11.39 / 伴奏 17.70 dB），可单独拆人声/伴奏，也作为「HyperACE 两阶段超净 6 轨」的一阶段引擎。",
    en: "Daily 2-stem engine (Vocals 11.39 / Inst 17.70 dB); stage-1 filter for HyperACE 2-stage 6-stem.",
    "zh-TW": "日常主力 2 軌（人聲 11.39 / 伴奏 17.70 dB），可單獨拆人聲/伴奏或作為兩階段 6 軌一階段引擎。",
    ja: "日常主力2ステム（声11.39/伴奏17.70 dB）。2段階高純度6ステムの1段目も担当。",
    ru: "Основная 2-стем модель (вокал 11.39 / минус 17.70 дБ) и 1-й этап 6-стем конвейера.",
  },
  bs_roformer_resurrection: {
    "zh-CN": "难啃流行混音备选：伴奏提取专精微调版，对厚和声、强压缩流行歌的人声剥离更干脆，可独立拆 2 轨或联合 6 轨运行。",
    en: "Dense-mix backup: fine-tuned backing stripper that removes thick harmonies & compressed vocals cleanly.",
    "zh-TW": "難啃流行混音備選：伴奏提取專精微調版，對厚和聲與強壓縮流行曲人聲剝離更乾脆。",
    ja: "高密度ミックス向け：厚いコーラスや強い音圧のボーカルを鋭く分離（1段目予備）。",
    ru: "Для плотных миксов: глубоко убирает вокал и густые бэки, может работать в паре с 6-стем.",
  },
  bs_roformer_revive2: {
    "zh-CN": "超低串音去人声备选：Bleedless（抗串音残余）评分极高的版本，专攻难清干净的人声/伴奏分离。",
    en: "Ultra-low-bleed vocal/backing splitter tuned for stubborn vocal residue.",
    "zh-TW": "超低串音去人聲備選：Bleedless 抗殘留評分極高，專攻難清除的人聲分離。",
    ja: "超低ブリード予備モデル：ボーカル残りを極限まで抑える分離特化版。",
    ru: "Минимум взаимных утечек (Bleedless) для сложных записей вокала и минусов.",
  },
  dereverb_mel_band_roformer: {
    "zh-CN": "独立「去混响预处理」开关专用模型（anvuew less-aggressive，SDR 18.81 dB），专治 Live / 大厅混响导致的音符粘连与鬼音。",
    en: "Dedicated De-Reverb pre-pass (SDR 18.81 dB) for live rooms & heavy hall reverb.",
    "zh-TW": "獨立「去殘響前處理」開關專用模型（SDR 18.81 dB），專治現場或大廳殘響黏連。",
    ja: "独立「残響除去」スイッチ専用（SDR 18.81 dB）。ライブやホール残響による音のにじみを解消。",
    ru: "Отдельный препроцессор De-Reverb (SDR 18.81 дБ) для лайвов и гулких залов.",
  },
  bs_roformer_6s: {
    "zh-CN": "可将歌曲拆成钢琴、吉他、人声、鼓组、贝斯与其他伴奏共 6 条独立音轨，也是两阶段超净 6 轨的二阶段必装引擎。",
    en: "Splits into 6 stems (piano, guitar, vocals, drums, bass, other); required stage-2 engine.",
    "zh-TW": "將歌曲拆分為鋼琴、吉他、人聲、鼓組、貝斯與其他伴奏共 6 軌，亦為兩階段必裝引擎。",
    ja: "ピアノ・ギター・ボーカル・ドラム・ベース・その他に6分離。2段階分離の2段目必須エンジン。",
    ru: "Делит трек на 6 стемов (пиано, гитара, вокал, ударные, бас, проч.); нужен для 2-этапа.",
  },
  bs_roformer_vocals: {
    "zh-CN": "经典 ViperX-1297 人声/伴奏旗舰（SDR 12.98 dB），可独立拆 2 轨或联合 6 轨跑兼容模式两阶段分离。",
    en: "Classic ViperX-1297 vocal/instrumental separator (SDR 12.98 dB).",
    "zh-TW": "經典 ViperX-1297 人聲/伴奏旗艦（SDR 12.98 dB），支援 2 軌或相容兩階段分離。",
    ja: "定番 ViperX-1297 ボーカル/伴奏分離（SDR 12.98 dB）。",
    ru: "Классический ViperX-1297 для разделения вокала и минуса (SDR 12.98 дБ).",
  },
  bs_roformer_4s: {
    "zh-CN": "MUSDB18 高精度 4 轨超精分离模型（人声 / 鼓组 / 贝斯 / 其他伴奏），信噪比高于传统 Demucs。",
    en: "Top MUSDB18 SDR 4-stem separator (vocals / drums / bass / other).",
    "zh-TW": "MUSDB18 高精度 4 軌分離模型（人聲 / 鼓組 / 貝斯 / 其他），信噪比高於傳統 Demucs。",
    ja: "MUSDB18 高SDR 4ステム分離（ボーカル/ドラム/ベース/その他）。",
    ru: "Точный 4-стем разделитель MUSDB18 (вокал / ударные / бас / проч.).",
  },
  demucs_ft: {
    "zh-CN": "经典高精度 4 轨分离模型（共 4 个分片权重），适合与 BS-RoFormer 对比人声和伴奏听感。",
    en: "Classic fine-tuned 4-stem model (4 shards) for tonal comparison.",
    "zh-TW": "經典高精度 4 軌分離模型（共 4 個分片權重），適合與 BS-RoFormer 對比聽感。",
    ja: "定番の高精度4ステム分離モデル（4シャード構成）。",
    ru: "Классическая дообученная 4-стем модель для сравнения звучания.",
  },
  demucs: {
    "zh-CN": "轻量 4 轨省空间版本，适合 4GB 显存或纯 CPU 电脑快速分离兜底。",
    en: "Compact 4-stem fallback for 4GB VRAM or CPU-only systems.",
    "zh-TW": "輕量 4 軌省空間版本，適合 4GB 顯存或純 CPU 電腦快速分離。",
    ja: "4GB VRAM・CPU環境向けの超軽量4ステム分離。",
    ru: "Компактная 4-стем модель для 4 ГБ VRAM или чистого CPU.",
  },
  ensemble_ultra: {
    "zh-CN": "Pro 三模型 + 精选 MuScriptor 高权起音共识；物理键长与 CC64 严格隔离防糊。",
    en: "3-model Pro + MuScriptor onset consensus with isolated duration & CC64 sustain.",
    "zh-TW": "Pro 三模型 + 精選 MuScriptor 高權起音共識；物理鍵長與 CC64 嚴格防糊隔離。",
    ja: "Pro 3モデル＋MuScriptorアタック合議（鍵長とCC64を厳格分離）。",
    ru: "Ансамбль Pro + атаки MuScriptor (длительность нот и CC64 строго изолированы).",
  },
  ensemble_pro: {
    "zh-CN": "Transkun + Aria-AMT + ByteDance 三模型融合，100% 免密钥。",
    en: "Transkun + Aria-AMT + ByteDance consensus, 100% token-free.",
    "zh-TW": "Transkun + Aria-AMT + ByteDance 三模型融合，100% 免金鑰。",
    ja: "Transkun＋Aria-AMT＋ByteDance 3モデル統合（Token不要）。",
    ru: "Консенсус Transkun + Aria-AMT + ByteDance (без токена).",
  },
  transkun: {
    "zh-CN": "速度快、起音准的主力钢琴转写引擎（权重已随软件内置，点击下载即可秒级复制就绪）。",
    en: "Fast, crisp onset piano engine (weights bundled; ready within seconds).",
    "zh-TW": "速度快、起音準的主力鋼琴轉寫引擎（權重已隨軟體內建）。",
    ja: "高速・高アタック精度の主力ピアノ採譜（重み同梱済）。",
    ru: "Быстрый и точный движок пианино (веса уже в комплекте).",
  },
  aria_amt: {
    "zh-CN": "擅长大混响录音室、现场实录钢琴，已针对极弱音防漏和长曲防截断专项优化。",
    en: "Excels on live/reverberant recordings with soft-note & long-piece fixes.",
    "zh-TW": "擅長大殘響錄音室與現場實錄鋼琴，已針對極弱音防漏與長曲防截斷最佳化。",
    ja: "生録音・大残響ピアノに強く、極弱音保護・長時間分割に対応。",
    ru: "Отлично справляется с живыми записями, тихими нотами (ppp) и длинными пьесами.",
  },
  bytedance_hr: {
    "zh-CN": "纯钢琴和弦与延音踏板判定稳健；遇到非钢琴混合编曲时易出现偏差，复杂曲目建议优选 S 旗舰或 A+ 次旗舰模型。",
    en: "Strong solo-piano chords & CC64 sustain estimation (prefer S/A+ on non-piano mixes).",
    "zh-TW": "純鋼琴和弦與延音踏板判定穩健；複雜混合編曲建議優選 S 旗艦或 A+ 次旗艦。",
    ja: "クラシックの和音・CC64ペダル推定が安定（混在曲はS/A+推奨）。",
    ru: "Стабильные аккорды и педаль для чистого пианино (в миксах лучше S/A+).",
  },
  muscriptor_medium: {
    "zh-CN": "多乐器高精度大模型（约 1.2 GB），内置声学防漏防错双校与低音/时序校准；需绑定免费 HF 密钥后下载。",
    en: "307M multi-instrument transcriber (~1.2 GB) with anti-bleed calibration; requires free HF Token.",
    "zh-TW": "多樂器高精度大模型（約 1.2 GB），內建防漏雙校；需綁定免費 HF 金鑰後下載。",
    ja: "マルチ楽器高精度モデル（約1.2 GB）。無料のHF Token設定後にダウンロード可能。",
    ru: "Мульти-инструментальная модель 307M (~1.2 ГБ); нужен бесплатный HF Token.",
  },
  muscriptor_large: {
    "zh-CN": "48 层 1.4B 全参数多乐器旗舰大模型（CUDA BF16 显存约 3.5 GB 适配 8G 显卡），复杂编曲与密度远超 Medium；共用 HF 密钥。",
    en: "48-layer 1.4B flagship (~5.1 GB; ~3.5 GB VRAM in BF16); shares HF Token.",
    "zh-TW": "48 層 1.4B 全參數多樂器旗艦（約 5.1 GB）；共用 HF 金鑰。",
    ja: "48層1.4B最上位マルチモデル（約5.1 GB / BF16 約3.5 GB VRAM）。HF Token共用。",
    ru: "Флагман 1.4B (48 слоёв, ~5.1 ГБ / ~3.5 ГБ VRAM в BF16); общий HF Token.",
  },
  muscriptor_gguf_small: {
    "zh-CN": "免 Token / 原生极速：muscriptor.cpp 原生量化小模型（约 200 MB），支持 Vulkan A/I/N 全显卡与纯 CPU 实时流式出音。",
    en: "Token-free native GGUF Small (~200 MB) for Vulkan (AMD/Intel/NVIDIA) & CPU streaming.",
    "zh-TW": "免 Token / 原生極速：muscriptor.cpp 量化小模型（約 200 MB），支援 Vulkan 全顯卡與 CPU 串流。",
    ja: "Token不要・軽量GGUF（約200 MB）。Vulkan全GPU/CPUリアルタイム出力対応。",
    ru: "Без токена · компактная GGUF (~200 МБ) для Vulkan (AMD/Intel/NVIDIA) и CPU.",
  },
  muscriptor_gguf_medium: {
    "zh-CN": "免 Token / 全显卡主力：muscriptor.cpp 原生量化均衡模型（约 590 MB），支持边转边画音符与断点续跑。",
    en: "Token-free balanced GGUF (~590 MB) across Vulkan GPUs & CPU with streaming checkpoints.",
    "zh-TW": "免 Token / 全顯卡主力：muscriptor.cpp 量化均衡模型（約 590 MB），支援即時串流與斷點續跑。",
    ja: "Token不要・主力GGUF（約590 MB）。Vulkan全GPU対応・ストリーム＆レジューム。",
    ru: "Без токена · основная GGUF (~590 МБ) с потоковым выводом и чекпоинтами.",
  },
  muscriptor_gguf_large: {
    "zh-CN": "免 Token / 1.4B 旗舰：muscriptor.cpp 全参数量化大模型（约 2.6 GB），免 PyTorch 享最高多乐器与复杂钢琴细节精度。",
    en: "Token-free 1.4B flagship GGUF (~2.6 GB) with max multi-instrument detail without PyTorch.",
    "zh-TW": "免 Token / 1.4B 旗艦：量化大模型（約 2.6 GB），免 PyTorch 享最高精度。",
    ja: "Token不要・1.4B最上位GGUF（約2.6 GB）。PyTorch不要で最高精度。",
    ru: "Без токена · флагман 1.4B GGUF (~2.6 ГБ) максимальной точности без PyTorch.",
  },
  beat_this: {
    "zh-CN": "CPJKU 深度学习节拍、强拍与真实拍号追踪模型，未下载时自动使用 librosa 节拍兜底。",
    en: "Deep beat, downbeat & meter tracker (falls back to librosa if absent).",
    "zh-TW": "CPJKU 深度節拍與拍號追蹤模型，未下載時自動使用 librosa 兜底。",
    ja: "深層ビート・ダウンビート・拍子推定モデル（未導入時はlibrosa併用）。",
    ru: "Глубокий трекер долей, тактов и метра (резерв — librosa).",
  },
  btc_chord: {
    "zh-CN": "170 类双向 Transformer 神经网络和弦识别（约 12 MB），驱动五线谱与瀑布流和弦栏。",
    en: "170-class bidirectional Transformer chord recognition (~12 MB) for score & waterfall.",
    "zh-TW": "170 類雙向 Transformer 和弦辨識（約 12 MB），驅動五線譜與瀑布流和弦欄。",
    ja: "170種コード認識Transformer（約12 MB）。五線譜・フォールコード欄用。",
    ru: "Распознавание 170 аккордов (Transformer, ~12 МБ) для партитуры и водопада.",
  },
  vocal_rmvpe: {
    "zh-CN": "抗混响、抗伴奏强力人声基频提取引擎，直接输出单声部主旋律 MIDI（建议选分离后的人声轨使用）。",
    en: "Robust vocal F0 extractor into monophonic lead MIDI (best on separated vocals).",
    "zh-TW": "強力人聲基頻擷取引擎，直接輸出單聲部主旋律 MIDI（建議搭配人聲軌）。",
    ja: "耐残響ボーカルF0抽出エンジン。単旋律MIDI出力（分離ボーカル推奨）。",
    ru: "Извлечение вокальной мелодии F0 в одноголосный MIDI (лучше на стеме вокала).",
  },
  drum_adtof: {
    "zh-CN": "Frame-RNN 鼓组专精引擎，精准识别底鼓/军鼓/踩镲/桶鼓/吊镲并输出标准 GM 10 通道鼓轨。",
    en: "Frame-RNN drum transcriber (kick/snare/hi-hat/toms/cymbals) to GM ch.10.",
    "zh-TW": "Frame-RNN 鼓組專精引擎，精準辨識並輸出標準 GM 第 10 通道鼓軌。",
    ja: "Frame-RNN ドラム専用採譜（GM Ch.10 出力）。",
    ru: "Frame-RNN транскрипция ударных в стандартный канал GM 10.",
  },
};

export function localizeApproxSize(approxSize: string | undefined, locale: LocaleCode): string {
  if (!approxSize) return "--";
  if (locale === "zh-CN") return approxSize;
  if (locale === "zh-TW" || locale === "ja") return approxSize.replace(/^约\s*/, "約 ");
  return approxSize.replace(/^约\s*/, "~");
}

const INSTRUMENT_LOCALE: Record<string, Partial<Record<LocaleCode, string>>> = {
  acoustic_piano: { "zh-CN": "大钢琴 (Acoustic Piano)", en: "Acoustic Piano", "zh-TW": "大鋼琴 (Acoustic Piano)", ja: "アコースティックピアノ", ru: "Рояль / Пианино" },
  violin: { "zh-CN": "小提琴 (Violin)", en: "Violin", "zh-TW": "小提琴 (Violin)", ja: "バイオリン", ru: "Скрипка" },
  cello: { "zh-CN": "大提琴 (Cello)", en: "Cello", "zh-TW": "大提琴 (Cello)", ja: "チェロ", ru: "Виолончель" },
  acoustic_guitar: { "zh-CN": "木吉他 (Acoustic Guitar)", en: "Acoustic Guitar", "zh-TW": "木吉他 (Acoustic Guitar)", ja: "アコースティックギター", ru: "Акуст. гитара" },
  electric_guitar: { "zh-CN": "电吉他 (Electric Guitar)", en: "Electric Guitar", "zh-TW": "電吉他 (Electric Guitar)", ja: "エレキギター", ru: "Электрогитара" },
  bass: { "zh-CN": "贝斯 (Bass)", en: "Bass", "zh-TW": "貝斯 (Bass)", ja: "ベース", ru: "Бас-гитара" },
  drums: { "zh-CN": "鼓组 (Drums)", en: "Drums", "zh-TW": "鼓組 (Drums)", ja: "ドラム", ru: "Ударные" },
  flute: { "zh-CN": "长笛 (Flute)", en: "Flute", "zh-TW": "長笛 (Flute)", ja: "フルート", ru: "Флейта" },
  voice: { "zh-CN": "人声旋律 (Vocal)", en: "Vocal Melody", "zh-TW": "人聲旋律 (Vocal)", ja: "ボーカル", ru: "Вокал" },
};

const CACHE_CATEGORY_LOCALE: Record<string, Partial<Record<LocaleCode, string>>> = {
  rendered_wavs: { "zh-CN": "试听合成音频缓存", en: "Preview Rendered Audio", "zh-TW": "試聽合成音訊快取", ja: "試聴用レンダ音声キャッシュ", ru: "Кэш аудио предпрослушки" },
  stems: { "zh-CN": "分轨音频缓存", en: "Separated Stems Cache", "zh-TW": "分軌音訊快取", ja: "分離ステム音声キャッシュ", ru: "Кэш разделённых стемов" },
  audio_decode: { "zh-CN": "音频解码缓存", en: "Audio Decode Cache", "zh-TW": "音訊解碼快取", ja: "音声デコードキャッシュ", ru: "Кэш декодированного аудио" },
  spectrograms: { "zh-CN": "雷达声学特征缓存", en: "Radar Acoustic Cache", "zh-TW": "雷達聲學特徵快取", ja: "レーダー音響特徴キャッシュ", ru: "Кэш акустич. фич радара" },
  midi: { "zh-CN": "中间 MIDI 缓存", en: "Intermediate MIDI Cache", "zh-TW": "中間 MIDI 快取", ja: "中間 MIDI キャッシュ", ru: "Промежуточный кэш MIDI" },
  exports: { "zh-CN": "临时导出缓存", en: "Temporary Export Cache", "zh-TW": "暫存匯出快取", ja: "一時書き出しキャッシュ", ru: "Временный кэш экспорта" },
};

export function localizeModelTitle(id: string, fallbackName: string | undefined, locale: LocaleCode): string {
  const row = MODEL_TITLE_LOCALE[id];
  if (row?.[locale]) return row[locale]!;
  return fallbackName || id;
}

export function localizeModelRole(id: string, fallbackRole: string | undefined, locale: LocaleCode): string {
  const row = MODEL_ROLE_LOCALE[id];
  if (row?.[locale]) return row[locale]!;
  return fallbackRole || "";
}

export function localizeStemLabel(stem: string, t: (k: MessageKey) => string): string {
  const key = `stem.${stem}` as MessageKey;
  const val = t(key);
  if (val && val !== key && `stem.${stem}` in zhCN) return val;
  return stem;
}

export function localizeInstrumentLabel(instId: string, fallbackLabel: string, locale: LocaleCode): string {
  const row = INSTRUMENT_LOCALE[instId];
  if (row?.[locale]) return row[locale]!;
  return fallbackLabel;
}

export function localizeCacheCategoryLabel(catKey: string, fallbackLabel: string, locale: LocaleCode): string {
  const row = CACHE_CATEGORY_LOCALE[catKey];
  if (row?.[locale]) return row[locale]!;
  return fallbackLabel;
}

export function localizeTierLabel(tier: string | undefined, t: (k: MessageKey) => string): string {
  if (!tier) return "";
  const map: Record<string, MessageKey> = {
    S: "tier.S",
    "A+": "tier.A+",
    A: "tier.A",
    B: "tier.B",
    C: "tier.C",
  };
  const key = map[tier];
  return key ? t(key) : tier;
}

interface I18nContextValue {
  locale: LocaleCode;
  setLocale: (next: LocaleCode) => Promise<void>;
  syncLocaleFromBackend: (lang?: string | null) => void;
  t: (key: MessageKey, params?: Record<string, string | number>) => string;
}

const I18nContext = createContext<I18nContextValue>({
  locale: "zh-CN",
  setLocale: async () => {},
  syncLocaleFromBackend: () => {},
  t: (key, params) => formatTemplate(zhCN[key], params),
});

export function I18nProvider({ children }: { children: React.ReactNode }) {
  const [locale, setLocaleState] = useState<LocaleCode>(detectInitialLocale);

  // Sync <html lang>
  useEffect(() => {
    const opt = LOCALE_OPTIONS.find((o) => o.code === locale) ?? LOCALE_OPTIONS[0];
    document.documentElement.lang = opt.htmlLang;
    try {
      window.localStorage.setItem(STORAGE_KEY, locale);
    } catch {
      // ignore
    }
  }, [locale]);

  // Pull persisted backend language once connected
  useEffect(() => {
    let cancelled = false;
    omipClient
      .getSettings()
      .then((s) => {
        if (!cancelled && s.language) {
          setLocaleState(normalizeLocale(s.language));
        }
      })
      .catch(() => {
        // backend may still be booting; Retry/Workspace will sync later
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const syncLocaleFromBackend = useCallback((lang?: string | null) => {
    if (!lang) return;
    setLocaleState(normalizeLocale(lang));
  }, []);

  const setLocale = useCallback(async (next: LocaleCode) => {
    const normalized = normalizeLocale(next);
    setLocaleState(normalized);
    try {
      await omipClient.saveSettings({ language: normalized });
    } catch {
      // keep local switch responsive even if backend is temporarily busy
    }
  }, []);

  const t = useCallback(
    (key: MessageKey, params?: Record<string, string | number>) => {
      const dict = DICTIONARIES[locale] ?? zhCN;
      const raw = dict[key] ?? zhCN[key] ?? key;
      return formatTemplate(raw, params);
    },
    [locale]
  );

  const value = useMemo(
    () => ({ locale, setLocale, syncLocaleFromBackend, t }),
    [locale, setLocale, syncLocaleFromBackend, t]
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nContextValue {
  return useContext(I18nContext);
}
