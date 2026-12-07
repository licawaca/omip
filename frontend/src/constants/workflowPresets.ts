import type {
  ModelInfo,
  MuScriptorGgufStatus,
  MuScriptorStatus,
} from "../types/api";
import type { WorkflowMode } from "../components/SongQueueSidebar";

export interface WorkflowPreset {
  id:
    | "solo_piano_max"
    | "pop_anime_piano"
    | "dense_mix_piano"
    | "multi_instrument"
    | "live_reverb"
    | "low_spec_fast";
  title: string;
  badge: string;
  dotColor: string;
  subtitle: string;
  workflowMode: WorkflowMode;
  sepModelKey: string;
  dereverb: boolean;
  transcribeEngine: string;
  fallbackEngine?: string;
  instrumentMode?: "piano" | "auto";
  ggufVariant?: "small" | "medium" | "large";
  /** 用于一键补齐缺失模型；含两阶段/融合子模型真实下载 key */
  requiredModels: string[];
  /** 若偏好带 GGUF / 原生 MuScriptor，缺席时引导补齐的默认免密钥权重 */
  optionalBestModels?: string[];
  recommendedVram: string;
}

export const WORKFLOW_PRESETS: WorkflowPreset[] = [
  {
    id: "solo_piano_max",
    title: "纯钢琴独奏 · 最高精度",
    badge: "S 旗舰",
    dotColor: "#f5c451",
    subtitle: "跳过分轨直接以原曲高动态 float32 转写，守住古典与独奏极弱音和踏板细节",
    workflowMode: "direct_orig",
    sepModelKey: "bs_roformer_hyperace_2stage",
    dereverb: false,
    transcribeEngine: "ensemble_ultra",
    fallbackEngine: "ensemble_pro",
    instrumentMode: "piano",
    requiredModels: ["transkun", "aria_amt", "bytedance_hr"],
    optionalBestModels: ["muscriptor_gguf_medium"],
    recommendedVram: "4G+",
  },
  {
    id: "pop_anime_piano",
    title: "流行 / 动漫混音扒钢琴",
    badge: "日常主力",
    dotColor: "#5b9dff",
    subtitle: "HyperACE 两阶段超净 6 轨析出干琴音色，再经三模型极精共识融合消除鬼音",
    workflowMode: "stem_first",
    sepModelKey: "bs_roformer_hyperace_2stage",
    dereverb: false,
    transcribeEngine: "ensemble_pro",
    instrumentMode: "piano",
    requiredModels: [
      "bs_roformer_hyperace",
      "bs_roformer_6s",
      "transkun",
      "aria_amt",
      "bytedance_hr",
    ],
    recommendedVram: "6G+",
  },
  {
    id: "dense_mix_piano",
    title: "难啃厚混音 / 人声重压",
    badge: "强抗串音",
    dotColor: "#a78bfa",
    subtitle: "启用 Resurrection 伴奏专精一阶段深剥人声与厚和声，保留更多清晰钢琴击键瞬态",
    workflowMode: "stem_first",
    sepModelKey: "bs_roformer_resurrection_2stage",
    dereverb: false,
    transcribeEngine: "ensemble_pro",
    instrumentMode: "piano",
    requiredModels: [
      "bs_roformer_resurrection",
      "bs_roformer_6s",
      "transkun",
      "aria_amt",
      "bytedance_hr",
    ],
    recommendedVram: "6G+",
  },
  {
    id: "multi_instrument",
    title: "多乐器歌曲 → 直转钢琴谱",
    badge: "整曲压钢琴",
    dotColor: "#fb923c",
    subtitle: "不拆轨直接把整首歌主旋律与各乐器伴奏合编为单轨钢琴 MIDI，兼顾人声与伴奏织体",
    workflowMode: "direct_orig",
    sepModelKey: "bs_roformer_hyperace_2stage",
    dereverb: false,
    transcribeEngine: "ensemble_pro",
    fallbackEngine: "transkun",
    instrumentMode: "piano",
    requiredModels: ["transkun", "aria_amt", "bytedance_hr"],
    recommendedVram: "4G+",
  },
  {
    id: "live_reverb",
    title: "Live 现场 / 大混响实录",
    badge: "去混响开",
    dotColor: "#2dd4bf",
    subtitle: "分轨前自动开启 Mel-Band RoFormer 物理级收干混响，解决演奏大厅音符粘连",
    workflowMode: "stem_first",
    sepModelKey: "bs_roformer_hyperace_2stage",
    dereverb: true,
    transcribeEngine: "ensemble_pro",
    instrumentMode: "piano",
    requiredModels: [
      "dereverb_mel_band_roformer",
      "bs_roformer_hyperace",
      "bs_roformer_6s",
      "transkun",
      "aria_amt",
    ],
    recommendedVram: "6G+",
  },
  {
    id: "low_spec_fast",
    title: "轻量低配 / 极速预览",
    badge: "CPU 友好",
    dotColor: "#94a3b8",
    subtitle: "体积最小、显存压力最低的 Demucs + Transkun 组合，老机器也可顺畅预览全曲",
    workflowMode: "stem_first",
    sepModelKey: "demucs",
    dereverb: false,
    transcribeEngine: "transkun",
    instrumentMode: "piano",
    requiredModels: ["demucs", "transkun"],
    recommendedVram: "CPU",
  },
];

export interface PresetEvaluation {
  readyCount: number;
  totalCount: number;
  missingModels: string[];
  allReady: boolean;
  resolvedEngine: string;
}

export function evaluateWorkflowPreset(
  preset: WorkflowPreset,
  models: ModelInfo[],
  muscriptorStatus?: MuScriptorStatus | null,
  ggufStatus?: MuScriptorGgufStatus | null
): PresetEvaluation {
  const byKey = new Map(models.map((m) => [m.key, m]));
  const isModelReady = (key: string): boolean => {
    if (key.startsWith("muscriptor_gguf_")) {
      return Boolean(ggufStatus?.binary_found) && Boolean(byKey.get(key)?.ready);
    }
    if (key === "muscriptor_medium" || key === "muscriptor_large") {
      const m = byKey.get(key);
      return (
        Boolean(m?.ready) &&
        m?.package_installed !== false &&
        muscriptorStatus?.package_installed !== false
      );
    }
    return Boolean(byKey.get(key)?.ready);
  };

  const missingModels = preset.requiredModels.filter((k) => !isModelReady(k));
  const readyCount = preset.requiredModels.length - missingModels.length;

  let resolvedEngine = preset.transcribeEngine;
  if (preset.id === "solo_piano_max") {
    const msNativeOk =
      Boolean(isModelReady("muscriptor_large") || isModelReady("muscriptor_medium"));
    const msGgufOk = Boolean(
      isModelReady("muscriptor_gguf_large") || isModelReady("muscriptor_gguf_medium")
    );
    if (!msNativeOk && !msGgufOk) {
      resolvedEngine = preset.fallbackEngine ?? "ensemble_pro";
    }
  } else if (preset.id === "multi_instrument") {
    const ensOk =
      isModelReady("transkun") && isModelReady("aria_amt") && isModelReady("bytedance_hr");
    if (!ensOk) {
      resolvedEngine = preset.fallbackEngine ?? "transkun";
    }
  }

  return {
    readyCount,
    totalCount: preset.requiredModels.length,
    missingModels,
    allReady: missingModels.length === 0,
    resolvedEngine,
  };
}
