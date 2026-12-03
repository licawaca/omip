// 统一 5 级模型颜色等级体系：全站所有页面用相同颜色标识相同模型等级
import type { ModelInfo, MuScriptorStatus } from "../types/api";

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

export const MODEL_TIER_LIST: ModelTierMeta[] = [
  MODEL_TIER_META.S,
  MODEL_TIER_META["A+"],
  MODEL_TIER_META.A,
  MODEL_TIER_META.B,
  MODEL_TIER_META.C,
];

export const MODEL_TIER_MAP: Record<string, ModelTierKey> = {
  // 分轨模型
  bs_roformer_6s: "S",
  bs_roformer_4s: "A+",
  demucs_ft: "B",
  demucs: "C",
  // 音频转 MIDI 模型
  ensemble_pro: "S",
  muscriptor_medium: "S",
  transkun: "A",
  aria_amt: "A+",
  bytedance_hr: "B",
};

export function getModelTier(key: string): ModelTierMeta {
  const tierKey = MODEL_TIER_MAP[key] ?? "B";
  return MODEL_TIER_META[tierKey];
}

export function getModelTierRank(key: string): number {
  return getModelTier(key).rank;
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
}

/** 根据后端模型中心状态判定工作台选定模型是否已可运行，并返回统一提示文案。 */
export function getModelReadinessInfo(
  kind: "sep" | "trans",
  key: string,
  models?: ModelInfo[],
  muscriptorStatus?: MuScriptorStatus | null
): ModelReadinessInfo {
  if (!models || models.length === 0) {
    return { ready: true };
  }
  const byKey = new Map(models.map((m) => [m.key, m]));

  if (kind === "trans" && key === "ensemble_pro") {
    const memberReady = ["transkun", "aria_amt", "bytedance_hr"].filter(
      (k) => byKey.get(k)?.ready
    ).length;
    if (memberReady < 2) {
      return {
        ready: false,
        statusTag: "待补成员",
        actionMessage:
          "Ensemble Pro 需要至少 2 个底层单模型（Transkun / Aria-AMT / ByteDance High-Res），请先前往「模型中心」下载。",
      };
    }
    return { ready: true };
  }

  const info = byKey.get(key);
  if (!info) {
    return { ready: true };
  }

  if (key === "muscriptor_medium") {
    if (!info.ready) {
      if (muscriptorStatus?.has_token) {
        return {
          ready: false,
          statusTag: "未下载",
          actionMessage:
            "MuScriptor Medium 模型权重尚未下载（约 1.2 GB），请先前往「模型中心」点击下载。",
        };
      }
      return {
        ready: false,
        statusTag: "需密钥",
        actionMessage:
          "MuScriptor Medium 尚未配置 HF 密钥并下载模型，请先前往「模型中心」完成 4 步配置密钥并下载。",
      };
    }
    if (info.package_installed === false || muscriptorStatus?.package_installed === false) {
      return {
        ready: false,
        statusTag: "缺运行包",
        actionMessage:
          "MuScriptor Medium 模型权重已就绪，但缺少 muscriptor 运行包，请前往「模型中心」点击「补装运行组件」。",
      };
    }
    return { ready: true };
  }

  if (!info.ready) {
    return {
      ready: false,
      statusTag: "未下载",
      actionMessage: `所选模型尚未下载，请先前往「模型中心」下载后再开始。`,
    };
  }
  return { ready: true };
}
