import { getModelReadinessInfo } from "../constants/modelColors";
import { localizeModelTitle, type LocaleCode } from "../i18n";
import type { ModelInfo, MuScriptorGgufStatus, MuScriptorStatus } from "../types/api";

export interface RepairCandidate {
  engineKey: string;
  label: string;
  ready: boolean;
  reason: string;
  focusModelKey?: string;
}

export interface RepairAdvisorResult {
  theoreticalBest: RepairCandidate;
  localBest: RepairCandidate;
  /** 若理论最优已在本地就绪（或两者完全相同），则只展示 1 个「理论最优」按钮 */
  showBoth: boolean;
  defaultEngine: string;
}

const COMPLEMENTARY_PRIORITY: Record<string, string[]> = {
  transkun: ["ensemble_pro", "aria_amt", "bytedance_hr", "muscriptor_gguf", "muscriptor_medium"],
  aria_amt: ["ensemble_pro", "transkun", "bytedance_hr", "muscriptor_gguf"],
  bytedance_hr: ["ensemble_pro", "transkun", "aria_amt", "muscriptor_gguf"],
  muscriptor_medium: ["ensemble_pro", "transkun", "aria_amt", "bytedance_hr"],
  muscriptor_large: ["ensemble_pro", "transkun", "aria_amt", "bytedance_hr"],
  muscriptor_gguf: ["ensemble_pro", "transkun", "aria_amt", "bytedance_hr"],
  ensemble_pro: ["muscriptor_gguf", "muscriptor_large", "aria_amt", "transkun", "bytedance_hr"],
  ensemble_ultra: ["aria_amt", "transkun", "bytedance_hr"],
};

const DEFAULT_PRIORITY = ["ensemble_pro", "transkun", "aria_amt", "bytedance_hr", "muscriptor_gguf"];

const ENGINE_BASE_NAMES: Record<string, string> = {
  ensemble_ultra: "Ensemble Ultra",
  ensemble_pro: "Ensemble Pro",
  transkun: "Transkun 2.0",
  aria_amt: "Aria-AMT",
  bytedance_hr: "ByteDance High-Res",
  muscriptor_medium: "MuScriptor Medium",
  muscriptor_large: "MuScriptor Large (1.4B)",
  muscriptor_gguf: "MuScriptor GGUF",
};

function candidateReason(key: string, origEngine: string, locale: LocaleCode): string {
  const isEn = locale === "en";
  if (key === "ensemble_pro") {
    return isEn
      ? "3-engine consensus reduces single-model miss/ghost errors"
      : "三模型共识投票，比单模型更稳地补漏音、消鬼音";
  }
  if (key.startsWith("muscriptor")) {
    return isEn
      ? "Conditioned generative decoder handles dense mixes differently"
      : "大模型语境理解，和纯声学帧模型高度互补";
  }
  if (key === "aria_amt") {
    return isEn
      ? "Autoregressive decoder captures soft decay & reverberant passages"
      : "自回归长时记忆，擅抓弱音、混响与连奏";
  }
  if (key === "transkun") {
    return isEn
      ? "Crisp onset detection complements " + (origEngine || "current model")
      : "起音切分干脆，适合修正模糊连音与节奏";
  }
  return isEn ? "Strong chord & pedal frame stability" : "和弦框与延音结构稳健，适合交叉补漏";
}

export function recommendRepairModels(args: {
  currentEngine?: string | null;
  models?: ModelInfo[];
  muscriptorStatus?: MuScriptorStatus | null;
  ggufStatus?: MuScriptorGgufStatus | null;
  hardwareTier?: string;
  vulkanAvailable?: boolean;
  locale?: LocaleCode;
}): RepairAdvisorResult {
  const {
    currentEngine,
    models,
    muscriptorStatus,
    ggufStatus,
    hardwareTier = "cpu",
    vulkanAvailable = false,
    locale = "zh-CN",
  } = args;

  const orig = (currentEngine || "").trim();
  const baseOrder = COMPLEMENTARY_PRIORITY[orig] ?? DEFAULT_PRIORITY;
  const order = baseOrder.filter((k) => k !== orig);
  if (order.length === 0) order.push("transkun");

  const theoKey = order[0];
  const theoReady = getModelReadinessInfo("trans", theoKey, models, muscriptorStatus, ggufStatus, locale);
  const theoreticalBest: RepairCandidate = {
    engineKey: theoKey,
    label: localizeModelTitle(theoKey, ENGINE_BASE_NAMES[theoKey] ?? theoKey, locale),
    ready: theoReady.ready,
    reason: candidateReason(theoKey, orig, locale),
    focusModelKey: theoReady.focusModelKey,
  };

  const readyCandidates = order.filter(
    (k) => getModelReadinessInfo("trans", k, models, muscriptorStatus, ggufStatus, locale).ready
  );
  let localKey = readyCandidates[0] ?? theoKey;
  if ((hardwareTier === "cpu" || !hardwareTier) && readyCandidates.length > 0) {
    if (vulkanAvailable && readyCandidates.includes("muscriptor_gguf")) {
      localKey = "muscriptor_gguf";
    } else if (readyCandidates.includes("transkun")) {
      localKey = "transkun";
    }
  }
  const localReadyInfo = getModelReadinessInfo("trans", localKey, models, muscriptorStatus, ggufStatus, locale);
  const localBest: RepairCandidate = {
    engineKey: localKey,
    label: localizeModelTitle(localKey, ENGINE_BASE_NAMES[localKey] ?? localKey, locale),
    ready: localReadyInfo.ready,
    reason: candidateReason(localKey, orig, locale),
    focusModelKey: localReadyInfo.focusModelKey,
  };

  const showBoth = !theoreticalBest.ready && theoreticalBest.engineKey !== localBest.engineKey;
  const defaultEngine = theoreticalBest.ready
    ? theoreticalBest.engineKey
    : localBest.ready
      ? localBest.engineKey
      : theoreticalBest.engineKey;

  return {
    theoreticalBest,
    localBest,
    showBoth,
    defaultEngine,
  };
}
