import React, { useState } from "react";
import { ChevronDown, Info } from "lucide-react";
import { getModelTierList } from "../constants/modelColors";
import { useI18n } from "../i18n";

export interface ModelTierLegendProps {
  variant?: "compact" | "bar" | "collapsible";
}

export const ModelTierLegend: React.FC<ModelTierLegendProps> = ({ variant = "compact" }) => {
  const [expanded, setExpanded] = useState(false);
  const { locale, t } = useI18n();
  const tierList = getModelTierList(locale);

  if (variant === "compact") {
    return (
      <div className="px-2 py-1.5 border-t border-line/70 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[10px] text-ink-secondary">
        <span className="text-ink-disabled">{t("legend.label")}：</span>
        {tierList.map((tierItem) => (
          <span
            key={tierItem.tier}
            title={`${tierItem.badge}：${tierItem.meaning}`}
            className="inline-flex items-center gap-1 cursor-help"
          >
            <span
              className="h-2 w-2 rounded-full shrink-0"
              style={{ backgroundColor: tierItem.color }}
            />
            <span style={{ color: tierItem.color }} className="font-medium">
              {tierItem.shortLabel}
            </span>
          </span>
        ))}
      </div>
    );
  }

  if (variant === "bar") {
    return (
      <div className="rounded-[9px] border border-line bg-surface px-4 py-2.5 space-y-2">
        <div className="flex flex-wrap items-center gap-1.5 text-[12px] font-medium text-ink-primary">
          <Info className="w-3.5 h-3.5 text-primary shrink-0" />
          <span>{t("legend.barTitle")}</span>
          <span className="text-[11px] font-normal text-ink-disabled">
            {t("legend.barDesc")}
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2">
          {tierList.map((tierItem) => (
            <div
              key={tierItem.tier}
              className="rounded-[7px] border border-line/80 bg-canvas/70 px-2.5 py-1.5 flex items-start gap-2"
            >
              <span
                className="mt-1 h-2.5 w-2.5 rounded-full shrink-0"
                style={{ backgroundColor: tierItem.color }}
              />
              <div className="min-w-0 space-y-0.5">
                <span
                  className="inline-flex items-center rounded px-1.5 py-px text-[10px] font-semibold leading-tight"
                  style={{
                    color: tierItem.color,
                    backgroundColor: tierItem.bg,
                    border: `1px solid ${tierItem.border}`,
                  }}
                >
                  {tierItem.badge}
                </span>
                <p className="text-[11px] text-ink-secondary leading-snug">{tierItem.meaning}</p>
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  }

  // collapsible（左侧窄栏专用：平时一行迷你色点，点击展开完整说明）
  return (
    <div className="rounded-[7px] border border-line/70 bg-canvas/55 px-2 py-1 text-[10px]">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="w-full flex items-center justify-between gap-1.5 text-ink-secondary hover:text-ink-primary transition-colors cursor-pointer"
      >
        <span className="flex items-center gap-1.5 min-w-0">
          <span className="text-ink-disabled shrink-0 truncate">{t("legend.label")}</span>
          <span className="flex items-center gap-1.5">
            {tierList.map((tierItem) => (
              <span
                key={tierItem.tier}
                title={`${tierItem.badge}：${tierItem.meaning}`}
                className="inline-flex items-center gap-0.5 font-medium"
                style={{ color: tierItem.color }}
              >
                <span
                  className="h-1.5 w-1.5 rounded-full shrink-0"
                  style={{ backgroundColor: tierItem.color }}
                />
                {tierItem.tier}
              </span>
            ))}
          </span>
        </span>
        <ChevronDown
          className={[
            "w-3 h-3 text-ink-disabled shrink-0 transition-transform duration-150",
            expanded ? "rotate-180 text-ink-primary" : "",
          ].join(" ")}
        />
      </button>
      {expanded && (
        <div className="mt-1.5 pt-1.5 border-t border-line/60 space-y-1">
          {tierList.map((tierItem) => (
            <div key={tierItem.tier} className="flex items-start gap-1.5 leading-snug">
              <span
                className="mt-1 h-2 w-2 rounded-full shrink-0"
                style={{ backgroundColor: tierItem.color }}
              />
              <span className="font-semibold shrink-0" style={{ color: tierItem.color }}>
                {tierItem.badge}:
              </span>
              <span className="text-ink-secondary">{tierItem.meaning}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
