import React, { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  Activity,
  Copy,
  Cpu,
  FolderCog,
  Globe,
  Layers,
  ListMusic,
  Minus,
  Square,
  X,
} from "lucide-react";
import { isTauriRuntime } from "../api/client";
import { BrandWordmark } from "./BrandWordmark";
import { SegmentedControl, Select, type SegmentedItem } from "./ui";
import { LOCALE_OPTIONS, useI18n, type LocaleCode } from "../i18n";
import type { SongSummary, SystemInfo } from "../types/api";

export type AppTab = "workspace" | "models" | "tasks" | "settings";

export interface TopBarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  systemInfo: SystemInfo | null;
  selectedSong?: SongSummary | null;
  wsConnected: boolean;
  runningTaskCount: number;
  updateAvailable: boolean;
}

function fmtShortDuration(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function formatHardwareModelOnly(
  systemInfo: SystemInfo | null,
  detectingLabel = "硬件检测中",
  cpuFallbackLabel = "CPU 推理"
): string {
  if (!systemInfo) return detectingLabel;
  if (systemInfo.gpu?.available && systemInfo.gpu.name) {
    return systemInfo.gpu.name
      .replace(/^NVIDIA\s+GeForce\s+/i, "")
      .replace(/^NVIDIA\s+/i, "")
      .replace(/^AMD\s+Radeon\s+/i, "Radeon ")
      .trim();
  }
  const cpu = (systemInfo.cpu_name || "").trim();
  if (cpu) {
    return cpu
      .replace(/\(R\)|\(TM\)|CPU\s*@.*$/gi, "")
      .replace(/\s+/g, " ")
      .trim();
  }
  return cpuFallbackLabel;
}

function isInteractiveTarget(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false;
  return Boolean(
    target.closest(
      'button, a, input, select, textarea, label, [role="button"], [role="tab"], [role="tablist"], [role="menuitem"], [role="switch"], [data-no-drag="true"]'
    )
  );
}

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onSelectTab,
  systemInfo,
  selectedSong = null,
  wsConnected,
  runningTaskCount,
  updateAvailable,
}) => {
  const [isMaximized, setIsMaximized] = useState(false);
  const lastHeaderDownRef = useRef<{ time: number; x: number; y: number } | null>(null);
  const inTauri = isTauriRuntime();
  const { locale, setLocale, t } = useI18n();

  useEffect(() => {
    if (!inTauri) return;
    let unlisten: (() => void) | null = null;
    try {
      const win = getCurrentWindow();
      void win.isMaximized().then(setIsMaximized).catch(() => {});
      void win
        .onResized(() => {
          void win.isMaximized().then(setIsMaximized).catch(() => {});
        })
        .then((fn) => {
          unlisten = fn;
        })
        .catch(() => {});
    } catch {
      // ignore outside Tauri window context
    }
    return () => {
      unlisten?.();
    };
  }, [inTauri]);

  const handleMinimize = () => {
    if (!inTauri) return;
    try {
      void getCurrentWindow().minimize();
    } catch {
      // ignore
    }
  };

  const handleToggleMaximize = () => {
    if (!inTauri) return;
    try {
      const win = getCurrentWindow();
      void win.toggleMaximize().then(() => win.isMaximized().then(setIsMaximized));
    } catch {
      // ignore
    }
  };

  const handleClose = () => {
    if (!inTauri) return;
    try {
      void getCurrentWindow().close();
    } catch {
      // ignore
    }
  };

  const handleHeaderMouseDown = (e: React.MouseEvent<HTMLElement>) => {
    if (!inTauri || e.button !== 0 || isInteractiveTarget(e.target)) return;
    const now = performance.now();
    const prev = lastHeaderDownRef.current;
    const isDoubleClick =
      e.detail === 2 ||
      (prev !== null &&
        now - prev.time <= 350 &&
        Math.abs(e.screenX - prev.x) <= 6 &&
        Math.abs(e.screenY - prev.y) <= 6);

    if (isDoubleClick) {
      lastHeaderDownRef.current = null;
      e.preventDefault();
      handleToggleMaximize();
      return;
    }

    lastHeaderDownRef.current = { time: now, x: e.screenX, y: e.screenY };
    e.preventDefault();
    void invoke("start_window_drag").catch(() => {});
  };

  const navItems: SegmentedItem<AppTab>[] = [
    { id: "workspace", label: t("nav.workspace"), icon: <ListMusic className="w-3.5 h-3.5" /> },
    { id: "models", label: t("nav.models"), icon: <Layers className="w-3.5 h-3.5" /> },
    {
      id: "tasks",
      label: t("nav.tasks"),
      icon: <Activity className="w-3.5 h-3.5" />,
      badge:
        runningTaskCount > 0 ? (
          <span className="ml-0.5 px-1.5 py-px rounded-full bg-primary/20 text-primary font-mono tabular-nums text-[10px] leading-tight">
            {runningTaskCount}
          </span>
        ) : undefined,
    },
    {
      id: "settings",
      label: t("nav.settings"),
      icon: <FolderCog className="w-3.5 h-3.5" />,
      badge: updateAvailable ? (
        <span
          className="ml-0.5 inline-block h-1.5 w-1.5 rounded-full bg-primary"
          title={t("nav.updateBadge")}
        />
      ) : undefined,
    },
  ];

  const hwModelName = formatHardwareModelOnly(
    systemInfo,
    t("nav.hwDetecting"),
    t("nav.cpuFallback")
  );

  return (
    <header
      onMouseDown={handleHeaderMouseDown}
      className="h-12 shrink-0 border-b border-line bg-surface pl-3 pr-0 flex items-center justify-between gap-2 select-none ojo-surface-luster cursor-default"
    >
      {/* 左侧原版矢量字标 + 60fps 滑移分段导航 */}
      <div className="flex items-center gap-3 shrink-0">
        <div
          className="flex items-center gap-2 pr-1 cursor-default"
          title={`omip v${systemInfo?.version ?? "1.0.1"}`}
        >
          <BrandWordmark compact />
          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded-[4px] border border-line bg-canvas text-ink-disabled pointer-events-none">
            v{systemInfo?.version ?? "1.0.1"}
          </span>
        </div>

        <div className="h-5 w-px bg-line" />

        <SegmentedControl
          value={activeTab}
          items={navItems}
          onChange={onSelectTab}
          ariaLabel={t("nav.mainAria")}
          size="xs"
        />
      </div>

      {/* 中部窗口拖动区 + 当前曲目状态胶囊 */}
      <div
        className="flex-1 h-full min-w-[60px] flex items-center justify-center px-2 cursor-default overflow-hidden"
        title={t("nav.dragTitle")}
      >
        {selectedSong ? (
          <div className="pointer-events-none max-w-full inline-flex items-center gap-2 rounded-full border border-line bg-canvas/90 px-3 py-0.5 text-[11px] text-ink-secondary">
            <span className="h-1.5 w-1.5 rounded-full bg-status-success shrink-0" />
            <span className="truncate max-w-[220px] font-medium text-ink-primary">
              {selectedSong.name}
            </span>
            <span className="font-mono tabular-nums text-ink-disabled shrink-0">
              {fmtShortDuration(selectedSong.duration)}
            </span>
          </div>
        ) : (
          <span className="pointer-events-none hidden xl:inline text-[11px] text-ink-disabled tracking-wide truncate">
            {t("nav.subtitle")}
          </span>
        )}
      </div>

      {/* 右侧语言切换 + 硬件型号 + 服务状态 + Windows 窗控三键 */}
      <div className="flex items-center h-full shrink-0">
        <div className="flex items-center gap-1.5 pr-2">
          <div
            className="flex items-center gap-1 text-[11px] text-ink-secondary shrink-0"
            title={t("nav.langLabel")}
          >
            <Globe className="w-3 h-3 text-primary shrink-0" />
            <Select
              size="xs"
              ariaLabel={t("nav.langLabel")}
              value={locale}
              options={LOCALE_OPTIONS.map((opt) => ({
                value: opt.code,
                label: opt.nativeLabel,
              }))}
              onChange={(v) => void setLocale(v as LocaleCode)}
              menuMinWidth={128}
              className="min-w-[84px]"
            />
          </div>

          <div
            className="hidden md:flex items-center gap-1.5 rounded-[6px] border border-line bg-canvas px-2 h-6 text-[11px] text-ink-primary tabular-nums max-w-[210px]"
            title={systemInfo?.gpu?.summary ?? hwModelName}
          >
            <Cpu className="w-3 h-3 text-primary shrink-0" />
            {systemInfo?.gpu?.backend && (
              <span className="px-1 rounded bg-surface border border-line text-[9px] font-mono uppercase text-primary shrink-0">
                {systemInfo.gpu.backend}
              </span>
            )}
            <span className="font-mono whitespace-nowrap truncate">{hwModelName}</span>
          </div>

          <div
            className="flex items-center gap-1.5 rounded-[6px] border border-line bg-canvas px-2 h-6 text-[11px] text-ink-secondary shrink-0"
            title={wsConnected ? t("nav.onlineTip") : t("nav.reconnectingTip")}
          >
            <span
              className={[
                "h-1.5 w-1.5 rounded-full transition-colors",
                wsConnected ? "bg-status-success" : "bg-status-warning",
              ].join(" ")}
            />
            <span className="hidden sm:inline whitespace-nowrap">
              {wsConnected ? t("nav.online") : t("nav.reconnecting")}
            </span>
          </div>
        </div>

        {inTauri && (
          <>
            <div className="h-5 w-px bg-line" />
            <div className="flex items-center h-full">
              <button
                type="button"
                onClick={handleMinimize}
                aria-label={t("nav.minimize")}
                title={t("nav.minimize")}
                className="h-full w-10 inline-flex items-center justify-center text-ink-secondary hover:text-ink-primary hover:bg-elevated transition-colors focus-visible:outline-none"
              >
                <Minus className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={handleToggleMaximize}
                aria-label={isMaximized ? t("nav.restore") : t("nav.maximize")}
                title={isMaximized ? t("nav.restore") : t("nav.maximize")}
                className="h-full w-10 inline-flex items-center justify-center text-ink-secondary hover:text-ink-primary hover:bg-elevated transition-colors focus-visible:outline-none"
              >
                {isMaximized ? <Copy className="w-3 h-3" /> : <Square className="w-3 h-3" />}
              </button>
              <button
                type="button"
                onClick={handleClose}
                aria-label={t("nav.close")}
                title={t("nav.closeTrayTip")}
                className="h-full w-10 inline-flex items-center justify-center text-ink-secondary hover:text-white hover:bg-status-error transition-colors focus-visible:outline-none"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </>
        )}
      </div>
    </header>
  );
};
