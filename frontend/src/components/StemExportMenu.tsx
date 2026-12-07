// 共享分轨多格式导出弹出菜单：WAV / FLAC / MP3 / M4A / OGG（Portal 顶层渲染，防滚动裁剪与透明穿透）
import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Download } from "lucide-react";
import { useI18n } from "../i18n";

export type StemExportExt = "wav" | "flac" | "mp3" | "m4a" | "ogg";

export interface StemFormatOption {
  ext: StemExportExt;
  label: string;
  badge: string;
}

export const STEM_EXPORT_FORMAT_OPTIONS: StemFormatOption[] = [
  { ext: "wav", label: "WAV 无损音频", badge: "无损 · 通用" },
  { ext: "flac", label: "FLAC 无损压缩", badge: "体积减半" },
  { ext: "mp3", label: "MP3 高品质", badge: "320 kbps" },
  { ext: "m4a", label: "M4A / AAC", badge: "Apple / 移动端" },
  { ext: "ogg", label: "OGG Vorbis", badge: "高压缩" },
];

export interface StemExportMenuProps {
  stemLabel: string;
  onSelectFormat: (ext: StemExportExt) => void;
  buttonText?: string;
  align?: "left" | "right";
  compact?: boolean;
}

export const StemExportMenu: React.FC<StemExportMenuProps> = ({
  stemLabel,
  onSelectFormat,
  buttonText,
  align = "right",
  compact = true,
}) => {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const updatePosition = useCallback(() => {
    const btn = buttonRef.current;
    if (!btn) return;
    const rect = btn.getBoundingClientRect();
    const menuW = menuRef.current?.offsetWidth || 188;
    const menuH = menuRef.current?.offsetHeight || 226;
    const gap = 6;
    const pad = 8;

    const spaceBelow = window.innerHeight - rect.bottom;
    const openBelow = spaceBelow >= menuH + gap || spaceBelow >= rect.top;
    let top = openBelow ? rect.bottom + gap : rect.top - menuH - gap;
    top = Math.max(pad, Math.min(window.innerHeight - menuH - pad, top));

    let left = align === "right" ? rect.right - menuW : rect.left;
    left = Math.max(pad, Math.min(window.innerWidth - menuW - pad, left));
    setCoords({ top, left });
  }, [align]);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
  }, [open, updatePosition]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        rootRef.current &&
        !rootRef.current.contains(target) &&
        menuRef.current &&
        !menuRef.current.contains(target)
      ) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    const onScrollOrResize = (e: Event) => {
      if (menuRef.current && e.target instanceof Node && menuRef.current.contains(e.target)) {
        return;
      }
      setOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", onScrollOrResize);
    window.addEventListener("scroll", onScrollOrResize, true);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", onScrollOrResize);
      window.removeEventListener("scroll", onScrollOrResize, true);
    };
  }, [open]);

  const formatOptions: StemFormatOption[] = [
    { ext: "wav", label: t("stem.wav"), badge: t("stem.wavBadge") },
    { ext: "flac", label: t("stem.flac"), badge: t("stem.flacBadge") },
    { ext: "mp3", label: t("stem.mp3"), badge: "320 kbps" },
    { ext: "m4a", label: t("stem.m4a"), badge: t("stem.m4aBadge") },
    { ext: "ogg", label: t("stem.ogg"), badge: t("stem.oggBadge") },
  ];

  return (
    <div ref={rootRef} className="relative inline-flex shrink-0">
      <button
        ref={buttonRef}
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={t("stem.menuAria", { stem: stemLabel })}
        title={t("stem.menuAria", { stem: stemLabel })}
        className={
          compact
            ? "h-6 w-6 rounded-[6px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary hover:border-line-strong hover:bg-active inline-flex items-center justify-center transition-all duration-150 active:scale-95"
            : "h-6 px-2 rounded-[6px] border border-line bg-surface hover:bg-elevated hover:border-line-strong text-[11px] text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 transition-all duration-150 active:scale-95"
        }
      >
        <Download className="w-3 h-3 shrink-0" />
        {buttonText ? <span>{buttonText}</span> : null}
      </button>

      {open &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            ref={menuRef}
            role="menu"
            style={{
              top: `${coords.top}px`,
              left: `${coords.left}px`,
              backgroundColor: "var(--color-surface-elevated)",
            }}
            className="ojo-pop-in fixed z-[9999] w-[198px] rounded-[9px] border border-line-strong bg-elevated p-1 shadow-dropdown"
          >
            <div className="px-2 py-1 text-[10px] font-medium text-ink-secondary border-b border-line mb-1 truncate">
              {t("stem.menuTitle", { stem: stemLabel })}
            </div>
            {formatOptions.map((opt) => (
              <button
                key={opt.ext}
                type="button"
                role="menuitem"
                onClick={(e) => {
                  e.stopPropagation();
                  setOpen(false);
                  onSelectFormat(opt.ext);
                }}
                className="w-full rounded-[6px] px-2 py-1.5 text-left flex items-center justify-between gap-2 text-[11px] text-ink-primary hover:bg-active transition-colors"
              >
                <span className="font-medium truncate">{opt.label}</span>
                <span className="text-[10px] font-mono text-ink-secondary shrink-0">
                  {opt.badge}
                </span>
              </button>
            ))}
          </div>,
          document.body
        )}
    </div>
  );
};
