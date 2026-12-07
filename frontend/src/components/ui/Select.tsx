// Custom OJO Design accessible Select dropdown (Portal + fixed positioning, replaces native browser <select>).
import React, { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check, ChevronDown } from "lucide-react";

export interface SelectOption {
  value: string;
  label: string;
  shortLabel?: string;
  hint?: string;
  dotColor?: string;
  badge?: string;
  shortBadge?: string;
  statusBadge?: string;
  badgeColor?: string;
  badgeBg?: string;
  badgeBorder?: string;
  disabled?: boolean;
}

export interface SelectProps {
  value: string;
  options: SelectOption[];
  onChange: (value: string) => void;
  placeholder?: string;
  emptyText?: string;
  ariaLabel?: string;
  size?: "xs" | "sm" | "md";
  disabled?: boolean;
  className?: string;
  menuMinWidth?: number;
  footer?: React.ReactNode;
}

export const Select: React.FC<SelectProps> = ({
  value,
  options,
  onChange,
  placeholder = "...",
  emptyText = "—",
  ariaLabel,
  size = "sm",
  disabled = false,
  className = "",
  menuMinWidth,
  footer,
}) => {
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number; minWidth: number }>({
    top: 0,
    left: 0,
    minWidth: 160,
  });
  const rootRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const listboxId = useId();

  const current = useMemo(
    () => options.find((o) => o.value === value) ?? null,
    [options, value]
  );

  const updatePosition = useCallback(() => {
    const trigger = rootRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const minW = Math.max(rect.width, menuMinWidth ?? 0);
    const estW = Math.min(380, Math.max(minW, menuRef.current?.offsetWidth ?? minW));
    const menuH = Math.min(320, menuRef.current?.offsetHeight || Math.min(320, Math.max(72, options.length * 42 + 16)));
    const gap = 6;
    const pad = 8;

    const spaceBelow = window.innerHeight - rect.bottom;
    const openBelow = spaceBelow >= Math.min(menuH, 220) + gap || spaceBelow >= rect.top;
    let top = openBelow ? rect.bottom + gap : rect.top - menuH - gap;
    top = Math.max(pad, Math.min(window.innerHeight - menuH - pad, top));

    let left = rect.left;
    if (left + estW > window.innerWidth - pad) {
      left = Math.max(pad, window.innerWidth - estW - pad);
    }
    setCoords({ top, left, minWidth: minW });
  }, [menuMinWidth, options.length]);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
  }, [open, updatePosition]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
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
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
      }
    };
    const onScrollOrResize = (e: Event) => {
      if (menuRef.current && e.target instanceof Node && menuRef.current.contains(e.target)) {
        return;
      }
      setOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", onScrollOrResize);
    window.addEventListener("scroll", onScrollOrResize, true);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onScrollOrResize);
      window.removeEventListener("scroll", onScrollOrResize, true);
    };
  }, [open]);

  const handleToggle = () => {
    if (disabled) return;
    setOpen((prev) => !prev);
  };

  return (
    <div ref={rootRef} className={`relative inline-block ${className}`}>
      <button
        type="button"
        disabled={disabled}
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listboxId : undefined}
        onClick={handleToggle}
        className={[
          "w-full inline-flex items-center justify-between gap-2 border border-line bg-canvas text-ink-primary",
          "transition-all duration-150 ease-spring hover:border-line-strong hover:bg-elevated/60",
          "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary",
          "disabled:opacity-50 disabled:cursor-not-allowed",
          size === "xs"
            ? "h-5 px-1.5 text-[10px] rounded-[5px] gap-1"
            : size === "sm"
              ? "h-7 px-2.5 text-[12px] rounded-[7px]"
              : "h-9 px-3 text-[13px] rounded-[7px]",
        ].join(" ")}
      >
        <span className="flex items-center gap-1.5 min-w-0">
          {current?.dotColor ? (
            <span
              className="h-2 w-2 rounded-full shrink-0"
              style={{ backgroundColor: current.dotColor }}
            />
          ) : null}
          <span className="truncate font-medium">
            {current?.shortLabel ?? current?.label ?? placeholder}
          </span>
          {(current?.shortBadge ?? current?.badge) ? (
            <span
              className="rounded px-1 py-px text-[10px] font-semibold leading-none shrink-0"
              style={{
                color: current?.badgeColor ?? "var(--color-primary)",
                backgroundColor: current?.badgeBg ?? "rgba(91, 157, 255, 0.14)",
                border: `1px solid ${current?.badgeBorder ?? "rgba(91, 157, 255, 0.35)"}`,
              }}
            >
              {current?.shortBadge ?? current?.badge}
            </span>
          ) : null}
          {current?.statusBadge ? (
            <span
              title={current.statusBadge}
              className="rounded px-1 py-px text-[9px] font-medium leading-none shrink-0 text-status-warning bg-status-warning/10 border border-status-warning/40"
            >
              {current.statusBadge === "缺前置权重" ? "缺权重" : current.statusBadge}
            </span>
          ) : null}
        </span>
        <ChevronDown
          className={[
            size === "xs" ? "w-3 h-3" : "w-3.5 h-3.5",
            "text-ink-secondary shrink-0 transition-transform duration-200 ease-spring",
            open ? "rotate-180 text-ink-primary" : "",
          ].join(" ")}
        />
      </button>

      {open &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            ref={menuRef}
            id={listboxId}
            role="listbox"
            aria-label={ariaLabel}
            style={{
              top: `${coords.top}px`,
              left: `${coords.left}px`,
              minWidth: `${coords.minWidth}px`,
              backgroundColor: "var(--color-surface-elevated)",
            }}
            className="ojo-dropdown-enter fixed z-[9999] w-max max-w-[380px] max-h-80 overflow-y-auto rounded-[10px] border border-line-strong bg-elevated p-1 shadow-dropdown"
          >
            {options.length === 0 ? (
              <div className="px-2.5 py-2 text-[12px] text-ink-disabled">{emptyText}</div>
            ) : (
              options.map((opt) => {
                const selected = opt.value === value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    disabled={opt.disabled}
                    onClick={() => {
                      if (opt.disabled) return;
                      onChange(opt.value);
                      setOpen(false);
                    }}
                    className={[
                      "w-full text-left rounded-[7px] px-2.5 py-1.5 flex items-center justify-between gap-2.5 transition-colors duration-100",
                      selected
                        ? "bg-primary/12 text-ink-primary"
                        : "text-ink-secondary hover:bg-active hover:text-ink-primary",
                      opt.disabled ? "opacity-45 cursor-not-allowed" : "cursor-pointer",
                    ].join(" ")}
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      {opt.dotColor ? (
                        <span
                          className="h-2 w-2 rounded-full shrink-0"
                          style={{ backgroundColor: opt.dotColor }}
                        />
                      ) : null}
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="text-[12px] font-medium text-ink-primary truncate">
                            {opt.label}
                          </span>
                          {opt.badge ? (
                            <span
                              className="rounded px-1.5 py-px text-[10px] font-semibold leading-tight shrink-0"
                              style={{
                                color: opt.badgeColor ?? "var(--color-primary)",
                                backgroundColor: opt.badgeBg ?? "rgba(91, 157, 255, 0.14)",
                                border: `1px solid ${opt.badgeBorder ?? "rgba(91, 157, 255, 0.35)"}`,
                              }}
                            >
                              {opt.badge}
                            </span>
                          ) : null}
                          {opt.statusBadge ? (
                            <span className="rounded px-1.5 py-px text-[10px] font-medium leading-tight shrink-0 text-status-warning bg-status-warning/10 border border-status-warning/40">
                              {opt.statusBadge}
                            </span>
                          ) : null}
                        </div>
                        {opt.hint ? (
                          <div className="text-[11px] text-ink-disabled truncate">{opt.hint}</div>
                        ) : null}
                      </div>
                    </div>
                    {selected ? (
                      <Check className="w-3.5 h-3.5 text-primary shrink-0" />
                    ) : null}
                  </button>
                );
              })
            )}
            {footer ? <div className="mt-1">{footer}</div> : null}
          </div>,
          document.body
        )}
    </div>
  );
};
