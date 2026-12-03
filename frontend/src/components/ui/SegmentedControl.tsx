// OJO Design spring-animated SegmentedControl with measured gliding indicator.
import React, { useLayoutEffect, useRef, useState } from "react";

export interface SegmentedItem<T extends string> {
  id: T;
  label: string;
  icon?: React.ReactNode;
  dotColor?: string;
  badge?: React.ReactNode;
}

export interface SegmentedControlProps<T extends string> {
  value: T;
  items: SegmentedItem<T>[];
  onChange: (value: T) => void;
  ariaLabel?: string;
  size?: "xs" | "sm";
  className?: string;
}

export function SegmentedControl<T extends string>({
  value,
  items,
  onChange,
  ariaLabel,
  size = "sm",
  className = "",
}: SegmentedControlProps<T>): React.ReactElement {
  const containerRef = useRef<HTMLDivElement>(null);
  const itemRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [pill, setPill] = useState<{ left: number; width: number; ready: boolean }>({
    left: 0,
    width: 0,
    ready: false,
  });

  const measure = () => {
    const activeEl = itemRefs.current[value];
    if (!activeEl) return;
    setPill({
      left: activeEl.offsetLeft,
      width: activeEl.offsetWidth,
      ready: true,
    });
  };

  useLayoutEffect(() => {
    measure();
    const container = containerRef.current;
    if (!container) return;
    const ro = new ResizeObserver(measure);
    ro.observe(container);
    Object.values(itemRefs.current).forEach((el) => {
      if (el) ro.observe(el);
    });
    return () => ro.disconnect();
  }, [value, items]);

  return (
    <div
      ref={containerRef}
      role="tablist"
      aria-label={ariaLabel}
      className={[
        "relative inline-flex items-center rounded-[8px] border border-line bg-canvas p-[3px] select-none",
        className,
      ].join(" ")}
    >
      {pill.ready && (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-[3px] bottom-[3px] left-0 rounded-[6px] bg-elevated border border-line-strong/80 shadow-control transition-all duration-200 ease-spring"
          style={{
            width: `${pill.width}px`,
            transform: `translateX(${pill.left}px)`,
          }}
        />
      )}

      {items.map((item) => {
        const active = item.id === value;
        return (
          <button
            key={item.id}
            ref={(el) => {
              itemRefs.current[item.id] = el;
            }}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(item.id)}
            className={[
              "relative z-10 inline-flex items-center gap-1.5 rounded-[6px] font-medium whitespace-nowrap transition-colors duration-150",
              "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary",
              size === "xs" ? "h-6 px-2.5 text-[12px]" : "h-7 px-3 text-[12px]",
              active
                ? "text-ink-primary"
                : "text-ink-secondary hover:text-ink-primary",
            ].join(" ")}
          >
            {item.dotColor ? (
              <span
                className="h-1.5 w-1.5 rounded-full shrink-0 transition-transform duration-150"
                style={{
                  backgroundColor: active ? item.dotColor : "var(--color-text-disabled)",
                  transform: active ? "scale(1.15)" : "scale(1)",
                }}
              />
            ) : null}
            {item.icon ? <span className="shrink-0 flex items-center">{item.icon}</span> : null}
            <span>{item.label}</span>
            {item.badge}
          </button>
        );
      })}
    </div>
  );
}
