// Adapted from uiverse-io/galaxy (Cards/1osm_light-chipmunk-10.html, MIT License)
// with OJO Design semantic tokens, hairline luster & 8-state hygiene.
import React from "react";

export interface CardProps {
  children: React.ReactNode;
  className?: string;
  interactive?: boolean;
  selected?: boolean;
  loading?: boolean;
  error?: boolean;
  onClick?: () => void;
}

export const Card: React.FC<CardProps> = ({
  children,
  className = "",
  interactive = false,
  selected = false,
  loading = false,
  error = false,
  onClick,
}) => {
  const stateClasses = error
    ? "border-status-error bg-surface"
    : selected
      ? "border-primary/70 bg-elevated"
      : "border-line bg-surface";

  const interactiveClasses = interactive
    ? "cursor-pointer transition-all duration-200 ease-spring hover:border-line-strong hover:-translate-y-[1px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary active:scale-[0.992]"
    : "transition-colors duration-150";

  const loadingClasses = loading ? "ojo-shimmer" : "";

  if (interactive && onClick) {
    return (
      <div
        role="button"
        tabIndex={0}
        onClick={onClick}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onClick();
          }
        }}
        className={`rounded-[10px] border ojo-surface-luster ${stateClasses} ${interactiveClasses} ${loadingClasses} ${className}`}
      >
        {children}
      </div>
    );
  }

  return (
    <div
      className={`rounded-[10px] border ojo-surface-luster ${stateClasses} ${interactiveClasses} ${loadingClasses} ${className}`}
    >
      {children}
    </div>
  );
};
