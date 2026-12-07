// Adapted from uiverse-io/galaxy (Buttons/0x-Sarthak_hungry-penguin-30.html & Buttons/1osm_black-chicken-65.html, MIT License)
// with OJO Design semantic tokens, hairline luster & 8-state hygiene.
import React from "react";
import { Check, AlertCircle } from "lucide-react";
import { WaveLoader } from "./WaveLoader";

export type ButtonVariant = "primary" | "secondary" | "outline" | "ghost" | "danger";
export type ButtonSize = "sm" | "md" | "lg";
export type ButtonFeedback = "idle" | "loading" | "success" | "error";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  feedback?: ButtonFeedback;
  icon?: React.ReactNode;
}

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary:
    "bg-primary text-[#FFFFFF] border border-primary/90 shadow-control hover:bg-primary-hover hover:border-primary-hover hover:-translate-y-[1px] active:bg-primary-active active:translate-y-0",
  secondary:
    "bg-secondary text-canvas font-semibold border border-secondary/90 shadow-control hover:bg-secondary-hover hover:border-secondary-hover hover:-translate-y-[1px] active:translate-y-0",
  outline:
    "bg-elevated text-ink-primary border border-line hover:border-line-strong hover:bg-surface hover:-translate-y-[1px] active:translate-y-0",
  ghost:
    "bg-transparent text-ink-secondary border border-transparent hover:text-ink-primary hover:bg-elevated/80 active:bg-elevated",
  danger:
    "bg-status-error/12 text-status-error border border-status-error/45 hover:bg-status-error/22 hover:border-status-error hover:-translate-y-[1px] active:translate-y-0",
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "h-7 px-2.5 text-[12px] gap-1.5 rounded-[7px]",
  md: "h-9 px-3.5 text-[13px] gap-2 rounded-[8px]",
  lg: "h-10 px-5 text-[14px] gap-2 rounded-[8px]",
};

export const Button: React.FC<ButtonProps> = ({
  variant = "primary",
  size = "md",
  feedback = "idle",
  icon,
  disabled,
  className = "",
  children,
  type = "button",
  ...rest
}) => {
  const isLoading = feedback === "loading";
  const isDisabled = Boolean(disabled || isLoading);

  const feedbackOverride =
    feedback === "error"
      ? "border-status-error ring-1 ring-status-error/40"
      : feedback === "success"
        ? "border-status-success ring-1 ring-status-success/40"
        : "";

  const usesSheen = variant === "primary" || variant === "secondary";

  return (
    <button
      type={type}
      disabled={isDisabled}
      aria-busy={isLoading || undefined}
      className={[
        "inline-flex items-center justify-center font-medium select-none whitespace-nowrap",
        usesSheen ? "ojo-btn-sheen" : "transition-all duration-150 ease-spring",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-canvas",
        "active:scale-[0.975]",
        "disabled:opacity-50 disabled:cursor-not-allowed disabled:pointer-events-none disabled:transform-none",
        VARIANT_CLASSES[variant],
        SIZE_CLASSES[size],
        feedbackOverride,
        className,
      ].join(" ")}
      {...rest}
    >
      {isLoading ? (
        <WaveLoader size="sm" tone="current" />
      ) : feedback === "success" ? (
        <Check className="w-3.5 h-3.5 shrink-0" />
      ) : feedback === "error" ? (
        <AlertCircle className="w-3.5 h-3.5 shrink-0" />
      ) : icon ? (
        <span className="shrink-0 flex items-center">{icon}</span>
      ) : null}
      <span className="truncate">{children}</span>
    </button>
  );
};
