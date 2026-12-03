import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "var(--color-bg)",
        surface: "var(--color-surface)",
        elevated: "var(--color-surface-elevated)",
        active: "var(--color-surface-active)",
        line: "var(--color-border)",
        "line-strong": "var(--color-border-strong)",
        primary: {
          DEFAULT: "var(--color-primary)",
          hover: "var(--color-primary-hover)",
          active: "var(--color-primary-active)",
          dim: "var(--color-primary-dim)",
        },
        secondary: {
          DEFAULT: "var(--color-secondary)",
          hover: "var(--color-secondary-hover)",
        },
        ink: {
          primary: "var(--color-text-primary)",
          secondary: "var(--color-text-secondary)",
          disabled: "var(--color-text-disabled)",
        },
        status: {
          success: "var(--color-success)",
          warning: "var(--color-warning)",
          error: "var(--color-error)",
        },
        audio: {
          orig: "var(--color-audio-orig)",
          midi: "var(--color-audio-midi)",
          pedal: "var(--color-audio-pedal)",
          stem: "var(--color-audio-stem)",
          playhead: "var(--color-audio-playhead)",
        },
      },
      fontFamily: {
        sans: [
          '"Microsoft YaHei UI"',
          '"Segoe UI"',
          "Inter",
          "MiSans",
          '"PingFang SC"',
          "system-ui",
          "sans-serif",
        ],
        mono: ['"Cascadia Mono"', '"JetBrains Mono"', "Consolas", "monospace"],
      },
      boxShadow: {
        panel: "var(--shadow-panel)",
        control: "var(--shadow-control)",
        dropdown: "var(--shadow-dropdown)",
        modal: "var(--shadow-modal)",
      },
      transitionTimingFunction: {
        spring: "var(--ease-spring)",
        snappy: "var(--ease-snappy)",
      },
    },
  },
  plugins: [],
};

export default config;
