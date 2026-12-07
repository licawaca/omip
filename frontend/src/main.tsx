import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { I18nProvider } from "./i18n";
import "./styles/global.css";

// 桌面端原生行为锁定：禁用网页右键菜单与浏览器刷新/打印/缩放等快捷键
if (typeof window !== "undefined") {
  window.addEventListener("contextmenu", (e) => {
    const target = e.target as HTMLElement | null;
    if (
      target &&
      (target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.isContentEditable ||
        Boolean(target.closest('[data-selectable="true"]')))
    ) {
      return;
    }
    e.preventDefault();
  });

  window.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    const mod = e.ctrlKey || e.metaKey;
    if (
      e.key === "F5" ||
      e.key === "F7" ||
      (e.altKey && (e.key === "ArrowLeft" || e.key === "ArrowRight")) ||
      (mod &&
        (k === "r" ||
          k === "p" ||
          k === "s" ||
          k === "f" ||
          k === "g" ||
          k === "u" ||
          k === "+" ||
          k === "=" ||
          k === "-" ||
          k === "_" ||
          k === "0"))
    ) {
      e.preventDefault();
    }
  });
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <I18nProvider>
      <App />
    </I18nProvider>
  </React.StrictMode>
);
