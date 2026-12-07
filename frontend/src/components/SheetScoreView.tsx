import React, { useEffect, useMemo, useRef, useState } from "react";
import { Crosshair, Grid3X3, ZoomIn, ZoomOut, Sun, Moon, Music2 } from "lucide-react";
import { omipClient } from "../api/client";
import { useI18n } from "../i18n";
import type { MidiProject, MusicXmlMeasureMeta } from "../types/api";

export interface SheetScoreViewProps {
  songId: string;
  project: MidiProject | null;
  currentTime: number;
  arrangedPreset?: string;
  savedRevision?: number;
  onSeek: (sec: number) => void;
  onSwitchToRoll: () => void;
  onSwitchToWaterfall: () => void;
}

export const SheetScoreView: React.FC<SheetScoreViewProps> = ({
  songId,
  project,
  currentTime,
  arrangedPreset = "",
  savedRevision = 0,
  onSeek,
  onSwitchToRoll,
  onSwitchToWaterfall,
}) => {
  const { t } = useI18n();
  const hostRef = useRef<HTMLDivElement>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const osmdRef = useRef<{
    Zoom: number;
    load: (xml: string) => Promise<unknown>;
    render: () => void;
    clear?: () => void;
    cursor?: {
      show: () => void;
      reset: () => void;
      update: () => void;
      next: () => void;
      previous?: () => void;
      nextMeasure?: () => void;
      Iterator?: {
        CurrentMeasureIndex?: number;
        EndReached?: boolean;
        CurrentRelativeInMeasureTimestamp?: { RealValue?: number };
        clone?: () => {
          EndReached?: boolean;
          CurrentMeasureIndex?: number;
          CurrentRelativeInMeasureTimestamp?: { RealValue?: number };
          moveToNextVisibleVoiceEntry?: (notesOnly: boolean) => void;
        };
      };
      cursorElement?: HTMLElement;
    };
  } | null>(null);
  const barStripRef = useRef<HTMLDivElement>(null);

  const [xmlData, setXmlData] = useState<string | null>(null);
  const [measures, setMeasures] = useState<MusicXmlMeasureMeta[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [zoom, setZoom] = useState<number>(0.92);
  const [paperMode, setPaperMode] = useState<boolean>(true);
  const [autoFollow, setAutoFollow] = useState<boolean>(true);
  const [osmdReadyTick, setOsmdReadyTick] = useState<number>(0);
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;

  const ensureCursorVisible = (osmd: typeof osmdRef.current) => {
    const cur = osmd?.cursor;
    if (!cur) return;
    try {
      cur.show();
      if (cur.cursorElement) {
        cur.cursorElement.style.zIndex = "5";
        cur.cursorElement.style.pointerEvents = "none";
      }
    } catch {
      // ignore transient empty measure cursor errors
    }
  };

  const noteCount = project?.note_count ?? 0;
  const tempo = project?.tempo ?? 120;
  const chordsLen = project?.chords?.length ?? 0;
  const durationSig = Math.round((project?.duration ?? 0) * 10);

  // 拉取 MusicXML 与小节时间戳（仅真实落盘/结构变更时重新拉谱，避免防抖未落盘期间闪烁）
  useEffect(() => {
    if (!songId || noteCount === 0) {
      setXmlData(null);
      setMeasures([]);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    void omipClient
      .getMusicXmlPreview(songId, arrangedPreset)
      .then((res) => {
        if (cancelled) return;
        setXmlData(res.xml);
        setMeasures(res.measures ?? []);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "加载五线谱预览失败");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [songId, noteCount, tempo, chordsLen, durationSig, arrangedPreset, savedRevision]);

  // 懒加载 OSMD 并渲染总谱（禁用 autoResize 避免泄漏 window.resize 监听，改由 ResizeObserver 托管）
  useEffect(() => {
    const container = hostRef.current;
    if (!container || !xmlData) {
      if (container) container.innerHTML = "";
      return;
    }
    let disposed = false;
    let resizeTimer: number | null = null;
    let lastWidth = container.clientWidth;

    const ro = new ResizeObserver((entries) => {
      const nextW = entries[0]?.contentRect.width ?? container.clientWidth;
      if (Math.abs(nextW - lastWidth) < 10) return;
      lastWidth = nextW;
      if (resizeTimer !== null) window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        resizeTimer = null;
        if (!disposed && osmdRef.current) {
          try {
            osmdRef.current.render();
            ensureCursorVisible(osmdRef.current);
            setOsmdReadyTick((v) => v + 1);
          } catch {
            // ignore transient resize error
          }
        }
      }, 150);
    });
    ro.observe(container);

    void import("opensheetmusicdisplay")
      .then(async (mod) => {
        if (disposed || !hostRef.current) return;
        hostRef.current.innerHTML = "";
        const OSMD = mod.OpenSheetMusicDisplay;
        const osmd = new OSMD(hostRef.current, {
          autoResize: false,
          drawTitle: true,
          drawPartNames: false,
          drawFingerings: true,
          drawingParameters: "compacttight",
          darkMode: !paperMode,
          disableCursor: false,
          followCursor: false,
          cursorsOptions: [{ type: 0, color: "#5b9dff", alpha: 0.36, follow: false }],
        });
        osmd.Zoom = zoomRef.current;
        await osmd.load(xmlData);
        if (disposed) {
          (osmd as { clear?: () => void }).clear?.();
          return;
        }
        osmd.render();
        const typedOsmd = osmd as typeof osmdRef.current;
        osmdRef.current = typedOsmd;
        ensureCursorVisible(typedOsmd);
        setOsmdReadyTick((v) => v + 1);
      })
      .catch((err) => {
        if (!disposed) {
          setError(err instanceof Error ? err.message : "五线谱渲染引擎初始化失败");
        }
      });

    return () => {
      disposed = true;
      ro.disconnect();
      if (resizeTimer !== null) window.clearTimeout(resizeTimer);
      const cur = osmdRef.current;
      osmdRef.current = null;
      try {
        cur?.clear?.();
      } catch {
        // ignore
      }
      if (container) {
        container.innerHTML = "";
      }
    };
  }, [xmlData, paperMode]);

  // 缩放直接重排当前实例，不重建 OSMD
  useEffect(() => {
    const osmd = osmdRef.current;
    if (!osmd) return;
    try {
      osmd.Zoom = zoom;
      osmd.render();
      ensureCursorVisible(osmd);
      setOsmdReadyTick((v) => v + 1);
    } catch {
      // ignore
    }
  }, [zoom]);

  const activeMeasureIdx = useMemo(() => {
    if (!measures.length) return -1;
    for (let i = 0; i < measures.length; i++) {
      if (currentTime >= measures[i].start_sec && currentTime < measures[i].end_sec) {
        return i;
      }
    }
    if (currentTime >= measures[measures.length - 1].end_sec) return measures.length - 1;
    return 0;
  }, [measures, currentTime]);

  const activeMeasure = activeMeasureIdx >= 0 ? measures[activeMeasureIdx] : null;
  const activeChord = useMemo(() => {
    const chords = project?.chords ?? [];
    for (const c of chords) {
      if (currentTime >= c.start && currentTime <= c.end) return c.symbol;
    }
    return "";
  }, [project?.chords, currentTime]);

  // 播放头跟随 OSMD 光标（小节内逐拍/音符精确步进）与五线谱容器自动滚动 + 小节快跳条自动滚入可视区
  useEffect(() => {
    if (activeMeasureIdx >= 0 && barStripRef.current) {
      const btn = barStripRef.current.querySelector<HTMLElement>(
        `[data-bar-idx="${activeMeasureIdx}"]`
      );
      btn?.scrollIntoView({ inline: "nearest", block: "nearest", behavior: "auto" });
    }
    const osmd = osmdRef.current;
    if (!osmd?.cursor || activeMeasureIdx < 0 || !measures[activeMeasureIdx]) return;
    try {
      const cur = osmd.cursor;
      cur.show();
      if (cur.cursorElement) {
        cur.cursorElement.style.zIndex = "5";
        cur.cursorElement.style.pointerEvents = "none";
      }
      const targetBar = activeMeasureIdx;
      const m = measures[targetBar];
      const barDur = Math.max(0.01, m.end_sec - m.start_sec);
      const measureLenWhole = m.num / Math.max(1, m.den);
      const ratio = Math.max(0, Math.min(0.999, (currentTime - m.start_sec) / barDur));
      const targetRelWhole = ratio * measureLenWhole;

      const curBar = cur.Iterator?.CurrentMeasureIndex ?? 0;
      const curRel = cur.Iterator?.CurrentRelativeInMeasureTimestamp?.RealValue ?? 0;
      const needReset =
        (Boolean(cur.Iterator?.EndReached) && targetBar < measures.length - 1) ||
        targetBar < curBar ||
        (targetBar === curBar && curRel - targetRelWhole > 0.08);
      if (needReset) {
        cur.reset();
      }

      let moved = needReset;
      let barGuard = 0;
      while (
        cur.Iterator &&
        !cur.Iterator.EndReached &&
        (cur.Iterator.CurrentMeasureIndex ?? 0) < targetBar &&
        barGuard < 600
      ) {
        if (typeof cur.nextMeasure === "function") {
          cur.nextMeasure();
        } else {
          cur.next();
        }
        moved = true;
        barGuard += 1;
      }

      let subGuard = 0;
      while (cur.Iterator && !cur.Iterator.EndReached && subGuard < 64) {
        const peek = typeof cur.Iterator.clone === "function" ? cur.Iterator.clone() : null;
        if (!peek || typeof peek.moveToNextVisibleVoiceEntry !== "function") break;
        peek.moveToNextVisibleVoiceEntry(false);
        if (peek.EndReached) break;
        const peekBar = peek.CurrentMeasureIndex ?? targetBar;
        const peekRel = peek.CurrentRelativeInMeasureTimestamp?.RealValue ?? 0;
        if (peekBar > targetBar || (peekBar === targetBar && peekRel > targetRelWhole + 0.015)) {
          break;
        }
        cur.next();
        moved = true;
        subGuard += 1;
      }

      if (moved) {
        cur.update();
      }
      if (cur.cursorElement) {
        cur.cursorElement.style.zIndex = "5";
        cur.cursorElement.style.pointerEvents = "none";
      }

      const scrollEl = scrollContainerRef.current;
      if (autoFollow && scrollEl && cur.cursorElement) {
        const cRect = scrollEl.getBoundingClientRect();
        const elRect = cur.cursorElement.getBoundingClientRect();
        if (elRect.height > 0 && cRect.height > 0) {
          const relTop = elRect.top - cRect.top;
          if (relTop < cRect.height * 0.16 || relTop + elRect.height > cRect.height * 0.72) {
            const targetScrollTop = Math.max(
              0,
              scrollEl.scrollTop + relTop - cRect.height * 0.34
            );
            scrollEl.scrollTo({ top: targetScrollTop, behavior: "auto" });
          }
        }
      }
    } catch {
      // 部分版本 cursor 对空小节容错保护
    }
  }, [currentTime, activeMeasureIdx, measures, osmdReadyTick, autoFollow]);

  return (
    <div className="flex-1 flex flex-col min-h-0 bg-canvas">
      {/* 顶部工具栏 */}
      <div className="min-h-8 px-3 py-1 border-b border-line bg-surface flex items-center justify-between gap-2 text-[11px] shrink-0 flex-wrap">
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={onSwitchToRoll}
            className="h-5 px-2 rounded-[5px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 text-[10px]"
          >
            <Grid3X3 className="w-3 h-3" /> {t("score.backRoll")}
          </button>
          <button
            type="button"
            onClick={onSwitchToWaterfall}
            className="h-5 px-2 rounded-[5px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 text-[10px]"
          >
            <Music2 className="w-3 h-3" /> {t("score.toWaterfall")}
          </button>
        </div>

        <div className="flex items-center gap-2 text-[10px] font-mono tabular-nums">
          {activeChord && (
            <span className="px-2 py-0.5 rounded-[5px] border border-primary/40 bg-primary/15 text-primary font-semibold">
              {activeChord}
            </span>
          )}
          {activeMeasure && (
            <span className="text-ink-secondary">
              {t("score.barLabel", {
                idx: activeMeasure.index,
                total: measures.length,
                num: activeMeasure.num,
                den: activeMeasure.den,
                bpm: Math.round(activeMeasure.bpm),
              })}
            </span>
          )}
          <div className="flex items-center gap-0.5 rounded-[5px] border border-line bg-canvas p-0.5">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.65, Number((z - 0.1).toFixed(2))))}
              className="h-5 w-5 flex items-center justify-center rounded text-ink-secondary hover:text-ink-primary"
              title="-10%"
            >
              <ZoomOut className="w-3 h-3" />
            </button>
            <span className="px-1 text-ink-primary">{Math.round(zoom * 100)}%</span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(1.4, Number((z + 0.1).toFixed(2))))}
              className="h-5 w-5 flex items-center justify-center rounded text-ink-secondary hover:text-ink-primary"
              title="+10%"
            >
              <ZoomIn className="w-3 h-3" />
            </button>
          </div>
          <button
            type="button"
            onClick={() => setAutoFollow((v) => !v)}
            aria-pressed={autoFollow}
            className={[
              "h-5 px-2 rounded-[5px] border inline-flex items-center gap-1 transition-colors",
              autoFollow
                ? "border-primary bg-primary/15 text-primary font-semibold"
                : "border-line bg-canvas text-ink-secondary hover:text-ink-primary",
            ].join(" ")}
          >
            <Crosshair className="w-3 h-3" />
            {t("score.autoFollow")}
          </button>
          <button
            type="button"
            onClick={() => setPaperMode((v) => !v)}
            className="h-5 px-2 rounded-[5px] border border-line bg-canvas text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1"
          >
            {paperMode ? <Sun className="w-3 h-3 text-status-warning" /> : <Moon className="w-3 h-3" />}
            {paperMode ? t("score.paper") : t("score.dark")}
          </button>
        </div>
      </div>

      {/* 小节快跳条 */}
      {measures.length > 0 && (
        <div
          ref={barStripRef}
          className="px-3 py-1 border-b border-line bg-surface/60 flex items-center gap-1 overflow-x-auto shrink-0"
        >
          <span className="text-[10px] text-ink-muted shrink-0 mr-1">{t("score.jumpStrip")}</span>
          {measures.map((m, idx) => {
            const act = idx === activeMeasureIdx;
            return (
              <button
                key={m.index}
                data-bar-idx={idx}
                type="button"
                onClick={() => onSeek(m.start_sec)}
                className={[
                  "h-4 px-1.5 rounded text-[10px] font-mono tabular-nums shrink-0 transition-colors",
                  act
                    ? "bg-primary text-black font-bold"
                    : "bg-canvas text-ink-secondary hover:text-ink-primary border border-line/60",
                ].join(" ")}
                title={t("score.jumpBarTip", { idx: m.index, sec: m.start_sec.toFixed(1) })}
              >
                {m.index}
              </button>
            );
          })}
        </div>
      )}

      {/* OSMD 五线谱滚动容器 */}
      <div
        ref={scrollContainerRef}
        className={[
          "flex-1 min-h-0 overflow-y-auto px-5 py-4 relative",
          paperMode ? "bg-[#f6f3ec] text-[#18181b]" : "bg-[#191b20] text-[#e4e4e7]",
        ].join(" ")}
      >
        {!project && (
          <div className="h-full flex items-center justify-center">
            <div className="rounded-[8px] border border-line bg-surface px-4 py-2.5 text-[12px] text-ink-secondary">
              {t("score.emptyHint")}
            </div>
          </div>
        )}
        {loading && (
          <div className="py-8 text-center text-[12px] opacity-75">
            {t("score.loadingHint")}
          </div>
        )}
        {error && (
          <div className="rounded-[8px] border border-status-error/50 bg-status-error/10 px-3 py-2 text-[12px] text-status-error">
            {error}
          </div>
        )}
        <div ref={hostRef} className="relative isolate w-full max-w-[1120px] mx-auto" />
      </div>
    </div>
  );
};
