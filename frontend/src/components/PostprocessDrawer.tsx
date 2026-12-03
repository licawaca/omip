// 右侧「后处理与导出」面板：通俗小白化表达 + 一键方案 + 详细数值按需折叠 + 折叠后右侧贴边弹出按钮。
import React, { useState, useEffect } from "react";
import {
  ChevronRight,
  ChevronLeft,
  ChevronDown,
  SlidersHorizontal,
  Download,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import { Button, Switch, Badge, Select, NumericInput } from "./ui";
import { StemExportMenu, type StemExportExt } from "./StemExportMenu";
import type { MidiProject, PostprocessParams, StemSummary } from "../types/api";

export const DEFAULT_POSTPROCESS_PARAMS: PostprocessParams = {
  remove_short: true,
  min_note_duration: 0.010,
  merge_overlaps: true,
  merge_gap: 0.0,
  normalize_velocity: false,
  target_velocity: 88,
  velocity_floor: 24,
  quantize: false,
  quantize_grid: "1/16",
  min_pitch: 21,
  max_pitch: 108,
  prune_ghost_tracks: true,
};

const BEGINNER_PRESETS: { id: string; label: string; desc: string; patch: Partial<PostprocessParams> }[] = [
  {
    id: "balanced",
    label: "推荐修整",
    desc: "去毛刺 + 接回重叠断音",
    patch: {
      remove_short: true,
      min_note_duration: 0.010,
      merge_overlaps: true,
      merge_gap: 0.0,
      normalize_velocity: false,
      quantize: false,
      prune_ghost_tracks: true,
    },
  },
  {
    id: "natural",
    label: "保留原味",
    desc: "尽量少动原始演奏",
    patch: {
      remove_short: false,
      merge_overlaps: true,
      merge_gap: 0.0,
      normalize_velocity: false,
      quantize: false,
      prune_ghost_tracks: true,
    },
  },
  {
    id: "tidy",
    label: "强力规整",
    desc: "去碎音 + 匀音量 + 对齐节拍",
    patch: {
      remove_short: true,
      min_note_duration: 0.025,
      merge_overlaps: true,
      merge_gap: 0.015,
      normalize_velocity: true,
      target_velocity: 88,
      velocity_floor: 28,
      quantize: true,
      quantize_grid: "1/16",
      prune_ghost_tracks: true,
    },
  },
];

const STEM_DOT_COLOR: Record<string, string> = {
  piano: "var(--color-stem-piano)",
  vocals: "var(--color-stem-vocals)",
  drums: "var(--color-stem-drums)",
  bass: "var(--color-stem-bass)",
  guitar: "var(--color-stem-guitar)",
  other: "var(--color-stem-other)",
};

const QUANTIZE_OPTIONS = [
  { value: "1/4", label: "按 1/4 拍（宽松）" },
  { value: "1/8", label: "按 1/8 拍（常用）" },
  { value: "1/16", label: "按 1/16 拍（标准 · 推荐）" },
  { value: "1/32", label: "按 1/32 拍（细腻）" },
  { value: "1/12", label: "按 1/12 拍（三连音）" },
  { value: "1/24", label: "按 1/24 拍（六连音）" },
];

function normalizeQuantizeGrid(val: unknown): string {
  if (typeof val === "string" && QUANTIZE_OPTIONS.some((o) => o.value === val)) {
    return val;
  }
  if (typeof val === "number" && Number.isFinite(val)) {
    if (Math.abs(val - 0.5) < 0.05) return "1/4";
    if (Math.abs(val - 0.25) < 0.04) return "1/8";
    if (Math.abs(val - 0.125) < 0.03) return "1/16";
    if (Math.abs(val - 0.0625) < 0.015) return "1/32";
  }
  return "1/16";
}

export interface PostprocessDrawerProps {
  open: boolean;
  onToggleOpen: () => void;
  params: PostprocessParams;
  project: MidiProject | null;
  stems: StemSummary[];
  applying: boolean;
  onApply: (next: PostprocessParams) => void;
  onExportMidi: (merged: boolean) => void;
  onExportStem: (stemKey: string, ext?: StemExportExt) => void;
}

export const PostprocessDrawer: React.FC<PostprocessDrawerProps> = ({
  open,
  onToggleOpen,
  params,
  project,
  stems,
  applying,
  onApply,
  onExportMidi,
  onExportStem,
}) => {
  const [draft, setDraft] = useState<PostprocessParams>(() => ({
    ...params,
    quantize_grid: normalizeQuantizeGrid(params.quantize_grid),
  }));
  const [showFineTune, setShowFineTune] = useState(false);

  useEffect(() => {
    setDraft({
      ...params,
      quantize_grid: normalizeQuantizeGrid(params.quantize_grid),
    });
  }, [params]);

  const update = <K extends keyof PostprocessParams>(key: K, val: PostprocessParams[K]) => {
    setDraft((prev) => ({ ...prev, [key]: val }));
  };

  const trackCount = project?.tracks.length ?? 0;

  return (
    <aside
      aria-label="修音优化与导出抽屉"
      className={[
        "relative shrink-0 border-l border-line bg-surface flex flex-col min-h-0 overflow-hidden",
        "transition-[width] duration-300 ease-spring",
        open ? "w-[292px]" : "w-8",
      ].join(" ")}
    >
      {/* 收起态竖向弹出按钮（常驻平滑显隐，避免瞬间闪跳） */}
      <div
        className={[
          "absolute inset-0 flex flex-col items-center py-2.5 select-none transition-all duration-200 ease-spring",
          open ? "opacity-0 pointer-events-none translate-x-3" : "opacity-100 translate-x-0",
        ].join(" ")}
      >
        <button
          type="button"
          onClick={onToggleOpen}
          tabIndex={open ? -1 : 0}
          title="展开「修音优化与导出」侧栏"
          aria-label="展开修音优化与导出侧栏"
          className="w-6 py-3 rounded-[7px] border border-line bg-elevated hover:border-primary/60 hover:bg-active text-ink-secondary hover:text-ink-primary flex flex-col items-center gap-2 transition-all duration-150 ease-spring active:scale-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
        >
          <ChevronLeft className="w-3.5 h-3.5 text-primary shrink-0" />
          <SlidersHorizontal className="w-3 h-3 shrink-0" />
          <span
            className="text-[11px] font-medium tracking-wider"
            style={{ writingMode: "vertical-rl" }}
          >
            后处理与导出
          </span>
        </button>
      </div>

      {/* 展开态内容层（固定内宽防止动画过程中文字折行抖动） */}
      <div
        aria-hidden={!open}
        className={[
          "w-[292px] flex-1 flex flex-col min-h-0 transition-all duration-300 ease-spring",
          open ? "opacity-100 translate-x-0" : "opacity-0 translate-x-4 pointer-events-none",
        ].join(" ")}
      >
        <div className="h-9 px-3 border-b border-line flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5">
            <SlidersHorizontal className="w-3.5 h-3.5 text-primary" />
            <h3 className="text-[13px] font-semibold text-ink-primary">修音优化与导出</h3>
          </div>
          <button
            type="button"
            onClick={onToggleOpen}
            tabIndex={open ? 0 : -1}
            title="收起右侧面板（右侧边栏会保留弹出按钮）"
            className="h-6 px-1.5 rounded-[6px] border border-line bg-elevated text-ink-secondary hover:text-ink-primary hover:border-line-strong flex items-center gap-0.5 text-[11px] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
          >
            <span>收起</span>
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-3 space-y-4">
        {/* 小白一键常用方案 */}
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-ink-secondary flex items-center gap-1">
              <Sparkles className="w-3 h-3 text-primary" /> 一键快捷方案
            </span>
            <button
              type="button"
              onClick={() => setDraft(DEFAULT_POSTPROCESS_PARAMS)}
              className="text-[11px] text-ink-secondary hover:text-ink-primary inline-flex items-center gap-1 transition-colors"
            >
              <RotateCcw className="w-3 h-3" /> 恢复默认
            </button>
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            {BEGINNER_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                onClick={() => setDraft((prev) => ({ ...prev, ...preset.patch }))}
                title={preset.desc}
                className="rounded-[7px] border border-line bg-canvas hover:bg-elevated hover:border-line-strong px-2 py-1.5 text-left transition-colors"
              >
                <div className="text-[11px] font-semibold text-ink-primary">{preset.label}</div>
                <div className="text-[10px] text-ink-disabled truncate">{preset.desc}</div>
              </button>
            ))}
          </div>
        </section>

        {/* 通俗白话开关区 */}
        <section className="space-y-2">
          <span className="text-[11px] font-semibold text-ink-secondary">
            乐谱清理选项（勾选后点击下方应用）
          </span>

          <div className="rounded-[10px] border border-line bg-canvas p-3 space-y-3">
            <Switch
              label="自动去掉杂音碎点"
              description="把一闪而过的误识别小碎点清理掉，谱面更干净"
              checked={draft.remove_short}
              onChange={(v) => update("remove_short", v)}
            />

            <Switch
              label="把断开的长音接回去"
              description="修复同一个音中间不小心被截成两截的情况"
              checked={draft.merge_overlaps}
              onChange={(v) => update("merge_overlaps", v)}
            />

            <Switch
              label="让每下按键音量更平稳"
              description="减少忽大忽小的声音落差，听起来更顺耳"
              checked={draft.normalize_velocity}
              onChange={(v) => update("normalize_velocity", v)}
            />

            <Switch
              label="自动对齐节拍格子"
              description="把稍微抢拍或拖拍的音符自动靠齐节拍（做伴奏打谱推荐）"
              checked={draft.quantize}
              onChange={(v) => update("quantize", v)}
            />
            {draft.quantize && (
              <div className="flex items-center justify-between gap-2 pl-2 border-l-2 border-primary/40 text-[12px] text-ink-secondary">
                <span>对齐细腻度</span>
                <Select
                  value={normalizeQuantizeGrid(draft.quantize_grid)}
                  options={QUANTIZE_OPTIONS}
                  onChange={(v) => update("quantize_grid", v)}
                  ariaLabel="对齐细腻度"
                  className="w-40"
                />
              </div>
            )}

            <Switch
              label="清理几乎没音符的多余空白轨"
              description="自动隐藏只有一两个杂音的无效轨道"
              checked={draft.prune_ghost_tracks}
              onChange={(v) => update("prune_ghost_tracks", v)}
            />

            {/* 进阶详细数值折叠区 */}
            <div className="pt-1 border-t border-line/70">
              <button
                type="button"
                onClick={() => setShowFineTune((v) => !v)}
                className="w-full flex items-center justify-between text-[11px] text-ink-secondary hover:text-ink-primary py-1"
              >
                <span>详细数值微调（可选，一般无需修改）</span>
                <ChevronDown
                  className={[
                    "w-3.5 h-3.5 transition-transform duration-150",
                    showFineTune ? "rotate-180" : "",
                  ].join(" ")}
                />
              </button>

              <div className="ojo-collapse" data-open={showFineTune ? "true" : "false"}>
                <div className="ojo-collapse-inner">
                  <div className="pt-2 space-y-2.5 text-[11px] text-ink-secondary">
                  {draft.remove_short && (
                    <div className="flex items-center justify-between gap-2">
                      <span>小于此时长算碎音 (秒)</span>
                      <NumericInput
                        step={0.005}
                        min={0.005}
                        max={0.5}
                        value={draft.min_note_duration}
                        onChangeValue={(v) => update("min_note_duration", v)}
                        className="w-16 h-6 rounded-[6px] border border-line bg-surface px-2 text-right font-mono tabular-nums text-ink-primary focus:outline-none focus:ring-1 focus:ring-primary"
                      />
                    </div>
                  )}

                  {draft.merge_overlaps && (
                    <div className="flex items-center justify-between gap-2">
                      <span>断音间隔不超过此值才合并 (秒)</span>
                      <NumericInput
                        step={0.01}
                        min={0}
                        max={0.2}
                        value={draft.merge_gap}
                        onChangeValue={(v) => update("merge_gap", v)}
                        className="w-16 h-6 rounded-[6px] border border-line bg-surface px-2 text-right font-mono tabular-nums text-ink-primary focus:outline-none focus:ring-1 focus:ring-primary"
                      />
                    </div>
                  )}

                  {draft.normalize_velocity && (
                    <div className="grid grid-cols-2 gap-2">
                      <label className="flex flex-col gap-1">
                        <span>平均目标响度 (20-127)</span>
                        <NumericInput
                          min={20}
                          max={127}
                          value={draft.target_velocity}
                          onChangeValue={(v) => update("target_velocity", v)}
                          className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                        />
                      </label>
                      <label className="flex flex-col gap-1">
                        <span>最小响度下限</span>
                        <NumericInput
                          min={1}
                          max={100}
                          value={draft.velocity_floor}
                          onChangeValue={(v) => update("velocity_floor", v)}
                          className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                        />
                      </label>
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-2">
                    <label className="flex flex-col gap-1">
                      <span>钢琴最低键 (21=A0)</span>
                      <NumericInput
                        min={0}
                        max={127}
                        value={draft.min_pitch}
                        onChangeValue={(v) => update("min_pitch", v)}
                        className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                      />
                    </label>
                    <label className="flex flex-col gap-1">
                      <span>钢琴最高键 (108=C8)</span>
                      <NumericInput
                        min={0}
                        max={127}
                        value={draft.max_pitch}
                        onChangeValue={(v) => update("max_pitch", v)}
                        className="h-6 rounded-[6px] border border-line bg-surface px-2 font-mono tabular-nums text-ink-primary"
                      />
                    </label>
                  </div>
                </div>
                </div>
              </div>
            </div>

            <Button
              variant="primary"
              size="sm"
              className="w-full"
              disabled={!project}
              feedback={applying ? "loading" : "idle"}
              onClick={() => onApply(draft)}
            >
              应用修音效果并更新乐谱
            </Button>
          </div>
        </section>

        {/* MIDI 导出区 */}
        <section className="space-y-2">
          <span className="text-[11px] font-semibold text-ink-secondary">导出 MIDI 乐谱</span>
          {project ? (
            <div className="rounded-[10px] border border-line bg-canvas p-2.5 space-y-2.5">
              <div className="space-y-1">
                {project.tracks.map((tr, i) => (
                  <div
                    key={`${tr.name}-${i}`}
                    className="flex items-center justify-between text-[12px] text-ink-primary gap-2 min-w-0"
                  >
                    <span className="inline-flex items-center gap-1.5 truncate min-w-0">
                      <span className="h-1.5 w-1.5 rounded-full bg-primary shrink-0" />
                      <span className="truncate">{tr.name}</span>
                    </span>
                    <Badge tone="neutral" className="font-mono text-[10px] shrink-0">
                      {tr.notes.length} 音 · {(tr.control_changes ?? []).length} 踏板
                    </Badge>
                  </div>
                ))}
              </div>
              {trackCount > 1 ? (
                <>
                  <div className="text-[11px] text-ink-secondary leading-relaxed">
                    检测到多乐器轨道：想分开编辑各乐器选「保留多乐器分轨」，想合并进一条纯乐谱选「合并单轨」。
                  </div>
                  <div className="grid grid-cols-2 gap-2 pt-0.5">
                    <Button
                      size="sm"
                      variant="outline"
                      icon={<Download className="w-3.5 h-3.5" />}
                      onClick={() => onExportMidi(false)}
                      title="每个乐器单独占一条轨道导出 .mid（适合编曲软件）"
                    >
                      保留多轨导出
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      icon={<Download className="w-3.5 h-3.5" />}
                      onClick={() => onExportMidi(true)}
                      title="把全部音符合并进同一轨导出 .mid"
                    >
                      合并单轨导出
                    </Button>
                  </div>
                </>
              ) : (
                <Button
                  size="sm"
                  variant="primary"
                  className="w-full"
                  icon={<Download className="w-3.5 h-3.5" />}
                  onClick={() => onExportMidi(false)}
                  title="导出标准 .mid 乐谱文件"
                >
                  导出 MIDI 乐谱 (.mid)
                </Button>
              )}
            </div>
          ) : (
            <div className="rounded-[10px] border border-line bg-canvas p-2.5 text-[12px] text-ink-secondary leading-relaxed">
              转写完成后可在此把识别出来的钢琴谱导出成标准 <code className="font-mono">.mid</code> 文件。
            </div>
          )}
        </section>

        {/* 分轨多格式导出 */}
        {stems.length > 0 && (
          <section className="space-y-2">
            <span className="text-[11px] font-semibold text-ink-secondary">单独保存分离音轨（多格式）</span>
            <div className="rounded-[10px] border border-line bg-canvas p-1.5 space-y-1">
              {stems.map((st) => {
                const keyLower = st.key.toLowerCase();
                const dotColor = STEM_DOT_COLOR[keyLower] ?? "var(--color-stem-other)";
                const label = keyLower === "other" ? "其他伴奏" : st.name;
                return (
                  <div
                    key={st.key}
                    className="flex items-center justify-between gap-2 px-2 py-1 rounded-[7px] hover:bg-surface text-[12px] transition-colors"
                  >
                    <span className="inline-flex items-center gap-2 min-w-0">
                      <span
                        className="h-2 w-2 rounded-full shrink-0"
                        style={{ backgroundColor: dotColor }}
                      />
                      <span className="text-ink-primary truncate">{label}</span>
                    </span>
                    <StemExportMenu
                      stemLabel={label}
                      compact={false}
                      buttonText="导出格式"
                      onSelectFormat={(ext) => onExportStem(st.key, ext)}
                    />
                  </div>
                );
              })}
            </div>
          </section>
        )}
      </div>
      </div>
    </aside>
  );
};
