import { useCallback, useEffect, useRef, useState } from "react";
import type {
  MidiControlChange,
  MidiNote,
  MidiProject,
  RegionRepairMark,
  SongSummary,
  TaskRecord,
} from "../types/api";
import { omipClient } from "../api/client";

export type RollToolMode = "view" | "edit" | "region";
export type EditSubTool = "select" | "pencil";
export type SnapGridOption = "off" | "1/16" | "1/8";

export interface SelectedNoteRef {
  trackIdx: number;
  noteIdx: number;
}

interface EditorHistorySnapshot {
  project: MidiProject;
  repairMarks: RegionRepairMark[];
}

const MAX_UNDO_STEPS = 50;

function cloneRepairMark(m: RegionRepairMark): RegionRepairMark {
  return {
    ...m,
    beforeNotes: m.beforeNotes.map((n) => ({ ...n })),
    beforeCcs: m.beforeCcs.map((c) => ({ ...c })),
    changedNotes: m.changedNotes.map((n) => ({ ...n })),
  };
}

function cloneRepairMarks(marks: RegionRepairMark[]): RegionRepairMark[] {
  return marks.map(cloneRepairMark);
}

/** 对比修复前后同一时段音符，找出相对修前新增或发生显著变动的音符，用于黄色高亮。 */
export function diffRepairedNotes(beforeNotes: MidiNote[], afterNotes: MidiNote[]): MidiNote[] {
  const used = new Array<boolean>(beforeNotes.length).fill(false);
  const changed: MidiNote[] = [];
  for (const a of afterNotes) {
    let matchedIdx = -1;
    for (let i = 0; i < beforeNotes.length; i++) {
      if (used[i]) continue;
      const b = beforeNotes[i];
      if (
        b.pitch === a.pitch &&
        Math.abs(b.start - a.start) <= 0.035 &&
        Math.abs(b.end - a.end) <= 0.06
      ) {
        matchedIdx = i;
        break;
      }
    }
    if (matchedIdx >= 0) {
      used[matchedIdx] = true;
    } else {
      changed.push({ ...a });
    }
  }
  return changed;
}

function trimOverlappingMarks(
  marks: RegionRepairMark[],
  startSec: number,
  endSec: number
): RegionRepairMark[] {
  const out: RegionRepairMark[] = [];
  for (const m of marks) {
    if (m.endSec <= startSec || m.startSec >= endSec) {
      out.push(cloneRepairMark(m));
      continue;
    }
    if (startSec <= m.startSec && endSec >= m.endSec) {
      continue;
    }
    const pushPiece = (segStart: number, segEnd: number, suffix: string) => {
      if (segEnd - segStart < 0.15) return;
      const bNotes = m.beforeNotes
        .filter((n) => n.start >= segStart && n.start <= segEnd)
        .map((n) => ({ ...n }));
      const bCcs = m.beforeCcs
        .filter((c) => c.time >= segStart && c.time <= segEnd)
        .map((c) => ({ ...c }));
      const cNotes = m.changedNotes
        .filter((n) => n.start >= segStart && n.start <= segEnd)
        .map((n) => ({ ...n }));
      out.push({
        ...m,
        id: `${m.id}_${suffix}`,
        startSec: segStart,
        endSec: segEnd,
        oldNoteCount: bNotes.length,
        beforeNotes: bNotes,
        beforeCcs: bCcs,
        changedNotes: cNotes,
      });
    };
    if (m.startSec < startSec) pushPiece(m.startSec, startSec, "L");
    if (m.endSec > endSec) pushPiece(endSec, m.endSec, "R");
  }
  return out;
}

function cloneProject(proj: MidiProject): MidiProject {
  return {
    ...proj,
    tempo_map: proj.tempo_map ? proj.tempo_map.map((e) => ({ ...e })) : undefined,
    time_signatures: proj.time_signatures ? proj.time_signatures.map((e) => ({ ...e })) : undefined,
    beats: proj.beats ? [...proj.beats] : undefined,
    downbeats: proj.downbeats ? [...proj.downbeats] : undefined,
    chords: proj.chords ? proj.chords.map((c) => ({ ...c })) : undefined,
    tracks: proj.tracks.map((tr) => ({
      ...tr,
      notes: tr.notes.map((n) => ({ ...n })),
      control_changes: (tr.control_changes ?? []).map((c) => ({ ...c })),
    })),
  };
}

function recalcProjectStats(proj: MidiProject): MidiProject {
  let count = 0;
  let maxEnd = 0;
  for (const tr of proj.tracks) {
    count += tr.notes.length;
    for (const n of tr.notes) {
      if (n.end > maxEnd) maxEnd = n.end;
    }
    for (const cc of tr.control_changes ?? []) {
      if (cc.time > maxEnd) maxEnd = cc.time;
    }
  }
  return {
    ...proj,
    note_count: count,
    duration: Math.max(maxEnd, 0),
  };
}

export function snapTimeSec(sec: number, grid: SnapGridOption, tempo: number): number {
  const safe = Math.max(0, sec);
  if (grid === "off") return safe;
  const bpm = tempo > 20 && tempo <= 400 ? tempo : 120;
  const step = grid === "1/8" ? 30 / bpm : 15 / bpm;
  return Math.round(safe / step) * step;
}

export function makeNoteKey(trackIdx: number, noteIdx: number): string {
  return `${trackIdx}:${noteIdx}`;
}

export interface UseMidiEditorOptions {
  songId: string | null;
  project: MidiProject | null;
  hasManualEdits: boolean;
  handMode?: "both" | "right" | "left";
  soundfont?: string;
  onProjectCommitted: (next: MidiProject, hasManualEdits: boolean, renderTask?: TaskRecord | null) => void;
  onRenderScheduled?: (task: TaskRecord | null, cachedSong?: SongSummary) => void;
  onError: (msg: string) => void;
}

function collectNoteRefs(proj: MidiProject, keys: Set<string>): Set<MidiNote> {
  const refs = new Set<MidiNote>();
  if (keys.size === 0) return refs;
  proj.tracks.forEach((tr, ti) => {
    tr.notes.forEach((n, ni) => {
      if (keys.has(makeNoteKey(ti, ni))) refs.add(n);
    });
  });
  return refs;
}

function resolveKeysFromRefs(proj: MidiProject, refs: Set<MidiNote>): Set<string> {
  const out = new Set<string>();
  if (refs.size === 0) return out;
  proj.tracks.forEach((tr, ti) => {
    tr.notes.forEach((n, ni) => {
      if (refs.has(n)) out.add(makeNoteKey(ti, ni));
    });
  });
  return out;
}

export function useMidiEditor({
  songId,
  project,
  hasManualEdits,
  handMode = "both",
  soundfont,
  onProjectCommitted,
  onRenderScheduled,
  onError,
}: UseMidiEditorOptions) {
  const [toolMode, setToolMode] = useState<RollToolMode>("view");
  const [editSubTool, setEditSubTool] = useState<EditSubTool>("select");
  const [snapGrid, setSnapGrid] = useState<SnapGridOption>("1/16");
  const [selectedKeys, setSelectedKeys] = useState<Set<string>>(() => new Set());
  const [undoStack, setUndoStack] = useState<EditorHistorySnapshot[]>([]);
  const [redoStack, setRedoStack] = useState<EditorHistorySnapshot[]>([]);
  const [repairMarks, setRepairMarks] = useState<RegionRepairMark[]>([]);
  const repairMarksRef = useRef<RegionRepairMark[]>(repairMarks);
  repairMarksRef.current = repairMarks;
  const persistSeqRef = useRef(0);
  const [saving, setSaving] = useState(false);
  const [savedRevision, setSavedRevision] = useState(0);

  const saveTimerRef = useRef<number | null>(null);
  const renderTimerRef = useRef<number | null>(null);
  const pendingPersistRef = useRef<{ sid: string; proj: MidiProject } | null>(null);
  const pendingRenderSidRef = useRef<string | null>(null);
  const latestSongIdRef = useRef<string | null>(songId);
  latestSongIdRef.current = songId;
  const latestProjectRef = useRef<MidiProject | null>(project);
  latestProjectRef.current = project;
  const handModeRef = useRef(handMode);
  handModeRef.current = handMode;
  const soundfontRef = useRef(soundfont);
  soundfontRef.current = soundfont;
  const onCommittedRef = useRef(onProjectCommitted);
  onCommittedRef.current = onProjectCommitted;
  const onRenderScheduledRef = useRef(onRenderScheduled);
  onRenderScheduledRef.current = onRenderScheduled;
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  const persistNow = useCallback(async (sid: string, proj: MidiProject, withRender: boolean) => {
    const seq = ++persistSeqRef.current;
    setSaving(true);
    try {
      const res = await omipClient.saveMidiEdits(sid, proj, withRender);
      setSavedRevision((v) => v + 1);
      if (latestSongIdRef.current === sid && seq === persistSeqRef.current) {
        onCommittedRef.current(res.project, res.has_manual_edits, res.render_task ?? null);
      }
      if (withRender) {
        pendingRenderSidRef.current = null;
      }
    } catch (err) {
      onErrorRef.current(err instanceof Error ? err.message : "保存修音改动失败");
    } finally {
      setSaving(false);
    }
  }, []);

  const triggerDebouncedRender = useCallback(async (sid: string) => {
    try {
      const res = await omipClient.renderSongMidi(
        sid,
        soundfontRef.current || undefined,
        handModeRef.current,
        false
      );
      if (latestSongIdRef.current === sid) {
        onRenderScheduledRef.current?.(res.task, res.song);
      }
      pendingRenderSidRef.current = null;
    } catch (err) {
      onErrorRef.current(err instanceof Error ? err.message : "重渲试听失败");
    }
  }, []);

  const flushPendingPersist = useCallback(async () => {
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    if (renderTimerRef.current !== null) {
      window.clearTimeout(renderTimerRef.current);
      renderTimerRef.current = null;
    }
    const pending = pendingPersistRef.current;
    pendingPersistRef.current = null;
    if (pending) {
      await persistNow(pending.sid, pending.proj, true);
      return;
    }
    const pendingRenderSid = pendingRenderSidRef.current;
    if (pendingRenderSid) {
      await triggerDebouncedRender(pendingRenderSid);
    }
  }, [persistNow, triggerDebouncedRender]);

  // 切歌前强制 flush 尚未落盘的防抖改动，绝不静默丢修音，然后重置历史与选中状态
  useEffect(() => {
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    if (renderTimerRef.current !== null) {
      window.clearTimeout(renderTimerRef.current);
      renderTimerRef.current = null;
    }
    const pending = pendingPersistRef.current;
    pendingPersistRef.current = null;
    const prevRenderSid = pendingRenderSidRef.current;
    pendingRenderSidRef.current = null;
    if (pending) {
      void omipClient.saveMidiEdits(pending.sid, pending.proj, true).catch(() => {});
    } else if (prevRenderSid) {
      void omipClient
        .renderSongMidi(prevRenderSid, soundfontRef.current || undefined, handModeRef.current, false)
        .catch(() => {});
    }
    persistSeqRef.current += 1;
    setSelectedKeys(new Set());
    setUndoStack([]);
    setRedoStack([]);
    setRepairMarks([]);
  }, [songId]);

  useEffect(() => {
    return () => {
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current);
        saveTimerRef.current = null;
      }
      if (renderTimerRef.current !== null) {
        window.clearTimeout(renderTimerRef.current);
        renderTimerRef.current = null;
      }
      const pending = pendingPersistRef.current;
      pendingPersistRef.current = null;
      const prevRenderSid = pendingRenderSidRef.current;
      pendingRenderSidRef.current = null;
      if (pending) {
        void omipClient.saveMidiEdits(pending.sid, pending.proj, true).catch(() => {});
      } else if (prevRenderSid) {
        void omipClient
          .renderSongMidi(prevRenderSid, soundfontRef.current || undefined, handModeRef.current, false)
          .catch(() => {});
      }
    };
  }, []);

  const schedulePersist = useCallback(
    (sid: string, proj: MidiProject) => {
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current);
      }
      if (renderTimerRef.current !== null) {
        window.clearTimeout(renderTimerRef.current);
      }
      pendingPersistRef.current = { sid, proj };
      pendingRenderSidRef.current = sid;
      // 第 1 级：400ms 快速保存 MIDI JSON（不立即重渲整首 WAV，防连续修音卡顿）
      saveTimerRef.current = window.setTimeout(() => {
        saveTimerRef.current = null;
        pendingPersistRef.current = null;
        void persistNow(sid, proj, false);
      }, 400);
      // 第 2 级：停手 1200ms 后重渲一次完整试听 WAV
      renderTimerRef.current = window.setTimeout(() => {
        renderTimerRef.current = null;
        if (saveTimerRef.current !== null) {
          // 若保存定时器意外未跑，直接由 save(render=true) 一次完成
          window.clearTimeout(saveTimerRef.current);
          saveTimerRef.current = null;
          const p = pendingPersistRef.current;
          pendingPersistRef.current = null;
          void persistNow(sid, p ? p.proj : proj, true);
          return;
        }
        void triggerDebouncedRender(sid);
      }, 1200);
    },
    [persistNow, triggerDebouncedRender]
  );

  const commitMutation = useCallback(
    (
      mutator: (draft: MidiProject, selectedRefs: Set<MidiNote>) => MidiProject | void,
      recordHistory = true,
      nextExplicitSelection?: Set<MidiNote>
    ) => {
      if (!project || !songId) return;
      persistSeqRef.current += 1;
      if (recordHistory) {
        const snapshot: EditorHistorySnapshot = {
          project: cloneProject(project),
          repairMarks: cloneRepairMarks(repairMarksRef.current),
        };
        setUndoStack((prev) => [...prev.slice(-(MAX_UNDO_STEPS - 1)), snapshot]);
        setRedoStack([]);
      }
      const draft = cloneProject(project);
      const selectedRefs = collectNoteRefs(draft, selectedKeys);
      const res = mutator(draft, selectedRefs) ?? draft;
      for (const tr of res.tracks) {
        tr.notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
      }
      const nextProj = recalcProjectStats(res);
      const reboundSelection = resolveKeysFromRefs(nextProj, nextExplicitSelection ?? selectedRefs);
      setSelectedKeys(reboundSelection);
      onCommittedRef.current(nextProj, true, null);
      schedulePersist(songId, nextProj);
    },
    [project, songId, selectedKeys, schedulePersist]
  );

  const undo = useCallback(() => {
    const activeProject = latestProjectRef.current;
    const activeSongId = latestSongIdRef.current;
    if (!activeProject || !activeSongId || undoStack.length === 0) return;
    persistSeqRef.current += 1;
    const prevSnap = undoStack[undoStack.length - 1];
    const currentSnap: EditorHistorySnapshot = {
      project: cloneProject(activeProject),
      repairMarks: cloneRepairMarks(repairMarksRef.current),
    };
    const nextMarks = cloneRepairMarks(prevSnap.repairMarks);
    repairMarksRef.current = nextMarks;
    setUndoStack((s) => s.slice(0, -1));
    setRedoStack((s) => [...s.slice(-(MAX_UNDO_STEPS - 1)), currentSnap]);
    setRepairMarks(nextMarks);
    setSelectedKeys(new Set());
    onCommittedRef.current(prevSnap.project, true, null);
    schedulePersist(activeSongId, prevSnap.project);
  }, [undoStack, schedulePersist]);

  const applyExternalProject = useCallback(
    (
      nextProj: MidiProject,
      prevSnapshot?: MidiProject | null,
      newRepairMark?: RegionRepairMark | null
    ) => {
      const activeSongId = latestSongIdRef.current;
      if (!activeSongId) return;
      persistSeqRef.current += 1;
      const snapSource = prevSnapshot ?? latestProjectRef.current;
      const prevMarks = cloneRepairMarks(repairMarksRef.current);
      if (snapSource) {
        setUndoStack((prev) => [
          ...prev.slice(-(MAX_UNDO_STEPS - 1)),
          { project: cloneProject(snapSource), repairMarks: prevMarks },
        ]);
        setRedoStack([]);
      }
      if (newRepairMark) {
        const trimmed = trimOverlappingMarks(prevMarks, newRepairMark.startSec, newRepairMark.endSec);
        const nextMarks = [...trimmed, cloneRepairMark(newRepairMark)].sort(
          (a, b) => a.startSec - b.startSec
        );
        repairMarksRef.current = nextMarks;
        setRepairMarks(nextMarks);
      }
      setSelectedKeys(new Set());
      onCommittedRef.current(nextProj, true, null);
    },
    []
  );

  const rollbackRegionRepairMark = useCallback(
    (markId: string): RegionRepairMark | null => {
      const activeProject = latestProjectRef.current;
      const activeSongId = latestSongIdRef.current;
      if (!activeProject || !activeSongId) return null;
      const target = repairMarksRef.current.find((m) => m.id === markId);
      if (!target) return null;
      persistSeqRef.current += 1;
      const curMarks = cloneRepairMarks(repairMarksRef.current);
      setUndoStack((prev) => [
        ...prev.slice(-(MAX_UNDO_STEPS - 1)),
        { project: cloneProject(activeProject), repairMarks: curMarks },
      ]);
      setRedoStack([]);
      const draft = cloneProject(activeProject);
      if (draft.tracks.length > 0) {
        const ti = Math.max(0, Math.min(draft.tracks.length - 1, target.trackIndex));
        const tr = draft.tracks[ti];
        if (tr) {
          tr.notes = [
            ...tr.notes.filter((n) => !(n.start >= target.startSec && n.start <= target.endSec)),
            ...target.beforeNotes.map((n) => ({ ...n })),
          ].sort((a, b) => a.start - b.start || a.pitch - b.pitch);
          tr.control_changes = [
            ...(tr.control_changes ?? []).filter(
              (c) => !(c.time >= target.startSec && c.time <= target.endSec)
            ),
            ...target.beforeCcs.map((c) => ({ ...c })),
          ].sort((a, b) => a.time - b.time || a.number - b.number);
        }
      }
      const nextProj = recalcProjectStats(draft);
      const nextMarks = curMarks.filter((m) => m.id !== markId);
      repairMarksRef.current = nextMarks;
      setRepairMarks(nextMarks);
      setSelectedKeys(new Set());
      onCommittedRef.current(nextProj, true, null);
      schedulePersist(activeSongId, nextProj);
      return cloneRepairMark(target);
    },
    [schedulePersist]
  );

  const clearRepairMarks = useCallback(() => {
    repairMarksRef.current = [];
    setRepairMarks([]);
  }, []);

  const redo = useCallback(() => {
    const activeProject = latestProjectRef.current;
    const activeSongId = latestSongIdRef.current;
    if (!activeProject || !activeSongId || redoStack.length === 0) return;
    persistSeqRef.current += 1;
    const nextSnap = redoStack[redoStack.length - 1];
    const currentSnap: EditorHistorySnapshot = {
      project: cloneProject(activeProject),
      repairMarks: cloneRepairMarks(repairMarksRef.current),
    };
    const nextMarks = cloneRepairMarks(nextSnap.repairMarks);
    repairMarksRef.current = nextMarks;
    setRedoStack((s) => s.slice(0, -1));
    setUndoStack((s) => [...s.slice(-(MAX_UNDO_STEPS - 1)), currentSnap]);
    setRepairMarks(nextMarks);
    setSelectedKeys(new Set());
    onCommittedRef.current(nextSnap.project, true, null);
    schedulePersist(activeSongId, nextSnap.project);
  }, [redoStack, schedulePersist]);

  const deleteSelectedNotes = useCallback(() => {
    if (!project || selectedKeys.size === 0) return;
    commitMutation((draft) => {
      draft.tracks.forEach((tr, ti) => {
        tr.notes = tr.notes.filter((_, ni) => !selectedKeys.has(makeNoteKey(ti, ni)));
      });
    });
    setSelectedKeys(new Set());
  }, [project, selectedKeys, commitMutation]);

  const addNoteAt = useCallback(
    (startSec: number, pitch: number, durationSec = 0.25, velocity = 86, trackIdx = 0) => {
      if (!project || project.tracks.length === 0) return;
      const ti = Math.max(0, Math.min(project.tracks.length - 1, trackIdx));
      const tempo = project.tempo || 120;
      const snappedStart = snapTimeSec(startSec, snapGrid, tempo);
      const dur = Math.max(0.05, durationSec);
      const newNote: MidiNote = {
        start: snappedStart,
        end: snappedStart + dur,
        pitch: Math.max(21, Math.min(108, Math.round(pitch))),
        velocity: Math.max(1, Math.min(127, Math.round(velocity))),
        votes: 3,
        confidence: 1.0,
      };
      const addedRefs = new Set<MidiNote>([newNote]);
      commitMutation((draft) => {
        draft.tracks[ti].notes.push(newNote);
      }, true, addedRefs);
    },
    [project, snapGrid, commitMutation]
  );

  const addNoteWithRange = useCallback(
    (startSec: number, endSec: number, pitch: number, velocity = 86, trackIdx = 0) => {
      if (!project || project.tracks.length === 0) return;
      const ti = Math.max(0, Math.min(project.tracks.length - 1, trackIdx));
      const s = Math.max(0, Math.min(startSec, endSec));
      const e = Math.max(s + 0.04, Math.max(startSec, endSec));
      const newNote: MidiNote = {
        start: s,
        end: e,
        pitch: Math.max(21, Math.min(108, Math.round(pitch))),
        velocity: Math.max(1, Math.min(127, Math.round(velocity))),
        votes: 3,
        confidence: 1.0,
      };
      const addedRefs = new Set<MidiNote>([newNote]);
      commitMutation((draft) => {
        draft.tracks[ti].notes.push(newNote);
      }, true, addedRefs);
    },
    [project, commitMutation]
  );

  const duplicateSelectedNotes = useCallback(
    (deltaTimeSec = 0.25, deltaPitch = 0) => {
      if (!project || selectedKeys.size === 0) return;
      const clones = new Set<MidiNote>();
      commitMutation(
        (draft) => {
          draft.tracks.forEach((tr, ti) => {
            const added: MidiNote[] = [];
            tr.notes.forEach((n, ni) => {
              if (!selectedKeys.has(makeNoteKey(ti, ni))) return;
              const dur = Math.max(0.025, n.end - n.start);
              const nextStart = Math.max(0, n.start + deltaTimeSec);
              const copyNote: MidiNote = {
                ...n,
                start: nextStart,
                end: nextStart + dur,
                pitch: Math.max(21, Math.min(108, n.pitch + deltaPitch)),
              };
              added.push(copyNote);
              clones.add(copyNote);
            });
            if (added.length > 0) tr.notes.push(...added);
          });
        },
        true,
        clones
      );
    },
    [project, selectedKeys, commitMutation]
  );

  const selectAllNotes = useCallback(() => {
    if (!project) return;
    const all = new Set<string>();
    project.tracks.forEach((tr, ti) => {
      tr.notes.forEach((_, ni) => {
        all.add(makeNoteKey(ti, ni));
      });
    });
    setSelectedKeys(all);
  }, [project]);

  const clearSelection = useCallback(() => {
    setSelectedKeys(new Set());
  }, []);

  const nudgeSelectedNotes = useCallback(
    (deltaPitch: number, deltaTimeSec: number) => {
      if (!project || selectedKeys.size === 0) return;
      commitMutation((_draft, selectedRefs) => {
        for (const n of selectedRefs) {
          n.pitch = Math.max(21, Math.min(108, n.pitch + deltaPitch));
          const shift = Math.max(-n.start, deltaTimeSec);
          const dur = Math.max(0.02, n.end - n.start);
          n.start = Math.max(0, n.start + shift);
          n.end = n.start + dur;
        }
      });
    },
    [project, selectedKeys, commitMutation]
  );

  const replaceNotesLivePreview = useCallback(
    (
      updater: (draft: MidiProject, selectedRefs: Set<MidiNote>) => Set<MidiNote> | void,
      snapshotBefore: MidiProject
    ) => {
      if (!songId) return;
      persistSeqRef.current += 1;
      setUndoStack((prev) => [
        ...prev.slice(-(MAX_UNDO_STEPS - 1)),
        { project: cloneProject(snapshotBefore), repairMarks: cloneRepairMarks(repairMarksRef.current) },
      ]);
      setRedoStack([]);
      const draft = cloneProject(snapshotBefore);
      const selectedRefs = collectNoteRefs(draft, selectedKeys);
      const overrideSelection = updater(draft, selectedRefs);
      for (const tr of draft.tracks) {
        tr.notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
      }
      const nextProj = recalcProjectStats(draft);
      setSelectedKeys(resolveKeysFromRefs(nextProj, overrideSelection ?? selectedRefs));
      onCommittedRef.current(nextProj, true, null);
      schedulePersist(songId, nextProj);
    },
    [songId, selectedKeys, schedulePersist]
  );

  const replaceTrackCc64 = useCallback(
    (trackIdx: number, nextCc64: MidiControlChange[], snapshotBefore?: MidiProject) => {
      if (!project || !songId || trackIdx < 0 || trackIdx >= project.tracks.length) return;
      persistSeqRef.current += 1;
      const baseSnap = snapshotBefore ?? project;
      setUndoStack((prev) => [
        ...prev.slice(-(MAX_UNDO_STEPS - 1)),
        { project: cloneProject(baseSnap), repairMarks: cloneRepairMarks(repairMarksRef.current) },
      ]);
      setRedoStack([]);
      const draft = cloneProject(project);
      const tr = draft.tracks[trackIdx];
      if (!tr) return;
      const otherCcs = (tr.control_changes ?? []).filter((c) => c.number !== 64);
      const merged = [
        ...otherCcs,
        ...nextCc64.map((c) => ({
          time: Math.max(0, c.time),
          number: 64,
          value: Math.max(0, Math.min(127, Math.round(c.value))),
        })),
      ].sort((a, b) => a.time - b.time || a.number - b.number);
      tr.control_changes = merged;
      const nextProj = recalcProjectStats(draft);
      onCommittedRef.current(nextProj, true, null);
      schedulePersist(songId, nextProj);
    },
    [project, songId, schedulePersist]
  );

  const resetEdits = useCallback(async () => {
    if (!songId) return;
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    if (renderTimerRef.current !== null) {
      window.clearTimeout(renderTimerRef.current);
      renderTimerRef.current = null;
    }
    pendingPersistRef.current = null;
    pendingRenderSidRef.current = null;
    setSaving(true);
    persistSeqRef.current += 1;
    try {
      const res = await omipClient.resetMidiEdits(songId);
      setUndoStack([]);
      setRedoStack([]);
      repairMarksRef.current = [];
      setRepairMarks([]);
      setSelectedKeys(new Set());
      onCommittedRef.current(res.project, res.has_manual_edits, res.render_task ?? null);
    } catch (err) {
      onErrorRef.current(err instanceof Error ? err.message : "重置手改失败");
    } finally {
      setSaving(false);
    }
  }, [songId]);

  const setSelectedNotesHand = useCallback(
    (hand: "L" | "R") => {
      if (!project || selectedKeys.size === 0) return;
      commitMutation((draft) => {
        draft.tracks.forEach((tr, ti) => {
          tr.notes.forEach((n, ni) => {
            if (selectedKeys.has(makeNoteKey(ti, ni))) {
              n.hand = hand;
            }
          });
        });
      });
    },
    [project, selectedKeys, commitMutation]
  );

  const TRACK_PALETTE = ["#5b9dff", "#f5c451", "#34d399", "#fb923c", "#38bdf8", "#e87979"];

  const updateTrackMeta = useCallback(
    (
      trackIdx: number,
      patch: { name?: string; program?: number; is_drum?: boolean; color?: string }
    ) => {
      if (!project || trackIdx < 0 || trackIdx >= project.tracks.length) return;
      commitMutation((draft) => {
        const tr = draft.tracks[trackIdx];
        if (!tr) return;
        if (typeof patch.name === "string") {
          const trimmed = patch.name.trim();
          if (trimmed) tr.name = trimmed;
        }
        if (typeof patch.is_drum === "boolean") {
          tr.is_drum = patch.is_drum;
        }
        if (typeof patch.program === "number" && Number.isFinite(patch.program)) {
          tr.program = Math.max(0, Math.min(127, Math.round(patch.program)));
        }
        if (typeof patch.color === "string" && patch.color.trim()) {
          tr.color = patch.color.trim();
        }
      });
    },
    [project, commitMutation]
  );

  const transposeTrack = useCallback(
    (trackIdx: number, semitones: number) => {
      if (!project || trackIdx < 0 || trackIdx >= project.tracks.length || semitones === 0) return;
      commitMutation((draft) => {
        const tr = draft.tracks[trackIdx];
        if (!tr) return;
        for (const n of tr.notes) {
          n.pitch = Math.max(0, Math.min(127, Math.round(n.pitch + semitones)));
        }
      });
    },
    [project, commitMutation]
  );

  const addTrack = useCallback(
    (name?: string, program = 0, is_drum = false) => {
      if (!project) return;
      commitMutation((draft) => {
        const nextIdx = draft.tracks.length;
        const usedColors = new Set(draft.tracks.map((t) => t.color));
        const pickColor =
          TRACK_PALETTE.find((c) => !usedColors.has(c)) ??
          TRACK_PALETTE[nextIdx % TRACK_PALETTE.length];
        draft.tracks.push({
          name: (name && name.trim()) || `Track ${nextIdx + 1}`,
          program: Math.max(0, Math.min(127, Math.round(program))),
          is_drum: Boolean(is_drum),
          source: "manual_edit",
          color: is_drum ? "#e87979" : pickColor,
          notes: [],
          control_changes: [],
        });
      });
    },
    [project, commitMutation]
  );

  const deleteTrack = useCallback(
    (trackIdx: number) => {
      if (!project || project.tracks.length <= 1 || trackIdx < 0 || trackIdx >= project.tracks.length) {
        return;
      }
      commitMutation((draft) => {
        if (draft.tracks.length <= 1) return;
        draft.tracks.splice(trackIdx, 1);
      });
      setSelectedKeys(new Set());
    },
    [project, commitMutation]
  );

  const mergeTracksToPiano = useCallback(() => {
    if (!project || project.tracks.length <= 1) return;
    commitMutation(
      (draft) => {
        const melodicTracks = draft.tracks.filter((t) => !t.is_drum);
        const sourceTracks = melodicTracks.length > 0 ? melodicTracks : draft.tracks;
        const notes: MidiNote[] = [];
        const ccs: MidiControlChange[] = [];
        for (const tr of sourceTracks) {
          for (const n of tr.notes) {
            notes.push({ ...n });
          }
          for (const cc of tr.control_changes ?? []) {
            ccs.push({ ...cc });
          }
        }
        notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
        ccs.sort((a, b) => a.time - b.time || a.number - b.number);
        draft.tracks = [
          {
            name: "Piano",
            program: 0,
            is_drum: false,
            source: sourceTracks[0]?.source || "",
            color: "#5b9dff",
            notes,
            control_changes: ccs,
          },
        ];
      },
      true,
      new Set()
    );
  }, [project, commitMutation]);

  return {
    toolMode,
    setToolMode,
    editSubTool,
    setEditSubTool,
    snapGrid,
    setSnapGrid,
    selectedKeys,
    setSelectedKeys,
    canUndo: undoStack.length > 0,
    canRedo: redoStack.length > 0,
    repairMarks,
    hasManualEdits,
    saving,
    savedRevision,
    flushPendingPersist,
    undo,
    redo,
    applyExternalProject,
    rollbackRegionRepairMark,
    clearRepairMarks,
    deleteSelectedNotes,
    addNoteAt,
    addNoteWithRange,
    duplicateSelectedNotes,
    selectAllNotes,
    clearSelection,
    nudgeSelectedNotes,
    setSelectedNotesHand,
    updateTrackMeta,
    transposeTrack,
    addTrack,
    deleteTrack,
    mergeTracksToPiano,
    replaceTrackCc64,
    replaceNotesLivePreview,
    resetEdits,
    cloneProject,
  };
}
