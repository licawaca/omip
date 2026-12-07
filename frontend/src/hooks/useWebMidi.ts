import { useCallback, useEffect, useRef, useState } from "react";
import { previewMidiNote } from "../utils/notePreviewSynth";

export interface MidiInputDeviceInfo {
  id: string;
  name: string;
  manufacturer: string;
  state: string;
}

export interface UseWebMidiOptions {
  enabled?: boolean;
  localMonitor?: boolean;
  onNoteOn?: (pitch: number, velocity: number, ts: number) => void;
  onNoteOff?: (pitch: number, ts: number) => void;
}

// 电脑键盘模拟两八度钢琴琴键（Z..M = C4..B4, Q..I = C5..C6）
const KEYBOARD_PITCH_MAP: Record<string, number> = {
  z: 60, s: 61, x: 62, d: 63, c: 64, v: 65, g: 66, b: 67, h: 68, n: 69, j: 70, m: 71,
  q: 72, "2": 73, w: 74, "3": 75, e: 76, r: 77, "5": 78, t: 79, "6": 80, y: 81, "7": 82, u: 83, i: 84,
};

export function useWebMidi({
  enabled = true,
  localMonitor = true,
  onNoteOn,
  onNoteOff,
}: UseWebMidiOptions = {}) {
  const [supported] = useState<boolean>(
    () => typeof navigator !== "undefined" && typeof navigator.requestMIDIAccess === "function"
  );
  const [permissionError, setPermissionError] = useState<string | null>(null);
  const [devices, setDevices] = useState<MidiInputDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("all");
  const [keyboardSim, setKeyboardSim] = useState<boolean>(false);
  const [activePitches, setActivePitches] = useState<Set<number>>(() => new Set());
  const [sustainPedal, setSustainPedal] = useState<boolean>(false);

  const selectedDevRef = useRef(selectedDeviceId);
  selectedDevRef.current = selectedDeviceId;
  const localMonRef = useRef(localMonitor);
  localMonRef.current = localMonitor;
  const onNoteOnRef = useRef(onNoteOn);
  onNoteOnRef.current = onNoteOn;
  const onNoteOffRef = useRef(onNoteOff);
  onNoteOffRef.current = onNoteOff;

  const triggerNoteOn = useCallback((pitch: number, velocity: number) => {
    if (pitch < 21 || pitch > 108) return;
    setActivePitches((prev) => {
      if (prev.has(pitch)) return prev;
      const next = new Set(prev);
      next.add(pitch);
      return next;
    });
    if (localMonRef.current) {
      previewMidiNote(pitch, velocity, 0.32);
    }
    onNoteOnRef.current?.(pitch, velocity, performance.now());
  }, []);

  const triggerNoteOff = useCallback((pitch: number) => {
    if (pitch < 21 || pitch > 108) return;
    setActivePitches((prev) => {
      if (!prev.has(pitch)) return prev;
      const next = new Set(prev);
      next.delete(pitch);
      return next;
    });
    onNoteOffRef.current?.(pitch, performance.now());
  }, []);

  // 真实 USB / 蓝牙 WebMIDI 设备绑定与热插拔监听
  useEffect(() => {
    if (!enabled || !supported) return;
    let disposed = false;
    let midiAccess: MIDIAccess | null = null;
    const boundInputs = new Map<string, MIDIInput>();

    const handleMessage = (ev: MIDIMessageEvent, devId: string) => {
      if (selectedDevRef.current !== "all" && selectedDevRef.current !== devId) return;
      const data = ev.data;
      if (!data || data.length < 2) return;
      const status = data[0] & 0xf0;
      const d1 = data[1];
      const d2 = data.length > 2 ? data[2] : 0;

      if (status === 0x90 && d2 > 0) {
        triggerNoteOn(d1, d2);
      } else if (status === 0x80 || (status === 0x90 && d2 === 0)) {
        triggerNoteOff(d1);
      } else if (status === 0xb0 && d1 === 64) {
        setSustainPedal(d2 >= 64);
      }
    };

    const syncDevices = () => {
      if (!midiAccess || disposed) return;
      const list: MidiInputDeviceInfo[] = [];
      for (const old of boundInputs.values()) {
        old.onmidimessage = null;
      }
      boundInputs.clear();
      midiAccess.inputs.forEach((inp) => {
        list.push({
          id: inp.id,
          name: inp.name || `MIDI 设备 (${inp.id.slice(0, 6)})`,
          manufacturer: inp.manufacturer || "",
          state: inp.state,
        });
        inp.onmidimessage = (e) => handleMessage(e, inp.id);
        boundInputs.set(inp.id, inp);
      });
      setDevices(list);
    };

    void navigator
      .requestMIDIAccess({ sysex: false })
      .then((acc) => {
        if (disposed) return;
        midiAccess = acc;
        setPermissionError(null);
        syncDevices();
        acc.onstatechange = () => syncDevices();
      })
      .catch((err) => {
        if (!disposed) {
          setPermissionError(err instanceof Error ? err.message : "WebMIDI 访问受限");
        }
      });

    return () => {
      disposed = true;
      for (const inp of boundInputs.values()) {
        inp.onmidimessage = null;
      }
      boundInputs.clear();
      if (midiAccess) {
        midiAccess.onstatechange = null;
      }
    };
  }, [enabled, supported, triggerNoteOn, triggerNoteOff]);

  // 可选电脑键盘模拟输入（无硬件琴也能直接体验 Wait Mode 跟弹）
  useEffect(() => {
    if (!enabled || !keyboardSim) return;
    const heldKeys = new Set<string>();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      const tgt = e.target as HTMLElement | null;
      if (tgt && (tgt.tagName === "INPUT" || tgt.tagName === "TEXTAREA" || tgt.tagName === "SELECT")) {
        return;
      }
      const p = KEYBOARD_PITCH_MAP[e.key.toLowerCase()];
      if (!p) return;
      e.preventDefault();
      if (heldKeys.has(e.key.toLowerCase())) return;
      heldKeys.add(e.key.toLowerCase());
      triggerNoteOn(p, 96);
    };

    const onKeyUp = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase();
      const p = KEYBOARD_PITCH_MAP[k];
      if (!p) return;
      heldKeys.delete(k);
      triggerNoteOff(p);
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      for (const k of heldKeys) {
        const p = KEYBOARD_PITCH_MAP[k];
        if (p) triggerNoteOff(p);
      }
    };
  }, [enabled, keyboardSim, triggerNoteOn, triggerNoteOff]);

  return {
    supported,
    permissionError,
    devices,
    selectedDeviceId,
    setSelectedDeviceId,
    keyboardSim,
    setKeyboardSim,
    activePitches,
    sustainPedal,
    connectedCount: devices.filter((d) => d.state === "connected").length,
  };
}
