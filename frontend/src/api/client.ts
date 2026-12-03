import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open as dialogOpen, save as dialogSave } from "@tauri-apps/plugin-dialog";
import type {
  AppSettings,
  CacheStats,
  ModelInfo,
  MuScriptorStatus,
  MuScriptorTestResult,
  PostprocessParams,
  SongMidiResponse,
  SongSourcesResponse,
  SongSummary,
  SoundfontValidateResult,
  SystemInfo,
  TaskRecord,
  UpdateCheckResult,
  UpdatePrepareResult,
  UpdateStatusResult,
  WsEvent,
} from "../types/api";

export interface BackendConnection {
  port: number;
  token: string;
}

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

function normalizeTaskStatus(rawStatus: unknown): TaskRecord["status"] {
  const s = String(rawStatus ?? "")
    .trim()
    .toLowerCase();
  if (s === "running") return "running";
  if (s === "done" || s === "succeeded" || s === "completed" || s === "finished") {
    return "succeeded";
  }
  if (s === "failed" || s === "error") return "failed";
  if (s === "cancelled" || s === "canceled") return "cancelled";
  return "queued";
}

export function normalizeTask(raw: unknown): TaskRecord {
  const obj = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const meta =
    obj.meta && typeof obj.meta === "object" ? (obj.meta as Record<string, unknown>) : {};
  const rawState = obj.status ?? obj.state ?? "pending";
  const status = normalizeTaskStatus(rawState);
  const progressRaw = Number(obj.progress ?? 0);
  const progress =
    status === "succeeded"
      ? 1
      : Number.isFinite(progressRaw)
        ? Math.max(0, Math.min(1, progressRaw))
        : 0;
  const metaSongId = typeof meta.song_id === "string" ? meta.song_id : undefined;
  const topSongId = typeof obj.song_id === "string" ? obj.song_id : undefined;
  const title =
    (typeof obj.title === "string" && obj.title.trim()) ||
    (typeof obj.label === "string" && obj.label.trim()) ||
    (typeof obj.kind === "string" && obj.kind.trim()) ||
    "后台任务";

  return {
    id: String(obj.id ?? ""),
    kind: String(obj.kind ?? "task"),
    title,
    label: typeof obj.label === "string" ? obj.label : title,
    song_id: topSongId ?? metaSongId ?? null,
    status,
    progress,
    stage: typeof obj.stage === "string" ? obj.stage : "",
    message: typeof obj.message === "string" ? obj.message : "",
    error: typeof obj.error === "string" ? obj.error : null,
    duration: typeof obj.duration === "number" ? obj.duration : null,
    key: typeof obj.key === "string" ? obj.key : undefined,
    meta,
    created_at: typeof obj.created_at === "number" ? obj.created_at : undefined,
    updated_at:
      typeof obj.updated_at === "number"
        ? obj.updated_at
        : typeof obj.finished_at === "number"
          ? obj.finished_at
          : undefined,
    finished_at: typeof obj.finished_at === "number" ? obj.finished_at : null,
  };
}

class OmipClient {
  private conn: BackendConnection | null = null;
  private listeners = new Set<(c: BackendConnection) => void>();
  private tauriListenerBound = false;

  async init(): Promise<BackendConnection> {
    if (isTauriRuntime()) {
      const cfg = await invoke<BackendConnection>("get_backend_config");
      this.setConnection(cfg);
      if (!this.tauriListenerBound) {
        this.tauriListenerBound = true;
        await listen<BackendConnection>("backend-reconnected", (ev) => {
          this.setConnection(ev.payload);
        });
      }
      return cfg;
    }

    // 浏览器单独开发调试回退模式：允许从 URL 参数或 localStorage 读取
    const params = new URLSearchParams(window.location.search);
    const port = Number(params.get("port") || localStorage.getItem("omip_dev_port") || "8765");
    const token = params.get("token") || localStorage.getItem("omip_dev_token") || "";
    const cfg = { port, token };
    this.setConnection(cfg);
    return cfg;
  }

  setConnection(cfg: BackendConnection): void {
    this.conn = cfg;
    this.listeners.forEach((cb) => cb(cfg));
  }

  onConnectionChange(cb: (c: BackendConnection) => void): () => void {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  }

  get baseUrl(): string {
    if (!this.conn) throw new Error("后端尚未就绪");
    return `http://127.0.0.1:${this.conn.port}`;
  }

  mediaUrl(relativeOrFull: string | null | undefined): string {
    if (!relativeOrFull) return "";
    if (/^https?:\/\//i.test(relativeOrFull)) return relativeOrFull;
    return `${this.baseUrl}${relativeOrFull}`;
  }

  async request<T>(path: string, init?: RequestInit): Promise<T> {
    if (!this.conn) await this.init();
    const headers = new Headers(init?.headers ?? {});
    if (this.conn?.token) {
      headers.set("Authorization", `Bearer ${this.conn.token}`);
    }
    if (init?.body && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    const resp = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers,
    });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const data = (await resp.json()) as { detail?: string; message?: string };
        detail = data.detail || data.message || detail;
      } catch {
        const txt = await resp.text();
        if (txt) detail = txt;
      }
      throw new Error(detail);
    }
    if (resp.status === 204) return undefined as T;
    return (await resp.json()) as T;
  }

  connectWs(
    onEvent: (ev: WsEvent) => void,
    onStatus?: (connected: boolean) => void
  ): () => void {
    let closedByCaller = false;
    let ws: WebSocket | null = null;
    let wsGen = 0;
    let pingTimer: number | null = null;
    let reconnectTimer: number | null = null;

    const cleanupTimers = () => {
      if (pingTimer !== null) window.clearInterval(pingTimer);
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      pingTimer = null;
      reconnectTimer = null;
    };

    const connect = () => {
      if (closedByCaller || !this.conn) return;
      cleanupTimers();
      const gen = ++wsGen;
      const sock = new WebSocket(`ws://127.0.0.1:${this.conn.port}/ws`);
      ws = sock;

      sock.onopen = () => {
        if (gen !== wsGen || !this.conn) return;
        // 严禁 URL query 暴露 token，首帧 JSON 完成鉴权
        sock.send(JSON.stringify({ type: "auth", token: this.conn.token }));
        pingTimer = window.setInterval(() => {
          if (gen === wsGen && sock.readyState === WebSocket.OPEN) {
            sock.send("ping");
          }
        }, 15000);
      };

      sock.onmessage = (msg) => {
        if (gen !== wsGen) return;
        try {
          const rawEv = JSON.parse(msg.data) as Record<string, unknown>;
          if (rawEv.type === "auth_ok") {
            onStatus?.(true);
            const rawTasks = Array.isArray(rawEv.tasks) ? rawEv.tasks : [];
            onEvent({
              type: "auth_ok",
              tasks: rawTasks.map(normalizeTask),
            });
            return;
          }
          if (
            rawEv.type === "task_added" ||
            rawEv.type === "task_updated" ||
            rawEv.type === "task_finished"
          ) {
            onEvent({
              type: rawEv.type,
              task: normalizeTask(rawEv.task),
            });
            return;
          }
          onEvent(rawEv as WsEvent);
        } catch {
          // 忽略异常消息
        }
      };

      sock.onclose = () => {
        if (gen !== wsGen) return;
        onStatus?.(false);
        cleanupTimers();
        if (!closedByCaller) {
          reconnectTimer = window.setTimeout(connect, 1200);
        }
      };

      sock.onerror = () => {
        if (gen !== wsGen) return;
        sock.close();
      };
    };

    const unsubConn = this.onConnectionChange(() => {
      cleanupTimers();
      wsGen++;
      const prev = ws;
      ws = null;
      prev?.close();
      if (!closedByCaller) {
        reconnectTimer = window.setTimeout(connect, 250);
      }
    });

    connect();

    return () => {
      closedByCaller = true;
      wsGen++;
      unsubConn();
      cleanupTimers();
      const prev = ws;
      ws = null;
      prev?.close();
    };
  }

  // ── 业务 REST API ──
  getSystemInfo(): Promise<SystemInfo> {
    return this.request<SystemInfo>("/api/system/info");
  }

  listSongs(): Promise<{ songs: SongSummary[] }> {
    return this.request<{ songs: SongSummary[] }>("/api/songs");
  }

  importSongs(paths: string[]): Promise<{ songs: SongSummary[] }> {
    return this.request<{ songs: SongSummary[] }>("/api/songs/import", {
      method: "POST",
      body: JSON.stringify({ paths }),
    });
  }

  deleteSong(songId: string): Promise<{ ok: boolean }> {
    return this.request<{ ok: boolean }>(`/api/songs/${encodeURIComponent(songId)}`, {
      method: "DELETE",
    });
  }

  getWaveform(songId: string, buckets = 1200): Promise<{ song_id: string; peaks: [number, number][] }> {
    return this.request(`/api/songs/${encodeURIComponent(songId)}/waveform?buckets=${buckets}`);
  }

  getStemsWaveform(
    songId: string,
    keys: string[],
    buckets = 320
  ): Promise<{ song_id: string; keys: string[]; duration: number; peaks: [number, number][] }> {
    const q = new URLSearchParams({ keys: keys.join(","), buckets: String(buckets) });
    return this.request(`/api/songs/${encodeURIComponent(songId)}/stems/waveform?${q.toString()}`);
  }

  getSources(songId: string): Promise<SongSourcesResponse> {
    return this.request(`/api/songs/${encodeURIComponent(songId)}/sources`);
  }

  updateBpm(songId: string, payload: { bpm?: number; detect?: boolean }): Promise<SongSummary> {
    return this.request(`/api/songs/${encodeURIComponent(songId)}/bpm`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  async separateSong(songId: string, modelKey: string, device?: string): Promise<{ task: TaskRecord }> {
    const res = await this.request<{ task: unknown }>(`/api/songs/${encodeURIComponent(songId)}/separate`, {
      method: "POST",
      body: JSON.stringify({ model_key: modelKey, device }),
    });
    return { task: normalizeTask(res.task) };
  }

  async transcribeSong(
    songId: string,
    payload: {
      engine: string;
      source: string;
      device?: string;
      segment_hop?: number;
      muscriptor_instruments?: string[];
    }
  ): Promise<{ task: TaskRecord }> {
    const res = await this.request<{ task: unknown }>(`/api/songs/${encodeURIComponent(songId)}/transcribe`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    return { task: normalizeTask(res.task) };
  }

  getMidi(songId: string): Promise<SongMidiResponse> {
    return this.request(`/api/songs/${encodeURIComponent(songId)}/midi`);
  }

  async applyPostprocess(
    songId: string,
    params: PostprocessParams
  ): Promise<{
    song_id: string;
    note_count: number;
    project: SongMidiResponse["project"];
    render_task?: TaskRecord | null;
  }> {
    const res = await this.request<{
      song_id: string;
      note_count: number;
      project: SongMidiResponse["project"];
      render_task?: unknown;
    }>(`/api/songs/${encodeURIComponent(songId)}/postprocess`, {
      method: "POST",
      body: JSON.stringify(params),
    });
    return {
      song_id: res.song_id,
      note_count: res.note_count,
      project: res.project,
      render_task: res.render_task ? normalizeTask(res.render_task) : null,
    };
  }

  async renderSongMidi(songId: string, soundfont?: string): Promise<{ task: TaskRecord }> {
    const res = await this.request<{ task: unknown }>(`/api/songs/${encodeURIComponent(songId)}/render`, {
      method: "POST",
      body: JSON.stringify({ soundfont }),
    });
    return { task: normalizeTask(res.task) };
  }

  exportMidi(songId: string, outPath: string, merged: boolean): Promise<{ ok: boolean; path: string; note_count: number }> {
    return this.request(`/api/songs/${encodeURIComponent(songId)}/export/midi`, {
      method: "POST",
      body: JSON.stringify({ out_path: outPath, merged }),
    });
  }

  exportStem(songId: string, stemKey: string, outPath: string): Promise<{ ok: boolean; path: string }> {
    return this.request(`/api/songs/${encodeURIComponent(songId)}/export/stem`, {
      method: "POST",
      body: JSON.stringify({ stem_key: stemKey, out_path: outPath }),
    });
  }

  async listTasks(): Promise<{ tasks: TaskRecord[] }> {
    const res = await this.request<{ tasks: unknown[] }>("/api/tasks");
    return { tasks: Array.isArray(res.tasks) ? res.tasks.map(normalizeTask) : [] };
  }

  cancelTask(taskId: string): Promise<{ ok: boolean }> {
    return this.request(`/api/tasks/${encodeURIComponent(taskId)}/cancel`, { method: "POST" });
  }

  clearTasks(): Promise<{ ok: boolean }> {
    return this.request("/api/tasks/clear", { method: "POST" });
  }

  listModels(): Promise<{ models: ModelInfo[]; model_dir: string }> {
    return this.request("/api/models");
  }

  async downloadModel(key: string): Promise<{ task: TaskRecord }> {
    const res = await this.request<{ task: unknown }>(`/api/models/${encodeURIComponent(key)}/download`, {
      method: "POST",
    });
    return { task: normalizeTask(res.task) };
  }

  cancelModelDownload(key: string): Promise<{ ok: boolean }> {
    return this.request(`/api/models/${encodeURIComponent(key)}/cancel`, { method: "POST" });
  }

  deleteModel(key: string): Promise<{ ok: boolean }> {
    return this.request(`/api/models/${encodeURIComponent(key)}`, { method: "DELETE" });
  }

  async downloadBundle(): Promise<{ task: TaskRecord }> {
    const res = await this.request<{ task: unknown }>("/api/models/bundle/download", { method: "POST" });
    return { task: normalizeTask(res.task) };
  }

  getMuScriptorStatus(): Promise<MuScriptorStatus> {
    return this.request("/api/muscriptor/status");
  }

  saveMuScriptorToken(token: string): Promise<{ ok: boolean; has_token: boolean }> {
    return this.request("/api/muscriptor/token", {
      method: "POST",
      body: JSON.stringify({ token }),
    });
  }

  deleteMuScriptorToken(): Promise<{ ok: boolean }> {
    return this.request("/api/muscriptor/token", { method: "DELETE" });
  }

  testMuScriptorToken(token?: string): Promise<MuScriptorTestResult> {
    return this.request("/api/muscriptor/test", {
      method: "POST",
      body: JSON.stringify({ token: token ?? null }),
    });
  }

  async installMuScriptorRuntime(): Promise<{ task: TaskRecord }> {
    const res = await this.request<{ task: unknown }>("/api/muscriptor/install-runtime", {
      method: "POST",
    });
    return { task: normalizeTask(res.task) };
  }

  getSettings(): Promise<AppSettings> {
    return this.request("/api/settings");
  }

  saveSettings(patch: Partial<AppSettings>): Promise<AppSettings> {
    return this.request("/api/settings", {
      method: "PUT",
      body: JSON.stringify(patch),
    });
  }

  getCacheStats(): Promise<CacheStats> {
    return this.request("/api/cache");
  }

  cleanCache(categories?: string[]): Promise<{
    ok: boolean;
    removed_bytes: number;
    removed_human: string;
    removed_count: number;
    stats: CacheStats;
  }> {
    return this.request("/api/cache/clean", {
      method: "POST",
      body: JSON.stringify({ categories }),
    });
  }

  validateSoundfont(path: string): Promise<SoundfontValidateResult> {
    return this.request("/api/soundfont/validate", {
      method: "POST",
      body: JSON.stringify({ path }),
    });
  }

  checkUpdate(): Promise<UpdateCheckResult> {
    return this.request("/api/updater/check");
  }

  async downloadUpdate(): Promise<{ task: TaskRecord }> {
    const res = await this.request<{ task: unknown }>("/api/updater/download", { method: "POST" });
    return { task: normalizeTask(res.task) };
  }

  getUpdateStatus(): Promise<UpdateStatusResult> {
    return this.request("/api/updater/status");
  }

  prepareUpdate(): Promise<UpdatePrepareResult> {
    return this.request("/api/updater/prepare", { method: "POST" });
  }

  // ── Tauri 原生桌面能力 ──
  async openExternalUrl(url: string): Promise<void> {
    const trimmed = url.trim();
    if (!trimmed) return;
    if (isTauriRuntime()) {
      await invoke("open_external_url", { url: trimmed });
      return;
    }
    window.open(trimmed, "_blank", "noopener,noreferrer");
  }

  async pickAudioFiles(): Promise<string[]> {
    if (!isTauriRuntime()) return [];
    const selected = await dialogOpen({
      title: "选择音频文件",
      multiple: true,
      filters: [
        {
          name: "音频文件",
          extensions: ["mp3", "wav", "flac", "m4a", "ogg", "aac", "wma", "opus"],
        },
      ],
    });
    if (!selected) return [];
    return Array.isArray(selected) ? selected : [selected];
  }

  async pickDirectory(title = "选择目录", defaultPath?: string): Promise<string | null> {
    if (!isTauriRuntime()) return null;
    const selected = await dialogOpen({
      title,
      directory: true,
      multiple: false,
      defaultPath,
    });
    return typeof selected === "string" ? selected : null;
  }

  async pickSoundfontFile(defaultPath?: string): Promise<string | null> {
    if (!isTauriRuntime()) return null;
    const selected = await dialogOpen({
      title: "选择 SoundFont 音色库 (.sf2 / .sf3)",
      multiple: false,
      defaultPath,
      filters: [{ name: "SoundFont 音色库", extensions: ["sf2", "sf3"] }],
    });
    return typeof selected === "string" ? selected : null;
  }

  async pickSavePath(defaultFileName: string, filterName: string, extensions: string[]): Promise<string | null> {
    if (!isTauriRuntime()) return null;
    const selected = await dialogSave({
      title: "保存文件",
      defaultPath: defaultFileName,
      filters: [{ name: filterName, extensions }],
    });
    return selected ?? null;
  }

  async forceKillAndRestartBackend(): Promise<BackendConnection | null> {
    if (!isTauriRuntime()) return null;
    const cfg = await invoke<BackendConnection>("force_kill_and_restart_backend");
    this.setConnection(cfg);
    return cfg;
  }

  async launchSilentUpdate(installerPath: string): Promise<void> {
    if (!isTauriRuntime()) {
      throw new Error("请在桌面客户端中执行一键静默更新");
    }
    await invoke("launch_silent_update", { installerPath });
  }
}

export const omipClient = new OmipClient();
export { isTauriRuntime };
