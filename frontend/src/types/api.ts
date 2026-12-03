export interface GpuTierInfo {
  tier?: string;
  label?: string;
  detail?: string;
  [key: string]: unknown;
}

export interface GpuInfo {
  available: boolean;
  name: string;
  total_mib: number;
  used_mib: number;
  torch_allocated_mib: number;
  torch_reserved_mib: number;
  summary: string;
  tier: string | GpuTierInfo;
}

export interface TranscriberOption {
  key: string;
  name: string;
}

export interface SeparationModelOption {
  key: string;
  label: string;
  backend: string;
  min_tier: string;
}

export interface SystemInfo {
  version: string;
  cpu_name?: string;
  gpu: GpuInfo;
  bundle: {
    recommended_models?: string[];
    description?: string;
    total_bytes?: number;
    [key: string]: unknown;
  };
  transcribers: TranscriberOption[];
  separation_models: SeparationModelOption[];
  is_dev_git: boolean;
}

export interface StemSummary {
  key: string;
  name: string;
  path: string;
  duration: number;
  sample_rate: number;
  channels: number;
  peak_rms: number;
  media_url: string;
}

export interface SongSummary {
  id: string;
  path: string;
  name: string;
  duration: number;
  sample_rate: number;
  channels: number;
  media_url: string;
  bpm_detected: number | null;
  bpm_confidence: number | null;
  bpm_alternatives: number[];
  bpm_user: number | null;
  sep_model: string | null;
  stems: StemSummary[];
  has_midi: boolean;
  note_count: number;
  rendered_url: string | null;
  transcribe_engine: string | null;
  transcribe_source: string | null;
  status: string;
}

export interface MidiNote {
  start: number;
  end: number;
  pitch: number;
  velocity: number;
}

export interface MidiControlChange {
  time: number;
  number: number;
  value: number;
}

export interface MidiTrack {
  name: string;
  program: number;
  is_drum: boolean;
  source: string;
  color: string;
  notes: MidiNote[];
  control_changes: MidiControlChange[];
}

export interface MidiProject {
  name: string;
  tempo: number;
  ticks_per_beat: number;
  duration: number;
  note_count: number;
  tracks: MidiTrack[];
}

export interface PostprocessParams {
  remove_short: boolean;
  min_note_duration: number;
  merge_overlaps: boolean;
  merge_gap: number;
  normalize_velocity: boolean;
  target_velocity: number;
  velocity_floor: number;
  quantize: boolean;
  quantize_grid: string | number;
  min_pitch: number;
  max_pitch: number;
  prune_ghost_tracks: boolean;
}

export interface SongMidiResponse {
  song_id: string;
  engine: string | null;
  source: string | null;
  postprocess_params: PostprocessParams;
  project: MidiProject;
}

export interface StemPianoDiagnosis {
  kind: "solo_piano" | "piano_empty" | "piano_leaked_mixed" | "piano_clean_mixed" | "unknown";
  piano_share: number;
  other_share: number;
  non_po_share: number;
  other_in_po_share: number;
  recommended_stem_source: string;
  summary: string;
}

export interface SongSourcesResponse {
  allowed: string[];
  recommended: string;
  note: string;
  diagnosis?: StemPianoDiagnosis;
}

export interface TaskRecord {
  id: string;
  kind: string;
  title: string;
  label?: string;
  song_id?: string | null;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  progress: number;
  stage: string;
  message: string;
  error?: string | null;
  duration?: number | null;
  key?: string;
  meta?: Record<string, unknown>;
  created_at?: number;
  updated_at?: number;
  finished_at?: number | null;
}

export interface ModelFileEntry {
  filename?: string;
  size?: number;
  ready?: boolean;
  [key: string]: unknown;
}

export interface ModelInfo {
  key: string;
  label?: string;
  min_tier: string;
  ready: boolean;
  total_bytes: number;
  partial_bytes: number;
  requires_token: boolean;
  license: string;
  note: string;
  package_installed?: boolean;
  files: ModelFileEntry[];
}

export interface MuScriptorStatus {
  repo_id: string;
  license: string;
  non_commercial_only: boolean;
  has_token: boolean;
  package_installed: boolean;
  weights_ready: boolean;
  weights_reason: string;
  cache_dir: string;
}

export interface MuScriptorTestResult {
  ok: boolean;
  code: number;
  message: string;
  endpoint: string;
}

export interface AdvancedTranscribeParams {
  onset_threshold: number;
  frame_threshold: number;
  minimum_note_length: number;
  segment_size: number;
  segment_hop: number;
  discard_second_half: boolean;
  merge_incomplete: boolean;
}

export interface SoundfontValidateResult {
  ok: boolean;
  message: string;
  resolved_path: string;
}

export interface AppSettings {
  model_dir: string;
  output_dir?: string;
  device?: "auto" | "cuda" | "cpu" | string;
  separation_model: string;
  transcription_engine: string;
  update_source_url: string;
  auto_check_update?: boolean;
  disable_animations?: boolean;
  theme?: "dark";
  soundfont: string;
  default_soundfont?: string;
  advanced_transcribe?: AdvancedTranscribeParams;
  has_hf_token?: boolean;
  [key: string]: unknown;
}

export interface CacheCategory {
  key: string;
  label: string;
  size: number;
  human: string;
  count: number;
}

export interface CacheStats {
  total_bytes: number;
  total_human: string;
  categories: CacheCategory[];
}

export interface UpdateCheckResult {
  available: boolean;
  current_version: string;
  latest_version: string;
  download_url: string;
  sha256: string;
  notes: string;
  signature_valid: boolean;
}

export interface UpdatePrepareResult {
  ready: boolean;
  installer_path: string;
  pid: number;
}

export interface UpdateStatusResult {
  ready: boolean;
  installer_path: string | null;
  version: string | null;
}

export type WsEvent =
  | { type: "auth_ok"; tasks: TaskRecord[] }
  | { type: "task_added"; task: TaskRecord }
  | { type: "task_updated"; task: TaskRecord }
  | { type: "task_finished"; task: TaskRecord }
  | { type: "task_rejected"; reason: string; title?: string }
  | { type: "log_message"; level: string; message: string; ts?: number }
  | { type: "pong" };
