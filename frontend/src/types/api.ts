export interface GpuTierInfo {
  tier?: string;
  label?: string;
  detail?: string;
  [key: string]: unknown;
}

export interface GpuInfo {
  available: boolean;
  backend?: "cuda" | "rocm" | "xpu" | "cpu" | string;
  name: string;
  total_mib: number;
  used_mib: number;
  torch_allocated_mib: number;
  torch_reserved_mib: number;
  summary: string;
  tier: string | GpuTierInfo;
  legacy_amd_gpu?: string;
  vulkan_available?: boolean;
}

export interface TranscriberOption {
  key: string;
  name: string;
  tier?: string;
}

export interface SeparationModelOption {
  key: string;
  label: string;
  short_label?: string;
  backend: string;
  min_tier: string;
  tier?: string;
}

export interface MuScriptorInstrumentOption {
  key: string;
  label: string;
  program: number;
  is_drum: boolean;
}

export interface FfmpegStatus {
  available: boolean;
  ffmpeg_path: string;
  ffprobe_path: string;
  source: "user" | "bundled" | "system" | "missing" | string;
  version: string;
  install_dir: string;
  license?: string;
}

export interface GgufVariantStatus {
  variant: "small" | "medium" | "large" | string;
  key: string;
  min_tier: string;
  ready: boolean;
  path: string;
  size_bytes: number;
}

export interface MuScriptorGgufStatus {
  binary_found: boolean;
  binary_path: string;
  vulkan_available: boolean;
  variants: GgufVariantStatus[];
  any_weight_ready: boolean;
}

export interface BatchProcessReq {
  song_ids: string[];
  mode: "separate" | "transcribe" | "separate_and_transcribe";
  sep_model?: string;
  engine: string;
  source?: string;
  device?: string;
  muscriptor_instruments?: string[];
  gguf_variant?: string;
  gguf_resume?: boolean;
  dereverb?: boolean;
  run_musical_analysis?: boolean;
  low_vram_safe?: boolean;
  auto_per_song?: boolean;
}

export interface EtaCalibrationEntry {
  rtf: number;
  count: number;
}

export interface SystemRamInfo {
  total_gib: number;
  free_gib: number;
}

export interface SystemInfo {
  version: string;
  cpu_name?: string;
  ram?: SystemRamInfo;
  device_bucket?: string;
  eta_calibration?: Record<string, EtaCalibrationEntry>;
  gpu: GpuInfo;
  bundle: {
    recommended_models?: string[];
    description?: string;
    total_bytes?: number;
    [key: string]: unknown;
  };
  transcribers: TranscriberOption[];
  separation_models: SeparationModelOption[];
  muscriptor_instruments?: MuScriptorInstrumentOption[];
  ffmpeg?: FfmpegStatus;
  muscriptor_gguf?: MuScriptorGgufStatus;
  ensemble_ultra?: {
    ready: boolean;
    base_ready: string[];
    selected_muscriptor: string | null;
    priority: string[];
  };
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
  sep_dereverb?: boolean;
  stems: StemSummary[];
  has_midi: boolean;
  note_count: number;
  has_manual_edits?: boolean;
  is_midi_only?: boolean;
  rendered_url: string | null;
  backing_url?: string | null;
  has_piano_stem?: boolean;
  hand_render_mode?: "both" | "right" | "left" | string;
  has_hand_split?: boolean;
  chord_count?: number;
  time_signature?: string;
  transcribe_engine: string | null;
  transcribe_source: string | null;
  status: string;
}

export interface TempoEvent {
  time: number;
  bpm: number;
}

export interface TimeSignatureEvent {
  time: number;
  numerator: number;
  denominator: number;
}

export interface ChordEvent {
  start: number;
  end: number;
  symbol: string;
  root: string;
  quality: string;
  bass: string;
}

export interface MidiNote {
  start: number;
  end: number;
  pitch: number;
  velocity: number;
  votes?: number;
  confidence?: number;
  hand?: "L" | "R" | "" | string;
  finger?: number;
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
  tempo_map?: TempoEvent[];
  time_signatures?: TimeSignatureEvent[];
  beats?: number[];
  downbeats?: number[];
  chords?: ChordEvent[];
  tracks: MidiTrack[];
}

export interface PlayableArrangeParams {
  preset: string;
  min_pitch?: number;
  max_pitch?: number;
  max_hand_span?: number;
  max_polyphony_per_hand?: number;
  keep_melody_bass_skeleton?: boolean;
  simplify_trills_ms?: number;
  preserve_pedal?: boolean;
  split_hands_tracks?: boolean;
}

export interface PlayableArrangeStats {
  preset: string;
  min_pitch: number;
  max_pitch: number;
  max_hand_span: number;
  max_polyphony_per_hand: number;
  original_notes: number;
  arranged_notes: number;
  removed_notes: number;
  range_folded_count: number;
  span_fixed_count: number;
  polyphony_pruned_count: number;
  trill_removed_count: number;
  out_of_range_before: number;
  out_of_range_after: number;
  max_span_before: number;
  max_span_after: number;
}

export interface PlayableArrangePreviewResponse {
  song_id: string;
  stats: PlayableArrangeStats;
  project: MidiProject;
}

export interface PracticeBackingResponse {
  song_id: string;
  backing_url: string;
  included_stems: string[];
}

export interface MusicXmlMeasureMeta {
  index: number;
  start_sec: number;
  end_sec: number;
  num: number;
  den: number;
  bpm: number;
}

export interface MusicXmlPreviewResponse {
  song_id: string;
  xml: string;
  measures: MusicXmlMeasureMeta[];
  measure_count: number;
  note_count: number;
  fifths: number;
}

export interface ExportMusicXmlResponse {
  ok: boolean;
  path: string;
  measures: number;
  note_count: number;
  fifths: number;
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
  has_manual_edits?: boolean;
  is_midi_only?: boolean;
  postprocess_params: PostprocessParams;
  project: MidiProject;
}

export interface ImportSongsResponse {
  songs: SongSummary[];
  skipped?: string[];
  errors?: { path: string; error: string }[];
}

export interface SpectrogramData {
  version: number;
  min_pitch: number;
  max_pitch: number;
  n_bins: number;
  n_frames: number;
  time_step: number;
  duration: number;
  data_b64: string;
}

export interface SpectrogramResponse {
  song_id: string;
  available: boolean;
  spectrogram: SpectrogramData | null;
}

export interface SuspectNoteItem {
  id: string;
  track_index: number;
  note_index: number;
  start: number;
  end: number;
  pitch: number;
  velocity: number;
  votes: number;
  confidence: number;
  energy: number;
  severity: "high" | "warn";
  kind: string;
  reason: string;
}

export interface MissedRegionItem {
  id: string;
  start: number;
  end: number;
  pitch: number;
  max_energy: number;
  mean_energy: number;
  score: number;
  reason: string;
}

export interface HotspotItem {
  id: string;
  type: "suspect" | "missed";
  severity: "high" | "warn";
  start: number;
  end: number;
  pitch: number;
  reason: string;
}

export interface HotspotCluster {
  id: string;
  start: number;
  end: number;
  hotspot_count: number;
  suspect_count: number;
  missed_count: number;
  severity: "high" | "warn";
  sample_pitch: number;
}

export interface PitchRadarResponse {
  song_id: string;
  suspect_notes: SuspectNoteItem[];
  missed_regions: MissedRegionItem[];
  hotspots: HotspotItem[];
  hotspot_clusters?: HotspotCluster[];
  summary: {
    suspect_count: number;
    missed_count: number;
    total_hotspots: number;
    cluster_count?: number;
  };
}

export interface RecommendationEta {
  min_sec: number;
  max_sec: number;
  calibrated: boolean;
}

export interface RecommendationPlan {
  workflow_mode: "stem_first" | "direct_orig";
  sep_model: string;
  dereverb: boolean;
  transcribe_engine: string;
  gguf_variant: "small" | "medium" | "large" | string;
  required_models: string[];
  missing_models: string[];
  is_overloaded: boolean;
  eta?: RecommendationEta;
}

export interface SongRecommendation {
  song_id: string;
  is_midi_only: boolean;
  scene?: "solo_piano" | "live_reverb" | "dense_vocal_mix" | "pop_mix" | string;
  confidence?: number;
  reason_code?: string;
  features?: {
    percussive_ratio: number;
    vocal_mid_ratio: number;
    reverb_tail_score: number;
    sub_bass_ratio: number;
  };
  hardware_tier?: string;
  gpu_backend?: string;
  vulkan_available?: boolean;
  ram_free_gib?: number;
  hardware_match?: RecommendationPlan;
  best_quality?: RecommendationPlan;
  same_plan?: boolean;
}

export interface RegionRepairMark {
  id: string;
  songId: string;
  startSec: number;
  endSec: number;
  engine: string;
  trackIndex: number;
  oldNoteCount: number;
  newNoteCount: number;
  beforeNotes: MidiNote[];
  beforeCcs: MidiControlChange[];
  /** 与修前区间 diff 后判定为“新增或改动”的音符（用于悬停/常显亮黄高亮） */
  changedNotes: MidiNote[];
  createdAt: number;
}

export interface RegionRepairOutcome {
  song_id: string;
  start_sec: number;
  end_sec: number;
  engine: string;
  old_note_count: number;
  new_note_count: number;
  before_project: MidiProject;
  after_project: MidiProject;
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
  tier?: string;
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
  large_repo_id?: string;
  license: string;
  non_commercial_only: boolean;
  has_token: boolean;
  package_installed: boolean;
  weights_ready: boolean;
  weights_reason: string;
  cache_dir: string;
  large_weights_ready?: boolean;
  large_weights_reason?: string;
  large_cache_dir?: string;
}

export interface MuScriptorTestResult {
  ok: boolean;
  code: number | string;
  message: string;
  endpoint: string;
  repo_id?: string;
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
  device?: "auto" | "cuda" | "xpu" | "cpu" | string;
  separation_model: string;
  transcription_engine: string;
  update_source_url: string;
  auto_check_update?: boolean;
  disable_animations?: boolean;
  highlight_repaired_notes?: boolean;
  language?: "zh-CN" | "en" | "zh-TW" | "ja" | "ru" | string;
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
  /** 是否为本地缓存清单（所有网络源均失败时的回退结果） */
  from_cache?: boolean;
  /** 命中的更新源标签：configured / release-asset / cache … */
  source?: string;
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

export interface TranscribeStreamNotesEvent {
  type: "transcribe_stream_notes";
  song_id: string;
  task_id: string;
  engine: string;
  track: string;
  program: number;
  is_drum: boolean;
  notes: Array<{
    start: number;
    end: number;
    pitch: number;
    velocity: number;
  }>;
  cursor_sec: number;
  total_notes: number;
  backend: string;
}

export type WsEvent =
  | { type: "auth_ok"; tasks: TaskRecord[] }
  | { type: "task_added"; task: TaskRecord }
  | { type: "task_updated"; task: TaskRecord }
  | { type: "task_finished"; task: TaskRecord }
  | { type: "task_rejected"; reason: string; title?: string }
  | { type: "log_message"; level: string; message: string; ts?: number }
  | TranscribeStreamNotesEvent
  | { type: "pong" };
