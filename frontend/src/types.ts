/**
 * API types mirroring docs/web.md section 2 exactly.
 * Field names match the backend JSON 1:1 (snake_case where the API uses it).
 */

export interface HealthModels {
  stroke: boolean;
  recon: boolean;
  clf: boolean;
}

export interface Health {
  ok: boolean;
  models: HealthModels;
  device: string;
  artifacts_dir: string;
  sessions_dir: string;
  version: string;
}

/** POST /api/preflight → tracker opinion on a single frame. */
export interface PreflightResult {
  detected: boolean;
  /** [x, y] camera-normalised by frame width; null when nothing detected. */
  tail: [number, number] | null;
}

export type SessionStatusValue = 'queued' | 'processing' | 'done' | 'error';
export type StageState = 'pending' | 'running' | 'done' | 'skipped' | 'error';

export interface StageStatus {
  key: string;
  label: string;
  state: StageState;
  detail: string;
  /** Integer ms once finished, null otherwise. */
  ms: number | null;
}

export interface SessionStatus {
  id: string;
  status: SessionStatusValue;
  /** Running stage key, or null when queued. */
  stage: string | null;
  error: string | null;
  stages: StageStatus[];
}

/** POST /api/sessions → 202 */
export interface CreatedSession {
  id: string;
  status: string;
}

/** meta field of POST /api/sessions (JSON string). */
export interface SessionMetaInput {
  duration_ms: number;
  width: number;
  height: number;
  fps_hint: number;
}

export interface SessionSummary {
  id: string;
  created_at: string;
  status: SessionStatusValue;
  text: string | null;
  raw_text: string | null;
  mean_confidence: number | null;
  duration_ms: number | null;
  frames: number | null;
  coverage: number | null;
  label: string | null;
  thumbnail_url: string | null;
}

export interface SessionsList {
  sessions: SessionSummary[];
}

export interface VideoInfo {
  frames: number;
  width: number;
  height: number;
  duration_ms: number;
  fps_effective: number;
  resampled_hz: number;
  url: string;
}

export interface TrackInfo {
  valid_frames: number;
  coverage: number;
  hz: number;
  /** [n60, 2], finite, camera-normalised, rounded to 5 decimals. */
  tail: [number, number][];
  /** [n60, 2]; null-ish entries serialise as null where no segment. */
  tip: ([number, number] | null)[];
}

export interface StrokeInfo {
  hz: number;
  prob: number[];
}

export interface SegmentInfo {
  index: number;
  /** 60 Hz indices, [start, end). */
  start: number;
  end: number;
  raw_char: string;
  confidence: number;
}

export interface TextInfo {
  raw: string;
  corrected: string;
  mean_confidence: number;
}

export interface WarningInfo {
  code: string;
  message: string;
}

export interface TimingsInfo {
  decode: number;
  track: number;
  stroke: number;
  segment: number;
  recognise: number;
  spell: number;
  total: number;
}

export interface MediaInfo {
  video_url: string;
  thumbnail_url: string;
  tracked_video_url: string;
}

export interface SessionResult {
  id: string;
  created_at: string;
  video: VideoInfo;
  track: TrackInfo;
  stroke: StrokeInfo;
  segments: SegmentInfo[];
  text: TextInfo;
  timings_ms: TimingsInfo;
  warnings: WarningInfo[];
  label: string | null;
  media: MediaInfo;
}
