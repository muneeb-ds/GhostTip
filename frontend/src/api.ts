/**
 * Typed fetch client for the GhostTip backend (docs/web.md section 2).
 * All routes are same-origin; Vite dev server proxies /api → 127.0.0.1:8000.
 */
import type {
  CreatedSession,
  Health,
  PreflightResult,
  SessionMetaInput,
  SessionResult,
  SessionStatus,
  SessionsList,
} from './types';

/** Turn any thrown value into a readable message. */
export function apiErrorMessage(err: unknown): string {
  if (err instanceof Error && err.message) return err.message;
  return 'Unexpected error.';
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new Error(
      'Cannot reach the GhostTip backend. Is `hh serve` running on 127.0.0.1:8000?',
    );
  }
  if (!res.ok) {
    // Errors use {"detail": "message"} — parse it into the thrown Error.
    let detail = `Request failed (${res.status} ${res.statusText})`;
    try {
      const body: unknown = await res.json();
      if (typeof body === 'object' && body !== null && 'detail' in body) {
        const d = (body as { detail: unknown }).detail;
        if (typeof d === 'string' && d.length > 0) detail = d;
      }
    } catch {
      // Non-JSON error body: keep the status-line message.
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function getHealth(): Promise<Health> {
  return requestJson<Health>('/api/health');
}

/** POST /api/preflight — single JPEG/PNG frame, multipart field `frame`. */
export function preflight(frame: Blob): Promise<PreflightResult> {
  const form = new FormData();
  form.append('frame', frame, 'frame.jpg');
  return requestJson<PreflightResult>('/api/preflight', { method: 'POST', body: form });
}

/** POST /api/sessions — multipart `video` + JSON `meta`. Returns 202 {id, status}. */
export function createSession(video: Blob, meta: SessionMetaInput): Promise<CreatedSession> {
  const form = new FormData();
  // The filename extension decides the stored file's extension and media type
  // on the backend — keep it in step with the recorded container (Safari = mp4).
  const filename = video.type.includes('mp4') ? 'take.mp4' : 'take.webm';
  form.append('video', video, filename);
  form.append('meta', JSON.stringify(meta));
  return requestJson<CreatedSession>('/api/sessions', { method: 'POST', body: form });
}

export function getStatus(id: string): Promise<SessionStatus> {
  return requestJson<SessionStatus>(`/api/sessions/${encodeURIComponent(id)}/status`);
}

export function getResult(id: string): Promise<SessionResult> {
  return requestJson<SessionResult>(`/api/sessions/${encodeURIComponent(id)}/result`);
}

export function getSessions(limit?: number): Promise<SessionsList> {
  const qs = limit !== undefined ? `?limit=${limit}` : '';
  return requestJson<SessionsList>(`/api/sessions${qs}`);
}

/** POST /api/sessions/{id}/label — empty text clears the label. */
export function postLabel(id: string, text: string): Promise<{ id: string; label: string | null }> {
  return requestJson<{ id: string; label: string | null }>(
    `/api/sessions/${encodeURIComponent(id)}/label`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    },
  );
}

/** Media URL helpers (same paths the API returns in result.media / sessions list). */
export function sessionVideoUrl(id: string): string {
  return `/api/sessions/${encodeURIComponent(id)}/media/video`;
}

export function sessionThumbnailUrl(id: string): string {
  return `/api/sessions/${encodeURIComponent(id)}/media/thumbnail`;
}

export function sessionTrackedVideoUrl(id: string): string {
  return `/api/sessions/${encodeURIComponent(id)}/media/tracked.mp4`;
}
