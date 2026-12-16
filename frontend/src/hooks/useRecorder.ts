/**
 * MediaRecorder wrapper for camera takes.
 * Picks the first supported mime (vp9 webm → vp8 webm → webm → mp4),
 * tracks elapsed wall clock at 100 ms, auto-stops at the chosen limit,
 * and hands back an object URL + metadata for upload/review.
 */
import { useCallback, useEffect, useRef, useState } from 'react';

const MIME_CANDIDATES = [
  'video/webm;codecs=vp9',
  'video/webm;codecs=vp8',
  'video/webm',
  'video/mp4',
] as const;

function pickMimeType(): string | null {
  if (typeof MediaRecorder === 'undefined') return null;
  for (const mime of MIME_CANDIDATES) {
    if (MediaRecorder.isTypeSupported(mime)) return mime;
  }
  return null;
}

export type RecorderStatus = 'idle' | 'recording' | 'review';

export interface RecorderTake {
  blob: Blob;
  url: string;
  /** Wall-clock length in ms (sent to the backend as meta.duration_ms). */
  durationMs: number;
  width: number;
  height: number;
  fpsHint: number;
  mimeType: string;
  extension: 'webm' | 'mp4';
}

export interface UseRecorderResult {
  status: RecorderStatus;
  /** Live elapsed ms while recording (100 ms ticks). */
  elapsedMs: number;
  take: RecorderTake | null;
  error: string | null;
  start: (limitMs: number) => void;
  stop: () => void;
  /** Discard the reviewed take and return to idle. */
  reset: () => void;
}

export function useRecorder(stream: MediaStream | null): UseRecorderResult {
  const [status, setStatus] = useState<RecorderStatus>('idle');
  const [elapsedMs, setElapsedMs] = useState(0);
  const [take, setTake] = useState<RecorderTake | null>(null);
  const [error, setError] = useState<string | null>(null);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const urlRef = useRef<string | null>(null);
  const tickRef = useRef<number | null>(null);
  const autoStopRef = useRef<number | null>(null);
  const startedAtRef = useRef(0);

  const clearTimers = useCallback(() => {
    if (tickRef.current !== null) {
      window.clearInterval(tickRef.current);
      tickRef.current = null;
    }
    if (autoStopRef.current !== null) {
      window.clearTimeout(autoStopRef.current);
      autoStopRef.current = null;
    }
  }, []);

  const releaseUrl = useCallback(() => {
    if (urlRef.current !== null) {
      URL.revokeObjectURL(urlRef.current);
      urlRef.current = null;
    }
  }, []);

  const stop = useCallback(() => {
    const rec = recorderRef.current;
    if (rec && rec.state !== 'inactive') rec.stop();
  }, []);

  const start = useCallback(
    (limitMs: number) => {
      if (!stream) return;
      const mime = pickMimeType();
      if (!mime) {
        setError('MediaRecorder is not available in this browser — recording is unsupported.');
        return;
      }
      clearTimers();
      releaseUrl();
      setError(null);

      const settings = stream.getVideoTracks()[0]?.getSettings();
      const width = settings?.width ?? 1280;
      const height = settings?.height ?? 720;
      const fpsHint = settings?.frameRate ?? 30;

      const chunks: Blob[] = [];
      let rec: MediaRecorder;
      try {
        rec = new MediaRecorder(stream, { mimeType: mime });
      } catch {
        try {
          rec = new MediaRecorder(stream);
        } catch {
          setError('Could not start the recorder for this camera stream.');
          return;
        }
      }
      recorderRef.current = rec;

      rec.ondataavailable = (e: BlobEvent) => {
        if (e.data && e.data.size > 0) chunks.push(e.data);
      };
      rec.onerror = () => {
        clearTimers();
        recorderRef.current = null;
        setStatus('idle');
        setError('Recording failed unexpectedly. Please retake.');
      };
      rec.onstop = () => {
        clearTimers();
        recorderRef.current = null;
        const blob = new Blob(chunks, { type: mime });
        const durationMs = Math.max(0, Date.now() - startedAtRef.current);
        const url = URL.createObjectURL(blob);
        urlRef.current = url;
        setTake({
          blob,
          url,
          durationMs,
          width,
          height,
          fpsHint,
          mimeType: mime,
          extension: mime.includes('mp4') ? 'mp4' : 'webm',
        });
        setElapsedMs(0);
        setStatus('review');
      };

      try {
        rec.start(250);
      } catch {
        recorderRef.current = null;
        setStatus('idle');
        setError('Could not start recording. Check the camera and retry.');
        return;
      }

      startedAtRef.current = Date.now();
      setElapsedMs(0);
      setStatus('recording');
      tickRef.current = window.setInterval(() => {
        setElapsedMs(Date.now() - startedAtRef.current);
      }, 100);
      autoStopRef.current = window.setTimeout(() => {
        stop();
      }, Math.max(0, limitMs));
    },
    [stream, clearTimers, releaseUrl, stop],
  );

  const reset = useCallback(() => {
    clearTimers();
    const rec = recorderRef.current;
    if (rec && rec.state !== 'inactive') {
      rec.onstop = null;
      rec.stop();
    }
    recorderRef.current = null;
    releaseUrl();
    setTake(null);
    setElapsedMs(0);
    setStatus('idle');
    setError(null);
  }, [clearTimers, releaseUrl]);

  // Unmount: kill timers, recorder and object URLs.
  useEffect(() => {
    return () => {
      clearTimers();
      const rec = recorderRef.current;
      if (rec && rec.state !== 'inactive') {
        rec.onstop = null;
        rec.stop();
      }
      recorderRef.current = null;
      if (urlRef.current !== null) {
        URL.revokeObjectURL(urlRef.current);
        urlRef.current = null;
      }
    };
  }, [clearTimers]);

  return { status, elapsedMs, take, error, start, stop, reset };
}
