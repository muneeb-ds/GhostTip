/**
 * Capture screen (Mockup A "01 Capture"): camera stage + safe-zone guide,
 * live preflight tracking dot, device / take-length controls, recording via
 * useRecorder, review + upload, side rail, and Recent takes history.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { apiErrorMessage, createSession, getSessions, preflight } from '../api';
import CameraStage, { type CameraState } from '../components/CameraStage';
import HistoryList from '../components/HistoryList';
import { useRecorder } from '../hooks/useRecorder';
import type { SessionMetaInput, SessionSummary } from '../types';

interface CaptureScreenProps {
  onSessionCreated: (id: string) => void;
  onOpenSession: (id: string) => void;
}

const TAKE_LENGTHS = [15, 30, 60] as const;
type TakeLength = (typeof TAKE_LENGTHS)[number];

const PREFLIGHT_INTERVAL_MS = 600;
const PREFLIGHT_W = 480;
const PREFLIGHT_H = 270;
/** Give up on a camera request that neither resolves nor rejects (e.g. a dismissed prompt). */
const CAMERA_TIMEOUT_MS = 15000;

function humanizeCameraError(err: unknown): string {
  if (err instanceof DOMException) {
    switch (err.name) {
      case 'CameraTimeoutError':
        return 'No response from the camera. Check that a webcam is connected and allow camera access for this page, then retry.';
      case 'NotAllowedError':
        return 'Camera permission was denied. Allow camera access for this page, then retry.';
      case 'NotFoundError':
      case 'DevicesNotFoundError':
        return 'No camera found. Connect a webcam, then retry.';
      case 'NotReadableError':
      case 'TrackStartError':
        return 'The camera is busy or unavailable. Close other apps using it, then retry.';
      case 'OverconstrainedError':
        return 'The selected camera does not support the requested mode. Try another device.';
      case 'SecurityError':
        return 'Camera access requires a secure context (https or localhost).';
      default:
        return `Camera error: ${err.message}`;
    }
  }
  return apiErrorMessage(err);
}

interface Resolution {
  width: number;
  height: number;
  fps: number;
}

export default function CaptureScreen({
  onSessionCreated,
  onOpenSession,
}: CaptureScreenProps): JSX.Element {
  // --- camera -------------------------------------------------------------
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  /** Monotonic token so a superseded camera request cannot install a stale stream. */
  const requestSeqRef = useRef(0);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [cameraState, setCameraState] = useState<CameraState>('idle');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState<string>('');
  const [resolution, setResolution] = useState<Resolution | null>(null);

  // --- take controls / tracking ------------------------------------------
  const [takeLength, setTakeLength] = useState<TakeLength>(30);
  const [tail, setTail] = useState<[number, number] | null>(null);
  const [preflightError, setPreflightError] = useState<string | null>(null);

  // --- upload -------------------------------------------------------------
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // --- history -------------------------------------------------------------
  const [sessions, setSessions] = useState<SessionSummary[] | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const recorder = useRecorder(stream);
  const recording = recorder.status === 'recording';
  const reviewing = recorder.status === 'review';

  const stopTracks = useCallback(() => {
    const s = streamRef.current;
    if (s) {
      for (const t of s.getTracks()) t.stop();
    }
    streamRef.current = null;
  }, []);

  const startCamera = useCallback(
    async (hint?: string) => {
      const seq = ++requestSeqRef.current;
      setCameraState('requesting');
      setCameraError(null);
      stopTracks();
      setStream(null);
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraState('error');
        setCameraError(
          'Camera API unavailable — this browser or context does not support getUserMedia (requires https or localhost).',
        );
        return;
      }
      const video: MediaTrackConstraints = {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30 },
      };
      const constraints: MediaStreamConstraints = hint
        ? { audio: false, video: { deviceId: { exact: hint }, ...video } }
        : { audio: false, video };
      // A pending permission prompt (or a missing camera) can leave getUserMedia
      // unsettled for a long time; race it against a deadline so the stage shows a
      // readable error with a Retry button instead of "Requesting camera…" forever.
      let settled = false;
      let timer: number | undefined;
      const request = navigator.mediaDevices.getUserMedia(constraints);
      const guarded = request.then((s) => {
        if (settled || seq !== requestSeqRef.current) {
          for (const t of s.getTracks()) t.stop();
          throw new DOMException('Camera request was superseded.', 'CameraTimeoutError');
        }
        return s;
      });
      const deadline = new Promise<never>((_, reject) => {
        timer = window.setTimeout(() => {
          reject(new DOMException('Camera request timed out.', 'CameraTimeoutError'));
        }, CAMERA_TIMEOUT_MS);
      });
      try {
        const s = await Promise.race([guarded, deadline]);
        settled = true;
        streamRef.current = s;
        setStream(s);
        const settings = s.getVideoTracks()[0]?.getSettings();
        setResolution({
          width: settings?.width ?? 1280,
          height: settings?.height ?? 720,
          fps: settings?.frameRate ?? 30,
        });
        setCameraState('ready');
        // Labels are only exposed after permission; enumerate once we have it.
        try {
          const all = await navigator.mediaDevices.enumerateDevices();
          if (seq !== requestSeqRef.current) return;
          setDevices(all.filter((d) => d.kind === 'videoinput'));
          const st = streamRef.current?.getVideoTracks()[0]?.getSettings();
          if (st?.deviceId) setDeviceId(st.deviceId);
        } catch {
          /* device listing is non-fatal */
        }
      } catch (err) {
        settled = true;
        if (seq !== requestSeqRef.current) return;
        stopTracks();
        setStream(null);
        setCameraState('error');
        setCameraError(humanizeCameraError(err));
      } finally {
        if (timer !== undefined) window.clearTimeout(timer);
      }
    },
    [stopTracks],
  );

  // Mount: request the webcam; unmount: stop all tracks.
  useEffect(() => {
    void startCamera();
    return () => {
      // Supersede any in-flight request so a late stream is stopped, not installed.
      requestSeqRef.current += 1;
      stopTracks();
    };
  }, [startCamera, stopTracks]);

  // --- live preflight loop (~600 ms, 480×270 JPEG, stops while recording) ---
  useEffect(() => {
    const active = cameraState === 'ready' && stream !== null && !recording && !reviewing;
    if (!active) {
      setTail(null);
      return;
    }
    let cancelled = false;
    let busy = false;
    let timer: number | undefined;
    const canvas = document.createElement('canvas');
    canvas.width = PREFLIGHT_W;
    canvas.height = PREFLIGHT_H;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const tick = async (): Promise<void> => {
      if (cancelled) return;
      const v = videoRef.current;
      if (!busy && v && v.readyState >= 2 && v.videoWidth > 0) {
        busy = true;
        try {
          // Grab the current preview frame; without this the canvas stays blank
          // and preflight would never detect the pen.
          ctx.drawImage(v, 0, 0, canvas.width, canvas.height);
          const blob = await new Promise<Blob | null>((resolve) =>
            canvas.toBlob(resolve, 'image/jpeg', 0.7),
          );
          if (blob && !cancelled) {
            const res = await preflight(blob);
            if (!cancelled) {
              setPreflightError(null);
              setTail(res.detected && res.tail ? res.tail : null);
            }
          }
        } catch (err) {
          if (!cancelled) {
            setTail(null);
            setPreflightError(apiErrorMessage(err));
          }
        } finally {
          busy = false;
        }
      }
      if (!cancelled) {
        timer = window.setTimeout(() => {
          void tick();
        }, PREFLIGHT_INTERVAL_MS);
      }
    };
    timer = window.setTimeout(() => {
      void tick();
    }, 400);

    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [cameraState, stream, recording, reviewing]);

  // --- history: refresh whenever Capture is shown --------------------------
  useEffect(() => {
    let alive = true;
    const load = async (): Promise<void> => {
      try {
        const list = await getSessions(20);
        if (alive) {
          setSessions(list.sessions);
          setHistoryError(null);
        }
      } catch (err) {
        if (alive) setHistoryError(apiErrorMessage(err));
      }
    };
    void load();
    return () => {
      alive = false;
    };
  }, []);

  // --- upload ---------------------------------------------------------------
  const handleUpload = useCallback(async () => {
    const t = recorder.take;
    if (!t || uploading) return;
    setUploading(true);
    setUploadError(null);
    try {
      const meta: SessionMetaInput = {
        duration_ms: t.durationMs,
        width: t.width,
        height: t.height,
        fps_hint: t.fpsHint,
      };
      const created = await createSession(t.blob, meta);
      onSessionCreated(created.id);
    } catch (err) {
      setUploadError(apiErrorMessage(err));
      setUploading(false);
    }
  }, [recorder.take, uploading, onSessionCreated]);

  // --- derived labels --------------------------------------------------------
  const resolutionLabel =
    resolution !== null
      ? `${resolution.width} × ${resolution.height} · ${Math.round(resolution.fps)} FPS`
      : null;

  let trackerCell: JSX.Element;
  if (cameraState !== 'ready') {
    trackerCell = <b className="tracker-off">Camera off</b>;
  } else if (preflightError !== null) {
    trackerCell = <b className="tracker-off">Tracker offline</b>;
  } else if (tail !== null) {
    trackerCell = (
      <b>
        <span className="dot" />
        Pen tail locked
      </b>
    );
  } else {
    trackerCell = (
      <b className="tracker-bad">
        <span className="dot bad" />
        Pen not detected — adjust
      </b>
    );
  }

  const tailCoords =
    tail !== null ? `${tail[0].toFixed(3)} · ${tail[1].toFixed(3)}` : '—';

  const surfaceError = uploadError ?? recorder.error;

  return (
    <div className="grid-cap">
      <div>
        <CameraStage
          stream={stream}
          videoRef={videoRef}
          cameraState={cameraState}
          cameraError={cameraError}
          onEnableCamera={() => void startCamera(deviceId || undefined)}
          tail={tail}
          recording={recording}
          elapsedMs={recorder.elapsedMs}
          reviewing={reviewing}
          reviewUrl={recorder.take?.url ?? null}
          resolutionLabel={resolutionLabel}
        />
        <div className="cap-help">
          <p className="lede">
            Keep the hand and the <b>upper half of the pen</b> inside the safe zone. Paper,
            pen tip and the writing surface stay out of frame.
          </p>
          <p className="note">
            Plain light background, darker pen body. The dot marks the pen tail the tracker
            is currently following.
          </p>
        </div>
      </div>

      <aside className="side">
        <div className="kicker">Session</div>
        <h2>Record your pen.</h2>
        <p className="lede">One continuous take. Write naturally for the duration you choose.</p>

        <div className="srow">
          <span>Tracker</span>
          {trackerCell}
        </div>
        <div className="srow">
          <span>Tail coordinates</span>
          <b className="mono">{tailCoords}</b>
        </div>
        <div className="srow">
          <span>Camera</span>
          <select
            className="camselect"
            value={deviceId}
            disabled={recording || devices.length === 0}
            onChange={(e) => {
              setDeviceId(e.target.value);
              void startCamera(e.target.value || undefined);
            }}
          >
            {devices.length === 0 ? (
              <option value="">{cameraState === 'ready' ? 'Default camera' : 'No camera'}</option>
            ) : (
              devices.map((d, i) => (
                <option key={d.deviceId || `cam-${i}`} value={d.deviceId}>
                  {d.label || `Camera ${i + 1}`}
                </option>
              ))
            )}
          </select>
        </div>

        <div className="srow tight">
          <span>Take length</span>
        </div>
        <div className="pick">
          {TAKE_LENGTHS.map((s) => (
            <button
              key={s}
              type="button"
              className={takeLength === s ? 'on' : ''}
              disabled={recording}
              onClick={() => setTakeLength(s)}
            >
              {s} s
            </button>
          ))}
        </div>

        {recording ? (
          <button type="button" className="btn" onClick={recorder.stop}>
            ■ Stop recording
          </button>
        ) : reviewing ? (
          <>
            <button
              type="button"
              className="btn"
              disabled={uploading}
              onClick={() => void handleUpload()}
            >
              <u />
              {uploading ? 'Uploading…' : 'Use take — decode this'}
            </button>
            <button
              type="button"
              className="btn ghost"
              disabled={uploading}
              onClick={recorder.reset}
            >
              Take again
            </button>
          </>
        ) : (
          <button
            type="button"
            className="btn"
            disabled={cameraState !== 'ready'}
            onClick={() => recorder.start(takeLength * 1000)}
          >
            <u />
            Start recording
          </button>
        )}

        {surfaceError !== null && <p className="err-text">{surfaceError}</p>}

        <ol className="steps">
          <li>
            <div>
              <b>Frame the pen tail</b>
              <span>Hand and upper pen only, inside the box.</span>
            </div>
          </li>
          <li>
            <div>
              <b>Write for the camera</b>
              <span>Continuous motion, normal pace, no pauses.</span>
            </div>
          </li>
          <li>
            <div>
              <b>Stop and let it decode</b>
              <span>Processing runs locally — nothing is uploaded.</span>
            </div>
          </li>
        </ol>

        <p className="note">
          Research prototype. Models are trained on synthetic pen renderings and will be less
          accurate on real footage.
        </p>

        <HistoryList
          sessions={sessions}
          error={historyError}
          onOpen={(s) => onOpenSession(s.id)}
        />
      </aside>
    </div>
  );
}
