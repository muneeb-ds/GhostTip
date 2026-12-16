/**
 * Process screen (Mockup A "02 Process"): polls GET status every ~350 ms
 * without overlapping requests, renders the stage ledger, the still of the
 * uploaded take with scan line, and a live stage log. On done → onDone(result);
 * on error → clear panel with Retake.
 */
import { useEffect, useRef, useState } from 'react';
import { apiErrorMessage, getResult, getStatus, sessionVideoUrl } from '../api';
import { formatDuration, formatMs } from '../lib/format';
import type { SessionResult, SessionStatus, StageStatus } from '../types';

interface ProcessScreenProps {
  sessionId: string;
  onDone: (result: SessionResult) => void;
  onRetake: () => void;
}

const POLL_MS = 350;
const STAGE_COUNT = 6;

// Fixed stage order/keys/labels per the contract — used only until the first
// status arrives, so the ledger layout does not jump.
const FALLBACK_STAGES: StageStatus[] = [
  { key: 'decode', label: 'Decode frames', state: 'pending', detail: '', ms: null },
  { key: 'track', label: 'Track pen tail', state: 'pending', detail: '', ms: null },
  { key: 'stroke', label: 'Detect strokes', state: 'pending', detail: '', ms: null },
  { key: 'segment', label: 'Segment characters', state: 'pending', detail: '', ms: null },
  { key: 'recognise', label: 'Reconstruct & recognise', state: 'pending', detail: '', ms: null },
  { key: 'spell', label: 'Spell correct', state: 'pending', detail: '', ms: null },
];

interface StillMeta {
  width: number;
  height: number;
  durationMs: number;
}

export default function ProcessScreen({
  sessionId,
  onDone,
  onRetake,
}: ProcessScreenProps): JSX.Element {
  const [status, setStatus] = useState<SessionStatus | null>(null);
  const [fatal, setFatal] = useState<string | null>(null);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [stillMeta, setStillMeta] = useState<StillMeta | null>(null);
  const startedAtRef = useRef<number>(Date.now());
  const finishedRef = useRef<boolean>(false);

  // --- polling loop (no overlapping requests) -----------------------------
  useEffect(() => {
    startedAtRef.current = Date.now();
    finishedRef.current = false;
    let alive = true;
    let busy = false;
    let timer: number | undefined;

    const poll = async (): Promise<void> => {
      if (!alive || busy || finishedRef.current) return;
      busy = true;
      try {
        const s = await getStatus(sessionId);
        if (!alive) return;
        setStatus(s);
        if (s.status === 'done') {
          try {
            const r = await getResult(sessionId);
            if (!alive) return;
            finishedRef.current = true;
            onDone(r);
            return;
          } catch (err) {
            if (!alive) return;
            finishedRef.current = true;
            setFatal(apiErrorMessage(err));
            return;
          }
        }
        if (s.status === 'error') {
          // Error panel renders from status.error; stop polling.
          finishedRef.current = true;
          return;
        }
      } catch (err) {
        // Transient backend hiccup: surface it but keep polling.
        if (alive) setFatal(apiErrorMessage(err));
      } finally {
        busy = false;
      }
      if (alive && !finishedRef.current) {
        timer = window.setTimeout(() => {
          void poll();
        }, POLL_MS);
      }
    };

    timer = window.setTimeout(() => {
      void poll();
    }, POLL_MS);

    return () => {
      alive = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [sessionId, onDone]);

  const terminal =
    status !== null && (status.status === 'done' || status.status === 'error');

  // --- elapsed clock (100 ms ticks, frozen once terminal) ------------------
  useEffect(() => {
    if (terminal) return;
    const id = window.setInterval(() => {
      setElapsedMs(Date.now() - startedAtRef.current);
    }, 100);
    return () => window.clearInterval(id);
  }, [terminal]);

  const stages = status?.stages ?? FALLBACK_STAGES;
  const completed = stages.filter(
    (s) => s.state === 'done' || s.state === 'skipped',
  ).length;
  const running = stages.find((s) => s.state === 'running') ?? null;
  const runningIdx = running ? stages.indexOf(running) : -1;
  const stageNo = runningIdx >= 0 ? runningIdx + 1 : completed;
  const progressPct = (completed / STAGE_COUNT) * 100;

  const showStatusError = status !== null && status.status === 'error';
  const showPollError = status === null && fatal !== null;

  const caption =
    stillMeta !== null
      ? `Take · ${(stillMeta.durationMs / 1000).toFixed(1)} s · ${stillMeta.width}×${stillMeta.height}`
      : `Take · ${sessionId}`;

  return (
    <div>
      <div className="kicker">Processing · Take</div>
      <h2 className="proc-title">Processing your take.</h2>
      <div className="grid-proc">
        <div>
          <div className="still">
            <video
              className="still-video"
              src={sessionVideoUrl(sessionId)}
              muted
              playsInline
              preload="metadata"
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                if (v.videoWidth > 0 && v.videoHeight > 0) {
                  setStillMeta({
                    width: v.videoWidth,
                    height: v.videoHeight,
                    durationMs: Number.isFinite(v.duration) ? v.duration * 1000 : 0,
                  });
                }
              }}
            />
            <div className="vf" />
            <div className="scan" />
          </div>
          <div className="figcap">{caption}</div>
          <div className="chart log-card">
            <div className="log-head">Live stage log</div>
            <div className="log-body">
              {stages
                .filter((s) => s.state === 'done' || s.state === 'skipped')
                .map((s) => (
                  <div key={s.key}>
                    <span className="ok">✓</span> {s.detail || s.label.toLowerCase()}
                  </div>
                ))}
              {running !== null && (
                <div className="log-run">
                  <span className="spin" />
                  {running.label.toLowerCase()}…
                </div>
              )}
              {completed === 0 && running === null && !showStatusError && (
                <div>waiting for the job…</div>
              )}
            </div>
          </div>
        </div>

        <div>
          <div className="progress-head">
            <span>
              Stage {stageNo} of {STAGE_COUNT}
            </span>
            <span>Elapsed {formatDuration(elapsedMs)}</span>
          </div>
          <div className="bar">
            <i style={{ width: `${progressPct}%` }} />
          </div>
          <div className="ledger">
            {stages.map((st, i) => {
              const cls =
                st.state === 'running'
                  ? 'led run'
                  : st.state === 'error'
                    ? 'led err'
                    : st.state === 'pending'
                      ? 'led pend'
                      : 'led';
              let tm: JSX.Element;
              if (st.state === 'done' || st.state === 'skipped') {
                tm = (
                  <span className="tm ok">
                    {st.ms !== null ? formatMs(st.ms) : '—'} ✓
                  </span>
                );
              } else if (st.state === 'running') {
                tm = (
                  <span className="tm">
                    <span className="spin" />
                  </span>
                );
              } else if (st.state === 'error') {
                tm = <span className="tm">✗</span>;
              } else {
                tm = <span className="tm">—</span>;
              }
              const detail =
                st.state === 'error' && status?.error ? status.error : st.detail;
              return (
                <div key={st.key} className={cls}>
                  <span className="n">{String(i + 1).padStart(2, '0')}</span>
                  <span className="nm">{st.label}</span>
                  <span className="dt">{detail}</span>
                  {tm}
                </div>
              );
            })}
          </div>

          {(showStatusError || showPollError) && (
            <div className="notice">
              <span className="notice-label">
                {showStatusError ? 'Processing failed' : 'Connection problem'}
              </span>
              <p className="notice-text">
                {showStatusError ? status?.error : fatal}
              </p>
              <div className="proc-actions">
                <button type="button" className="act" onClick={onRetake}>
                  Retake
                </button>
              </div>
            </div>
          )}

          <div className="proc-actions">
            <button type="button" className="linkbtn" onClick={onRetake}>
              ← Cancel &amp; retake
            </button>
            <span className="proc-meta">1 job at a time · CPU</span>
          </div>
        </div>
      </div>
    </div>
  );
}
