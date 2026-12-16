/**
 * Result screen (Lab Bench figure page, docs/web.md section 4):
 * header block with Corrected|Raw toggle + serif hero + stats strip,
 * diagnostics notice, per-segment confidence strip, Fig. 1 video overlay,
 * Fig. 2 stroke chart, and the footer actions (copy / export / diagnostics /
 * retake / optional ground-truth label).
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { apiErrorMessage, postLabel } from '../api';
import ConfidenceStrip from '../components/ConfidenceStrip';
import StrokeChart from '../components/StrokeChart';
import VideoFigure from '../components/VideoFigure';
import { formatPercent, formatSeconds } from '../lib/format';
import type { SessionResult } from '../types';

interface ResultScreenProps {
  result: SessionResult;
  onRetake: () => void;
}

/** Clipboard write with a textarea fallback for non-secure contexts. */
async function copyToClipboard(text: string): Promise<void> {
  try {
    if (navigator.clipboard !== undefined) {
      await navigator.clipboard.writeText(text);
      return;
    }
  } catch {
    // Fall through to the legacy path below.
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  try {
    if (!document.execCommand('copy')) {
      throw new Error('Clipboard unavailable.');
    }
  } finally {
    ta.remove();
  }
}

export default function ResultScreen({
  result,
  onRetake,
}: ResultScreenProps): JSX.Element {
  const [showRaw, setShowRaw] = useState(false);
  const [currentMs, setCurrentMs] = useState(0);
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const [labelDraft, setLabelDraft] = useState(result.label ?? '');
  const [labelSaving, setLabelSaving] = useState(false);
  const [labelMsg, setLabelMsg] = useState<{ ok: boolean; text: string } | null>(
    null,
  );
  const copyTimerRef = useRef<number | null>(null);

  // Reset the label field when a different session's result arrives.
  useEffect(() => {
    setLabelDraft(result.label ?? '');
    setLabelMsg(null);
    setLabelSaving(false);
  }, [result.id, result.label]);

  useEffect(
    () => () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    },
    [],
  );

  /** Stable handler so VideoFigure's rAF reporting never re-subscribes. */
  const handleTimeChange = useCallback((ms: number): void => {
    setCurrentMs(ms);
  }, []);

  const displayed = showRaw ? result.text.raw : result.text.corrected;
  const heroText = displayed.length > 0 ? displayed : '—';
  const hasSegments = result.segments.length > 0;

  const handleCopy = (): void => {
    const text = result.text.corrected || result.text.raw;
    if (text.length === 0) return;
    const show = (next: 'copied' | 'failed'): void => {
      setCopyState(next);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopyState('idle');
        copyTimerRef.current = null;
      }, 1500);
    };
    void copyToClipboard(text)
      .then(() => show('copied'))
      .catch(() => show('failed'));
  };

  const handleExportVideo = (): void => {
    const a = document.createElement('a');
    a.href = result.media.tracked_video_url;
    a.download = `ghosttip-${result.id}.mp4`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  const handleDownloadDiagnostics = (): void => {
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ghosttip-${result.id}-diagnostics.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleSaveLabel = (): void => {
    if (labelSaving) return;
    setLabelSaving(true);
    setLabelMsg(null);
    void postLabel(result.id, labelDraft.trim())
      .then(() => {
        // Keep the saved value locally; the server response only confirms it.
        setLabelMsg({ ok: true, text: 'Saved ✓' });
      })
      .catch((err: unknown) => {
        setLabelMsg({ ok: false, text: apiErrorMessage(err) });
      })
      .finally(() => {
        setLabelSaving(false);
      });
  };

  return (
    <div>
      {/* ---------------------------------------------------- header block */}
      <div className="res-head">
        <div>
          <div className="rk">
            <div className="kicker">Decoded text</div>
            <div className="toggle" role="group" aria-label="Displayed text">
              <button
                type="button"
                className={showRaw ? '' : 'on'}
                aria-pressed={!showRaw}
                onClick={() => setShowRaw(false)}
              >
                Corrected
              </button>
              <button
                type="button"
                className={showRaw ? 'on' : ''}
                aria-pressed={showRaw}
                onClick={() => setShowRaw(true)}
              >
                Raw
              </button>
            </div>
          </div>
          <div className="hero">
            {heroText}
            {hasSegments && (
              <small>
                {Math.round(result.text.mean_confidence * 100)}% conf
              </small>
            )}
          </div>
          <div className="subraw">
            raw model output: <b>{result.text.raw || '—'}</b> · corrected by
            wordlist: <b>{result.text.corrected || '—'}</b>
          </div>
        </div>
        <div className="stats">
          <div className="stat">
            <em>Frames</em>
            <b>{result.video.frames}</b>
          </div>
          <div className="stat">
            <em>Coverage</em>
            <b>{formatPercent(result.track.coverage)}</b>
          </div>
          <div className="stat">
            <em>Chars</em>
            <b>{result.segments.length}</b>
          </div>
          <div className="stat">
            <em>Runtime</em>
            <b>{formatSeconds(result.timings_ms.total / 1000)}</b>
          </div>
        </div>
      </div>

      {/* ------------------------------------------------------ warnings */}
      {result.warnings.length > 0 && (
        <div className="notice">
          <span className="notice-label">Diagnostics</span>
          {result.warnings.map((w, i) => (
            <p key={`${w.code}-${i}`} className="notice-text">
              {w.message}
            </p>
          ))}
        </div>
      )}

      {/* ---------------------------------------------- confidence strip */}
      <ConfidenceStrip segments={result.segments} />

      {/* ------------------------------------------------ figures */}
      <div className="figs">
        <VideoFigure
          videoUrl={result.video.url}
          tail={result.track.tail}
          tip={result.track.tip}
          segments={result.segments}
          durationMs={result.video.duration_ms}
          onTimeChange={handleTimeChange}
        />
        <StrokeChart
          prob={result.stroke.prob}
          segments={result.segments}
          stepsHz={result.stroke.hz}
          currentMs={currentMs}
          durationMs={result.video.duration_ms}
        />
      </div>

      {/* ------------------------------------------------ footer actions */}
      <div className="foot">
        <div className="foot-main">
          <div className="acts">
            <button
              type="button"
              className="act solid"
              onClick={handleCopy}
              disabled={
                result.text.corrected.length === 0 &&
                result.text.raw.length === 0
              }
            >
              {copyState === 'copied' ? 'Copied ✓' : copyState === 'failed' ? 'Copy failed' : 'Copy text'}
            </button>
            <button type="button" className="act" onClick={handleExportVideo}>
              Export annotated video
            </button>
            <button
              type="button"
              className="act"
              onClick={handleDownloadDiagnostics}
            >
              Download diagnostics (.json)
            </button>
            <button type="button" className="act" onClick={onRetake}>
              Retake
            </button>
          </div>
          <div className="label-row">
            <label htmlFor="ground-truth">Ground truth (optional)</label>
            <input
              id="ground-truth"
              className="label-input"
              type="text"
              maxLength={500}
              value={labelDraft}
              placeholder="What did you actually write?"
              onChange={(e) => {
                setLabelDraft(e.currentTarget.value);
                setLabelMsg(null);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleSaveLabel();
              }}
            />
            <button
              type="button"
              className="act"
              onClick={handleSaveLabel}
              disabled={labelSaving}
            >
              {labelSaving ? 'Saving…' : 'Save'}
            </button>
            {labelMsg !== null && (
              <span
                className={`label-msg ${labelMsg.ok ? 'ok' : 'err'}`}
                role="status"
              >
                {labelMsg.text}
              </span>
            )}
          </div>
        </div>
        <div className="foot-note">
          Research prototype — models are synthetic-trained and run locally, so
          real-handwriting accuracy is lower than benchmark scores. Takes are
          saved under <span className="mono">data/capture/web/</span>.
        </div>
      </div>
    </div>
  );
}