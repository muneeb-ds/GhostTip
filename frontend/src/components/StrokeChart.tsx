/**
 * Fig. 2 — stroke-probability chart (Result screen).
 * Inline SVG (viewBox 0 0 1000 140, preserveAspectRatio none) with the
 * mockup's area + line geometry, absolutely positioned segment bands, a
 * playhead synced to the video's current time, mono footer (.blab), time
 * axis ticks (.axes) and the figure caption.
 */
import { useMemo } from 'react';
import type { SegmentInfo } from '../types';

const VIEW_W = 1000;
const VIEW_H = 140;
/** Baseline/amplitude mirror the mockup generator: h - 8 and h - 28. */
const BASE_Y = VIEW_H - 8;
const AMP = VIEW_H - 28;

function clamp01(x: number): number {
  return Math.min(1, Math.max(0, x));
}

interface StrokeChartProps {
  /** result.stroke.prob — [n60] in [0, 1]. */
  prob: number[];
  segments: SegmentInfo[];
  /** result.stroke.hz (60). */
  stepsHz: number;
  /** Current video position in ms — drives the playhead. */
  currentMs: number;
  /** result.video.duration_ms. */
  durationMs: number;
}

export default function StrokeChart({
  prob,
  segments,
  stepsHz,
  currentMs,
  durationMs,
}: StrokeChartProps): JSX.Element {
  const steps = prob.length;
  const denom = Math.max(1, steps - 1);

  // Geometry is memoised on the probability curve only — the playhead moves
  // on every animation frame while the video plays.
  const geometry = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i < steps; i++) {
      const p = Number.isFinite(prob[i]) ? clamp01(prob[i]) : 0;
      const x = ((i / denom) * VIEW_W).toFixed(1);
      const y = (BASE_Y - p * AMP).toFixed(1);
      pts.push(`${x},${y}`);
    }
    const line = pts.join(' ');
    return {
      line,
      area: steps > 0 ? `0,${VIEW_H} ${line} ${VIEW_W},${VIEW_H}` : '',
    };
  }, [prob, denom, steps]);

  const playheadPct = durationMs > 0 ? clamp01(currentMs / durationMs) * 100 : 0;
  const durationSec = Math.max(0, durationMs) / 1000;
  const ticks = [0, durationSec / 3, (2 * durationSec) / 3, durationSec];

  return (
    <div>
      <div className="chart">
        <svg
          viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
          preserveAspectRatio="none"
          role="img"
          aria-label="Stroke probability over the take"
        >
          {geometry.area !== '' && (
            <polygon points={geometry.area} fill="rgba(31,79,216,.16)" />
          )}
          {steps > 1 && (
            <polyline
              points={geometry.line}
              fill="none"
              stroke="#1F4FD8"
              strokeWidth={2.5}
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
        <div className="bands" aria-hidden="true">
          {segments.map((seg) => (
            <i
              key={seg.index}
              style={{
                left: `${(seg.start / denom) * 100}%`,
                width: `${((seg.end - seg.start) / denom) * 100}%`,
              }}
            />
          ))}
        </div>
        <div
          className="playhead"
          style={{ left: `${playheadPct}%` }}
          aria-hidden="true"
        />
        <div className="blab">
          <span>stroke probability · pen on paper</span>
          <span>
            {steps.toLocaleString('en-US')} steps @ {stepsHz} Hz
          </span>
        </div>
      </div>
      <div className="axes">
        {ticks.map((t, i) => (
          <span key={i}>{t.toFixed(1)} s</span>
        ))}
      </div>
      <div className="figcap">
        Fig. 2 — Stroke U-Net output with {segments.length} segmented character
        ranges shaded.
      </div>
    </div>
  );
}