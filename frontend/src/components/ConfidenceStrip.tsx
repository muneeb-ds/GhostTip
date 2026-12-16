/**
 * Per-segment confidence strip (Result screen): one .cell per segment —
 * serif raw char, mono confidence (2 decimals), 3 px confidence bar, and a
 * label that flips to "low confidence" (alert styling via .low) under 0.75.
 * Renders nothing when there are no segments.
 */
import type { CSSProperties } from 'react';
import type { SegmentInfo } from '../types';

/** Low-confidence threshold from docs/web.md section 4. */
const LOW_CONFIDENCE = 0.75;

/** CSS custom property (--strip-cols) typed for the grid column count. */
type StripStyle = CSSProperties & { '--strip-cols'?: number };

interface ConfidenceStripProps {
  segments: SegmentInfo[];
}

export default function ConfidenceStrip({
  segments,
}: ConfidenceStripProps): JSX.Element | null {
  if (segments.length === 0) return null;
  const stripStyle: StripStyle = { '--strip-cols': segments.length };
  // Beyond six cells a single row gets too tight for the mono labels, so the
  // strip switches to fixed-minimum tracks and wraps into extra rows.
  const many = segments.length > 6;
  return (
    <div className={many ? 'strip many' : 'strip'} style={stripStyle}>
      {segments.map((seg) => {
        const low = seg.confidence < LOW_CONFIDENCE;
        const pct = Math.min(100, Math.max(0, seg.confidence * 100));
        return (
          <div key={seg.index} className={low ? 'cell low' : 'cell'}>
            <div className="ch">
              {seg.raw_char}
              <small>{seg.confidence.toFixed(2)}</small>
            </div>
            <div className="cbar">
              <i style={{ width: `${pct}%` }} />
            </div>
            <div className="lab">
              {low ? 'low confidence' : `raw · ${seg.raw_char}`}
            </div>
          </div>
        );
      })}
    </div>
  );
}