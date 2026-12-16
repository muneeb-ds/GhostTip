/**
 * Fig. 1 — the take with a pen-tail canvas overlay (Result screen).
 *
 * The <video> keeps native controls; an absolutely positioned, DPR-aware
 * <canvas> (pointer-events: none) draws on top, in step with playback:
 *  - pen-tail polyline tail[0..k] in #C4432B (3.5 px, round caps/joins);
 *  - the current frame as a filled dot with a white ring;
 *  - a label box per started segment near tail[start] (card fill, ink
 *    border — #C4432B when confidence < 0.75);
 *  - optionally the reconstructed hidden tip as dashed #1F4FD8 polylines.
 *
 * Video time maps to the 60 Hz track via
 * k = floor(clamp(t/duration, 0, 1) * (T - 1)). Coordinates are
 * camera-normalised by frame width on both axes, so mapping uses the
 * object-fit: cover displayed frame: px = ox + tx * frameW, py = oy + ty * frameW.
 *
 * Every playback event (loadedmetadata/timeupdate/seeked/play/pause) plus a
 * requestAnimationFrame loop while playing reports currentTime * 1000 through
 * onTimeChange so the stroke chart playhead stays in sync.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import type { SegmentInfo } from '../types';

const PEN_RED = '#C4432B';
const TIP_BLUE = '#1F4FD8';
const CARD_FILL = '#FBF9F4';
const INK = '#15191E';
const LOW_CONFIDENCE = 0.75;
const LABEL_FONT = '11px "SF Mono", ui-monospace, Menlo, Consolas, monospace';

function clamp01(x: number): number {
  return Math.min(1, Math.max(0, x));
}

interface VideoFigureProps {
  /** result.video.url */
  videoUrl: string;
  /** result.track.tail — [n60, 2], finite, camera-normalised. */
  tail: [number, number][];
  /** result.track.tip — [n60, 2]; null entries outside segments. */
  tip: ([number, number] | null)[];
  /** result.segments — label boxes are drawn for started segments. */
  segments: SegmentInfo[];
  /** result.video.duration_ms (falls back to the element's duration). */
  durationMs: number;
  /** Playback position in ms — keeps the Fig. 2 playhead in sync. */
  onTimeChange: (ms: number) => void;
}

export default function VideoFigure({
  videoUrl,
  tail,
  tip,
  segments,
  durationMs,
  onTimeChange,
}: VideoFigureProps): JSX.Element {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rafRef = useRef<number | null>(null);
  const [showTip, setShowTip] = useState(false);

  // Refs so the rAF loop / ResizeObserver always see the latest draw and
  // report callback without re-subscribing.
  const drawRef = useRef<() => void>(() => {});
  const reportRef = useRef(onTimeChange);
  useEffect(() => {
    reportRef.current = onTimeChange;
  }, [onTimeChange]);

  const draw = useCallback((): void => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (video === null || canvas === null) return;
    const ctx = canvas.getContext('2d');
    if (ctx === null) return;

    // DPR-aware backing store sized to the CSS box.
    const dpr = window.devicePixelRatio || 1;
    const cw = canvas.clientWidth;
    const ch = canvas.clientHeight;
    if (cw < 1 || ch < 1) return;
    const pw = Math.max(1, Math.round(cw * dpr));
    const ph = Math.max(1, Math.round(ch * dpr));
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (vw === 0 || vh === 0 || tail.length === 0) return;

    let durMs = durationMs;
    if (!(durMs > 0) && Number.isFinite(video.duration) && video.duration > 0) {
      durMs = video.duration * 1000;
    }

    // 60 Hz track index for the current playback position.
    const k =
      durMs > 0
        ? Math.min(
            tail.length - 1,
            Math.floor(clamp01((video.currentTime * 1000) / durMs) * (tail.length - 1)),
          )
        : 0;

    // object-fit: cover — the frame is scaled by max(cw/vw, ch/vh) and
    // centred. Both tail axes are normalised by frame *width*.
    const scale = Math.max(cw / vw, ch / vh);
    const frameW = vw * scale;
    const ox = (cw - frameW) / 2;
    const oy = (ch - vh * scale) / 2;
    const mapX = (tx: number): number => ox + tx * frameW;
    const mapY = (ty: number): number => oy + ty * frameW;

    // Pen-tail polyline up to the current frame.
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = PEN_RED;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i <= k; i++) {
      const p = tail[i];
      if (p === undefined || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) {
        started = false;
        continue;
      }
      const x = mapX(p[0]);
      const y = mapY(p[1]);
      if (started) ctx.lineTo(x, y);
      else {
        ctx.moveTo(x, y);
        started = true;
      }
    }
    ctx.stroke();

    // Current-frame dot with a white ring.
    const cur = tail[k];
    if (cur !== undefined && Number.isFinite(cur[0]) && Number.isFinite(cur[1])) {
      const x = mapX(cur[0]);
      const y = mapY(cur[1]);
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fillStyle = PEN_RED;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#FFFFFF';
      ctx.stroke();
    }

    // Reconstructed hidden tip (dashed blue) for segments started by k.
    if (showTip) {
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = TIP_BLUE;
      ctx.lineWidth = 2.5;
      for (const seg of segments) {
        if (seg.start > k) continue;
        const end = Math.min(seg.end, k + 1, tail.length);
        ctx.beginPath();
        let pen = false;
        for (let i = seg.start; i < end; i++) {
          const q = i < tip.length ? tip[i] : null;
          if (q === null || !Number.isFinite(q[0]) || !Number.isFinite(q[1])) {
            pen = false;
            continue;
          }
          const x = mapX(q[0]);
          const y = mapY(q[1]);
          if (pen) ctx.lineTo(x, y);
          else {
            ctx.moveTo(x, y);
            pen = true;
          }
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    // Segment label boxes near tail[start] for started segments.
    ctx.font = LABEL_FONT;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const seg of segments) {
      if (seg.start > k || seg.start >= tail.length) continue;
      const anchor = tail[seg.start];
      if (anchor === undefined) continue;
      const text = seg.raw_char;
      const tw = ctx.measureText(text).width;
      const bw = tw + 12;
      const bh = 18;
      let bx = mapX(anchor[0]) + 8;
      let by = mapY(anchor[1]) + 8;
      bx = Math.min(Math.max(bx, 2), Math.max(2, cw - bw - 2));
      by = Math.min(Math.max(by, 2), Math.max(2, ch - bh - 2));
      ctx.fillStyle = CARD_FILL;
      ctx.fillRect(bx, by, bw, bh);
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = seg.confidence < LOW_CONFIDENCE ? PEN_RED : INK;
      ctx.strokeRect(bx, by, bw, bh);
      ctx.fillStyle = INK;
      ctx.fillText(text, bx + bw / 2, by + bh / 2 + 0.5);
    }
  }, [tail, tip, segments, durationMs, showTip]);

  // Keep drawRef current and repaint whenever the drawing inputs change.
  useEffect(() => {
    drawRef.current = draw;
    draw();
  }, [draw]);

  /** Report the playback position and repaint the overlay. */
  const sync = useCallback((): void => {
    const video = videoRef.current;
    if (video === null) return;
    reportRef.current(video.currentTime * 1000);
    drawRef.current();
  }, []);

  const stopLoop = useCallback((): void => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  const startLoop = useCallback((): void => {
    if (rafRef.current !== null) return;
    const step = (): void => {
      sync();
      rafRef.current = requestAnimationFrame(step);
    };
    rafRef.current = requestAnimationFrame(step);
  }, [sync]);

  const pauseAndSync = useCallback((): void => {
    stopLoop();
    sync();
  }, [stopLoop, sync]);

  // Stop the animation loop on unmount.
  useEffect(() => stopLoop, [stopLoop]);

  // ResizeObserver keeps the canvas DPR-aware when the frame resizes.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas === null) return;
    const observer = new ResizeObserver(() => {
      drawRef.current();
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  return (
    <div className="fig">
      <div className="cam-wrap">
        <video
          ref={videoRef}
          controls
          playsInline
          preload="metadata"
          src={videoUrl}
          onLoadedMetadata={sync}
          onTimeUpdate={sync}
          onSeeked={sync}
          onPlay={startLoop}
          onPause={pauseAndSync}
          onEnded={pauseAndSync}
        />
        <canvas ref={canvasRef} className="ov" aria-hidden="true" />
      </div>
      <div className="figcap">
        Fig. 1 — Pen-tail track over the take. Dot = current frame. Boxes =
        recognised segment labels.
      </div>
      <div className="tip-toggle">
        <button
          type="button"
          className="linkbtn"
          aria-pressed={showTip}
          onClick={() => setShowTip((v) => !v)}
        >
          {showTip ? 'Hide reconstructed tip' : 'Show reconstructed tip'}
        </button>
        {showTip && (
          <span className="tip-note">
            Dashed blue = reconstructed hidden pen tip.
          </span>
        )}
      </div>
    </div>
  );
}