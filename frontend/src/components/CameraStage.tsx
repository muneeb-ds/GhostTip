/**
 * Bordered camera stage: live preview, safe-zone guide overlay, live pen-tail
 * dot, REC pill, resolution pill, review clip, and camera error/enable state.
 * The guide is DOM-only — never drawn into the recording.
 */
import { useEffect, useState, type CSSProperties, type RefObject } from 'react';
import { formatDuration } from '../lib/format';

export type CameraState = 'idle' | 'requesting' | 'ready' | 'error';

interface CameraStageProps {
  stream: MediaStream | null;
  videoRef: RefObject<HTMLVideoElement>;
  cameraState: CameraState;
  cameraError: string | null;
  onEnableCamera: () => void;
  /** Live preflight tail position (camera-normalised), or null. */
  tail: [number, number] | null;
  recording: boolean;
  elapsedMs: number;
  reviewing: boolean;
  reviewUrl: string | null;
  /** e.g. "1280 × 720 · 30 FPS" */
  resolutionLabel: string | null;
}

export default function CameraStage({
  stream,
  videoRef,
  cameraState,
  cameraError,
  onEnableCamera,
  tail,
  recording,
  elapsedMs,
  reviewing,
  reviewUrl,
  resolutionLabel,
}: CameraStageProps): JSX.Element {
  const [aspect, setAspect] = useState<number>(16 / 9);
  const live = cameraState === 'ready' && stream !== null && !reviewing;

  // Attach the stream to the preview element and keep it playing. `live` is in
  // the deps because the <video> node is unmounted while reviewing; when it
  // comes back for a retake the stream has not changed but the element has.
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    if (live && stream) {
      if (v.srcObject !== stream) v.srcObject = stream;
      void v.play().catch(() => {
        /* autoplay retries on the next tick; muted previews are allowed */
      });
    } else if (v.srcObject) {
      v.srcObject = null;
    }
  }, [stream, videoRef, live]);

  const showDot = live && !recording && tail !== null;

  // Dot placement (contract): left = tx*100%, top = ty * videoWidth/videoHeight * 100%.
  const dotStyle: CSSProperties | undefined = showDot && tail
    ? {
        left: `${tail[0] * 100}%`,
        top: `${tail[1] * aspect * 100}%`,
      }
    : undefined;

  return (
    <div>
      <div className="stage" style={{ aspectRatio: String(aspect) }}>
        {live && !reviewing && (
          <video
            ref={videoRef}
            className="stage-video"
            autoPlay
            muted
            playsInline
            onLoadedMetadata={(e) => {
              const v = e.currentTarget;
              if (v.videoWidth > 0 && v.videoHeight > 0) {
                setAspect(v.videoWidth / v.videoHeight);
              }
            }}
          />
        )}
        {reviewing && reviewUrl !== null && (
          <video className="stage-video review" src={reviewUrl} controls playsInline />
        )}
        {live && (
          <div className="guide">
            <b>SAFE ZONE · HAND + UPPER PEN</b>
            <i />
            <i />
            <i />
            <i />
          </div>
        )}
        {showDot && tail && (
          <div className="taildot" style={dotStyle}>
            <span className="tt">
              tail · {tail[0].toFixed(3)}, {tail[1].toFixed(3)}
            </span>
          </div>
        )}
        {recording && (
          <div className="rec">
            <u />
            REC {formatDuration(elapsedMs)}
          </div>
        )}
        {cameraState === 'ready' && resolutionLabel !== null && !reviewing && (
          <div className="res">{resolutionLabel}</div>
        )}
        {cameraState !== 'ready' && (
          <div className="stage-msg">
            <div className="msg-text">
              {cameraState === 'requesting'
                ? 'Requesting camera…'
                : cameraState === 'error'
                  ? (cameraError ?? 'Camera unavailable.')
                  : 'Camera is off. Enable it to frame the pen.'}
            </div>
            {cameraState !== 'requesting' && (
              <button type="button" className="act" onClick={onEnableCamera}>
                {cameraState === 'error' ? 'Retry camera' : 'Enable camera'}
              </button>
            )}
          </div>
        )}
      </div>
      <div className="figcap">
        {reviewing
          ? 'Fig. 0 — Take review. Use it to decode, or take again.'
          : 'Fig. 0 — Live preview. Guide overlay is not recorded.'}
      </div>
    </div>
  );
}
