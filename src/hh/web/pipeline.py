"""Session pipeline: decode -> track -> resample 60 Hz -> infer -> result.

Pure logic (no FastAPI imports).  Heavy work is expected to run inside a
background worker thread; :func:`run_pipeline` reports stage transitions
through the ``notify`` callback supplied by the job manager and returns the
``result.json`` payload plus the artefacts the worker persists.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..decode.decode import Inferencer, Prediction, resample_sequence
from ..schema import CHARSET
from ..track.pen_tail import track_frames
from .store import utc_now_iso

logger = logging.getLogger("hh.web")

# Fixed stage order/keys/labels (docs/web.md section 2).
STAGES: tuple[tuple[str, str], ...] = (
    ("decode", "Decode frames"),
    ("track", "Track pen tail"),
    ("stroke", "Detect strokes"),
    ("segment", "Segment characters"),
    ("recognise", "Reconstruct & recognise"),
    ("spell", "Spell correct"),
)
STAGE_KEYS: tuple[str, ...] = tuple(key for key, _ in STAGES)

# The research models were trained on 60 Hz sequences.
TARGET_HZ = 60

NO_PEN_MESSAGE = "No pen was detected in any frame. Check lighting and framing, then retake."
NO_FRAMES_MESSAGE = "No video frames could be decoded."

# Stage that follows each Inferencer progress event (running-state bookkeeping).
_NEXT_STAGE: dict[str, str | None] = {
    "stroke": "segment",
    "segment": "recognise",
    "recognise": "spell",
    "spell": None,
}

# BGR colours for the annotated render (#C4432B tail, #1F4FD8 tip).
_TAIL_BGR = (43, 67, 196)
_TIP_BGR = (216, 79, 31)
_LEGEND_BGR = (24, 26, 30)
_LEGEND_TEXT_BGR = (235, 235, 230)
_LEGEND_SUB_BGR = (176, 181, 188)

# notify(stage_key, state, detail, ms)
Notify = Callable[[str, str, str, int | None], None]


class PipelineError(RuntimeError):
    """A pipeline failure carrying a human-readable message."""


@dataclass
class PipelineRun:
    """Everything the job worker needs to persist for one session."""

    result: dict[str, Any]
    tail60: np.ndarray
    thumb_jpeg: bytes


# ---------------------------------------------------------------------------
# helpers (exported for tests)
# ---------------------------------------------------------------------------
def resolve_duration_ms(meta: dict[str, Any] | None, n_frames: int, container_fps: float | None = None) -> float:
    """Browser wall-clock duration when sane, else ``n_frames / fps * 1000``.

    ``fps`` falls back from ``meta.fps_hint`` to the container fps to 30.
    """
    raw = (meta or {}).get("duration_ms")
    try:
        duration = float(raw)
    except (TypeError, ValueError):
        duration = 0.0
    if duration > 0.0:
        return duration
    try:
        fps = float((meta or {}).get("fps_hint"))
    except (TypeError, ValueError):
        fps = 0.0
    if not np.isfinite(fps) or fps <= 0.0:
        fps = container_fps if container_fps and container_fps > 0.0 else 30.0
    return n_frames / fps * 1000.0


def resample_track(tail: np.ndarray, n_out: int) -> np.ndarray:
    """Fill tracker NaN gaps, then linearly resample ``[n, 2]`` to ``[n_out, 2]``.

    NaN gaps are interpolated over the frame-index axis first (a single valid
    frame is repeated); the result is finite float32 in camera-normalised
    coordinates.  Raises ``ValueError`` when the track has no valid frames.
    """
    tail = np.asarray(tail, dtype=np.float32)
    if tail.ndim != 2 or tail.shape[1] != 2:
        raise ValueError(f"expected [n, 2] track, got {tail.shape}")
    n = len(tail)
    if n == 0:
        raise ValueError("cannot resample an empty track")
    bad = ~np.isfinite(tail).all(axis=1)
    if bad.all():
        raise ValueError("pen-tail track has no valid frames")
    filled = tail.copy()
    if bad.any():
        good = np.where(~bad)[0]
        t = np.arange(n)
        for c in range(2):
            filled[bad, c] = np.interp(t[bad], good, tail[good, c])
    return resample_sequence(filled, n_out)


def compute_warnings(coverage: float, n_segments: int, mean_confidence: float) -> list[dict[str, str]]:
    """Warning list for one result (docs/web.md section 1)."""
    warnings: list[dict[str, str]] = []
    if coverage < 0.60:
        warnings.append(
            {
                "code": "low_coverage",
                "message": (
                    f"Pen tail was detected in only {coverage * 100:.0f}% of frames — results may be "
                    "unreliable. Try a plain light background and keep the pen in the guide."
                ),
            }
        )
    if n_segments == 0:
        warnings.append(
            {
                "code": "no_segments",
                "message": "No handwriting strokes were found. Make sure the pen moves inside the guide while recording.",
            }
        )
    elif mean_confidence < 0.60:
        warnings.append(
            {
                "code": "low_confidence",
                "message": "Character confidence is low — treat this output as a rough guess.",
            }
        )
    return warnings


def _ms_since(start: float) -> int:
    return int(round((time.perf_counter() - start) * 1000.0))


# ---------------------------------------------------------------------------
# decode / track
# ---------------------------------------------------------------------------
def _decode_video(video_path: Path) -> tuple[list[np.ndarray], int, int, float | None]:
    """Read every frame of ``video_path``; raise ``PipelineError`` when empty."""
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        if not cap.isOpened():
            raise PipelineError(NO_FRAMES_MESSAGE)
        container_fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise PipelineError(NO_FRAMES_MESSAGE)
    height, width = frames[0].shape[:2]
    if not np.isfinite(container_fps) or container_fps <= 0.0:
        container_fps = None
    return frames, int(width), int(height), float(container_fps) if container_fps else None


def _run_inference(
    inferencer: Inferencer,
    tail60: np.ndarray,
    notify: Notify,
    timings: dict[str, int],
) -> Prediction:
    """Call ``Inferencer.predict`` bridging its progress events to stage states."""
    state = {"t_prev": time.perf_counter(), "current": "stroke"}
    notify("stroke", "running", "", None)

    def progress(stage_key: str, info: dict[str, Any]) -> None:
        now = time.perf_counter()
        ms = int(round((now - state["t_prev"]) * 1000.0))
        state["t_prev"] = now
        state["current"] = _NEXT_STAGE.get(stage_key) or stage_key
        timings[stage_key] = ms
        if stage_key == "spell" and not info.get("raw"):
            notify("spell", "skipped", "no characters to correct", ms)
        else:
            notify(stage_key, "done", _stage_detail(stage_key, info), ms)
        nxt = _NEXT_STAGE.get(stage_key)
        if nxt is not None:
            notify(nxt, "running", "", None)

    try:
        return inferencer.predict(tail60, progress=progress)
    except Exception as exc:
        notify(state["current"], "error", "", None)
        raise PipelineError(str(exc) or exc.__class__.__name__) from exc


def _stage_detail(stage_key: str, info: dict[str, Any]) -> str:
    """Human-readable detail line for one inference stage (docs/web.md)."""
    if stage_key == "stroke":
        return f"stroke U-Net · {int(info.get('steps', 0)):,} steps at 60 Hz"
    if stage_key == "segment":
        return f"{int(info.get('count', 0))} character ranges found"
    if stage_key == "recognise":
        if int(info.get("count", 0)) == 0:
            return "0 segments"
        return f"mean confidence {float(info.get('mean_confidence', 0.0)):.2f}"
    if stage_key == "spell":
        return f"\"{info.get('raw', '')}\" → \"{info.get('corrected', '')}\""
    return ""


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------
def run_pipeline(
    video_path: str | Path,
    inferencer: Inferencer,
    meta: dict[str, Any] | None,
    notify: Notify,
    *,
    session_id: str,
) -> PipelineRun:
    """Run the full decode-to-text pipeline for one uploaded video.

    ``notify`` receives ``(stage_key, state, detail, ms)`` transitions.  Raises
    :class:`PipelineError` with a human-readable message on failure.
    """
    meta = meta or {}
    t_start = time.perf_counter()
    timings: dict[str, int] = {}

    # -- decode -------------------------------------------------------------
    notify("decode", "running", "", None)
    t0 = time.perf_counter()
    try:
        frames, width, height, container_fps = _decode_video(Path(video_path))
    except PipelineError:
        notify("decode", "error", "", None)
        raise
    except Exception as exc:
        notify("decode", "error", "", None)
        raise PipelineError(NO_FRAMES_MESSAGE) from exc
    n = len(frames)
    duration_ms = resolve_duration_ms(meta, n, container_fps)
    fps_effective = n / (duration_ms / 1000.0)
    n60 = max(2, int(round(duration_ms / 1000.0 * TARGET_HZ)))
    timings["decode"] = _ms_since(t0)
    notify("decode", "done", f"{n} frames · {width}×{height} · {fps_effective:.1f} fps", timings["decode"])

    # -- track + 60 Hz resample ----------------------------------------------
    notify("track", "running", "", None)
    t0 = time.perf_counter()
    try:
        tail_raw = track_frames(frames)
    except Exception as exc:
        notify("track", "error", "", None)
        raise PipelineError(str(exc) or "pen-tail tracking failed") from exc
    valid_frames = int(np.isfinite(tail_raw).all(axis=1).sum())
    if valid_frames == 0:
        notify("track", "error", "", None)
        raise PipelineError(NO_PEN_MESSAGE)
    coverage = valid_frames / n
    tail60 = resample_track(tail_raw, n60)
    timings["track"] = _ms_since(t0)
    notify("track", "done", f"{valid_frames} / {n} valid · {coverage * 100:.1f}% coverage", timings["track"])

    # -- stroke / segment / recognise / spell (inside Inferencer.predict) ----
    pred = _run_inference(inferencer, tail60, notify, timings)

    labels = [int(i) for i in pred.labels]
    probs = [float(p) for p in pred.probs]
    segments = [(int(s), int(e)) for s, e in pred.segments]
    raw = pred.raw_text
    corrected = pred.text
    mean_confidence = float(np.mean(probs)) if probs else 0.0

    tip_frame = pred.tip_frame
    if tip_frame is None:
        tip_frame = np.full((len(tail60), 2), np.nan, dtype=np.float32)
    tip_frame = np.asarray(tip_frame, dtype=np.float32)

    base = f"/api/sessions/{session_id}"
    media = {
        "video_url": f"{base}/media/video",
        "thumbnail_url": f"{base}/media/thumbnail",
        "tracked_video_url": f"{base}/media/tracked.mp4",
    }
    timings["total"] = _ms_since(t_start)
    timings_ms = {key: int(timings.get(key, 0)) for key in STAGE_KEYS}
    timings_ms["total"] = timings["total"]

    result: dict[str, Any] = {
        "id": session_id,
        "created_at": meta.get("created_at") or utc_now_iso(),
        "video": {
            "frames": n,
            "width": width,
            "height": height,
            "duration_ms": int(round(duration_ms)),
            "fps_effective": round(fps_effective, 2),
            "resampled_hz": TARGET_HZ,
            "url": media["video_url"],
        },
        "track": {
            "valid_frames": valid_frames,
            "coverage": round(coverage, 3),
            "hz": TARGET_HZ,
            "tail": [[round(float(x), 5), round(float(y), 5)] for x, y in tail60],
            "tip": [
                None if not np.isfinite(row).all() else [round(float(row[0]), 5), round(float(row[1]), 5)]
                for row in tip_frame
            ],
        },
        "stroke": {
            "hz": TARGET_HZ,
            "prob": [round(float(p), 4) for p in np.asarray(pred.stroke_prob, dtype=np.float32)],
        },
        "segments": [
            {
                "index": i,
                "start": s,
                "end": e,
                "raw_char": CHARSET[labels[i]],
                "confidence": round(probs[i], 4),
            }
            for i, (s, e) in enumerate(segments)
        ],
        "text": {
            "raw": raw,
            "corrected": corrected,
            "mean_confidence": round(mean_confidence, 3),
        },
        "timings_ms": timings_ms,
        "warnings": compute_warnings(coverage, len(segments), mean_confidence),
        "label": meta.get("label"),
        "media": media,
    }

    # -- thumbnail (one decoded frame, e.g. frames[n // 3]) ------------------
    ok, buf = cv2.imencode(".jpg", frames[n // 3])
    if not ok:
        raise PipelineError("Thumbnail encoding failed.")
    return PipelineRun(result=result, tail60=tail60, thumb_jpeg=buf.tobytes())


# ---------------------------------------------------------------------------
# annotated tracked.mp4 renderer
# ---------------------------------------------------------------------------
def render_tracked_video(
    *,
    video_path: str | Path,
    out_path: str | Path,
    tail: np.ndarray,
    tip_frame: np.ndarray | None,
    raw_text: str,
    corrected_text: str,
    segment_chars: list[str],
) -> None:
    """Render the annotated MP4 at the source video's native fps.

    Draws the pen-tail trail up to the current frame, the current-tail dot and
    the reconstructed-tip path (finite parts only), plus a bottom legend strip
    with the raw/corrected text and each segment's character.  Writes to a
    temp path and renames, so concurrent renders cannot corrupt the cache.
    Raises ``RuntimeError`` when the mp4v encoder is unavailable.
    """
    video_path, out_path = Path(video_path), Path(out_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open source video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    tail = np.asarray(tail, dtype=np.float32)
    legend = (
        f"raw: {raw_text}   corrected: {corrected_text}",
        "chars: " + (" ".join(segment_chars) if segment_chars else "-"),
    )
    # Temp file keeps the .mp4 suffix: OpenCV picks the container from the
    # extension, and the atomic rename below must not corrupt the cache.
    tmp_path = out_path.parent / f"{out_path.stem}.{os.getpid()}.{threading.get_ident()}.part{out_path.suffix}"
    writer: cv2.VideoWriter | None = None
    try:
        width = height = None
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise RuntimeError("mp4v video encoder unavailable in this OpenCV build")
            _draw_overlay(frame, i=index, fps=fps, tail=tail, tip_frame=tip_frame, legend=legend)
            writer.write(frame)
            index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if writer is None:
        raise RuntimeError(NO_FRAMES_MESSAGE)
    if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError("tracked-video render produced no output")
    os.replace(tmp_path, out_path)


def _draw_overlay(
    frame: np.ndarray,
    *,
    i: int,
    fps: float,
    tail: np.ndarray,
    tip_frame: np.ndarray | None,
    legend: tuple[str, str],
) -> None:
    """Draw tail trail, current dot, tip path and legend onto one BGR frame.

    Video frame ``i`` sits at time ``i / fps``; the matching 60 Hz track index
    is ``i * 60 / fps`` (clamped), so overlays stay in step with playback.
    """
    h, w = frame.shape[:2]
    n60 = len(tail)
    k = min(n60 - 1, int(i * TARGET_HZ / max(fps, 1e-6)))
    radius = max(4, int(w * 0.006))

    trail = tail[: k + 1]
    if len(trail) >= 2:
        pts = np.round(trail * w).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], False, _TAIL_BGR, max(2, radius // 2), cv2.LINE_AA)
    cx, cy = (int(round(tail[k, 0] * w)), int(round(tail[k, 1] * w)))
    cv2.circle(frame, (cx, cy), radius, _TAIL_BGR, -1, cv2.LINE_AA)

    if tip_frame is not None:
        prev = None
        for j in range(min(k + 1, len(tip_frame))):
            row = tip_frame[j]
            if np.isfinite(row).all():
                point = (float(row[0]) * w, float(row[1]) * w)
                if prev is not None:
                    cv2.line(
                        frame,
                        (int(round(prev[0])), int(round(prev[1]))),
                        (int(round(point[0])), int(round(point[1]))),
                        _TIP_BGR,
                        max(2, radius // 3),
                        cv2.LINE_AA,
                    )
                prev = point
            else:
                prev = None

    strip = max(28, int(h * 0.09))
    cv2.rectangle(frame, (0, h - strip), (w, h), _LEGEND_BGR, -1)
    scale = strip / 46.0
    thickness = max(1, int(scale))
    cv2.putText(
        frame, legend[0], (10, h - strip + int(strip * 0.40)),
        cv2.FONT_HERSHEY_SIMPLEX, scale, _LEGEND_TEXT_BGR, thickness, cv2.LINE_AA,
    )
    cv2.putText(
        frame, legend[1], (10, h - strip + int(strip * 0.82)),
        cv2.FONT_HERSHEY_SIMPLEX, scale * 0.85, _LEGEND_SUB_BGR, thickness, cv2.LINE_AA,
    )
