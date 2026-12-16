"""Pipeline-level tests for the GhostTip web backend (no HTTP layer).

A synthetic 30 fps clip is built from :func:`hh.cli._synthesize_text` +
:func:`hh.synth.video.render_pen_frames` (every 2nd 60 Hz sample -> 30 fps
frames, duration = n/30 s), encoded with ``cv2.VideoWriter`` and fed through
:func:`hh.web.pipeline.run_pipeline` with the real Inferencer (repo artifacts).
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from hh.cli import _synthesize_text
from hh.decode.decode import Inferencer
from hh.synth.video import render_pen_frames
from hh.web import pipeline

REPO_ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

pytestmark = pytest.mark.skipif(
    not (REPO_ARTIFACTS / "stroke_unet.pt").exists(),
    reason="repo artifacts not available",
)

WIDTH, HEIGHT = 640, 360


@pytest.fixture(scope="module")
def inferencer() -> Inferencer:
    return Inferencer.from_artifacts(REPO_ARTIFACTS, device="cpu")


# --------------------------------------------------------------------------
# clip builders
# --------------------------------------------------------------------------

def _write_clip(frames: list[np.ndarray], path: Path, fps: float = 30.0) -> Path:
    """Encode BGR frames to an mp4 with cv2.VideoWriter (mp4v)."""
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened(), "mp4v encoder unavailable"
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


def _pen_clip_frames(tail_60hz: np.ndarray, tmp: Path) -> list[np.ndarray]:
    """Render pen frames at every 2nd 60 Hz sample (=> ~30 fps)."""
    with tempfile.TemporaryDirectory(dir=tmp) as frames_dir:
        paths = render_pen_frames(
            np.asarray(tail_60hz)[::2], frames_dir, width=WIDTH, height=HEIGHT, fps=30, seed=0
        )
        return [cv2.imread(p) for p in paths]


def _record_notify(sink: list[tuple[str, str, str, int | None]]):
    def notify(key: str, state: str, detail: str, ms: int | None) -> None:
        sink.append((key, state, detail, ms))

    return notify


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def test_resolve_duration_ms():
    # browser wall clock wins when sane
    assert pipeline.resolve_duration_ms({"duration_ms": 21400}, 642, 30.0) == 21400.0
    # missing / non-positive -> fps_hint
    assert pipeline.resolve_duration_ms({"fps_hint": 15.0}, 300) == 20000.0
    assert pipeline.resolve_duration_ms({"duration_ms": -5, "fps_hint": 30.0}, 60) == 2000.0
    assert pipeline.resolve_duration_ms({"duration_ms": 0}, 90, 45.0) == 2000.0
    # no hint -> container fps -> 30 default
    assert pipeline.resolve_duration_ms({}, 60, 30.0) == 2000.0
    assert pipeline.resolve_duration_ms({}, 60) == 2000.0
    assert pipeline.resolve_duration_ms(None, 30) == 1000.0
    # junk values fall through
    assert pipeline.resolve_duration_ms({"duration_ms": "x", "fps_hint": None}, 60, 12.0) == 5000.0


def test_resample_track_fills_gaps_and_hits_exact_length():
    rng = np.random.default_rng(0)
    tail = rng.normal(size=(17, 2)).astype(np.float32)
    tail[3:6] = np.nan
    out = pipeline.resample_track(tail, 34)
    assert out.shape == (34, 2)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    # endpoints preserved by the linear resample
    assert np.allclose(out[0], tail[0])
    assert np.allclose(out[-1], tail[-1])
    # a fully NaN track is rejected
    with pytest.raises(ValueError):
        pipeline.resample_track(np.full((4, 2), np.nan), 10)


def test_resample_track_single_valid_frame_is_repeated():
    one = np.full((4, 2), np.nan, dtype=np.float32)
    one[2] = [0.3, 0.4]
    out = pipeline.resample_track(one, 6)
    assert out.shape == (6, 2)
    assert np.allclose(out, np.array([0.3, 0.4]))


def test_compute_warnings():
    assert pipeline.compute_warnings(0.9, 3, 0.9) == []
    warnings = pipeline.compute_warnings(0.5, 3, 0.9)
    assert [w["code"] for w in warnings] == ["low_coverage"]
    assert "50%" in warnings[0]["message"]
    warnings = pipeline.compute_warnings(0.9, 0, 0.0)
    assert [w["code"] for w in warnings] == ["no_segments"]
    warnings = pipeline.compute_warnings(0.9, 2, 0.4)
    assert [w["code"] for w in warnings] == ["low_confidence"]
    # low_confidence never co-occurs with no_segments; low_coverage can
    warnings = pipeline.compute_warnings(0.5, 0, 0.1)
    assert [w["code"] for w in warnings] == ["low_coverage", "no_segments"]


# --------------------------------------------------------------------------
# full pipeline with the real Inferencer
# --------------------------------------------------------------------------

def test_pipeline_synthetic_clip(tmp_path, inferencer):
    _, _, _, tail = _synthesize_text("door", seed=7)
    frames = _pen_clip_frames(tail, tmp_path)
    n = len(frames)
    assert n >= 20
    clip = _write_clip(frames, tmp_path / "clip.mp4")
    duration_ms = int(n / 30 * 1000)
    meta = {"duration_ms": duration_ms, "width": WIDTH, "height": HEIGHT, "fps_hint": 30.0}

    seen: list[tuple[str, str, str, int | None]] = []
    run = pipeline.run_pipeline(
        clip, inferencer, meta, _record_notify(seen), session_id="pipe-1"
    )
    result = run.result
    n60 = max(2, int(round(duration_ms / 1000 * 60)))

    # -- result schema ------------------------------------------------------
    for key in (
        "id", "created_at", "video", "track", "stroke", "segments",
        "text", "timings_ms", "warnings", "label", "media",
    ):
        assert key in result
    assert result["id"] == "pipe-1"
    assert result["video"]["frames"] == n
    assert result["video"]["width"] == WIDTH and result["video"]["height"] == HEIGHT
    assert result["video"]["duration_ms"] == duration_ms
    assert result["video"]["resampled_hz"] == 60
    assert result["video"]["url"] == "/api/sessions/pipe-1/media/video"

    # -- 60 Hz arrays -------------------------------------------------------
    assert run.tail60.shape == (n60, 2)
    assert run.tail60.dtype == np.float32
    assert np.isfinite(run.tail60).all()
    assert len(result["track"]["tail"]) == n60
    assert all(len(row) == 2 and np.isfinite(row).all() for row in result["track"]["tail"])
    assert len(result["stroke"]["prob"]) == n60
    assert all(0.0 <= p <= 1.0 for p in result["stroke"]["prob"])

    # -- tip: finite inside segments, null outside ---------------------------
    tip = result["track"]["tip"]
    assert len(tip) == n60
    inside = set()
    for seg in result["segments"]:
        assert 0 <= seg["start"] < seg["end"] <= n60
        inside.update(range(seg["start"], seg["end"]))
    for i, row in enumerate(tip):
        if i in inside:
            assert row is not None and len(row) == 2 and np.isfinite(row).all()
        else:
            assert row is None

    # -- segments / text -----------------------------------------------------
    assert len(result["segments"]) >= 1
    assert isinstance(result["text"]["raw"], str) and result["text"]["raw"]
    assert isinstance(result["text"]["corrected"], str)
    assert 0.0 <= result["text"]["mean_confidence"] <= 1.0
    for seg in result["segments"]:
        assert seg["raw_char"] in pipeline.CHARSET
        assert 0.0 <= seg["confidence"] <= 1.0

    # -- timings: every stage key present, integer milliseconds ---------------
    timings = result["timings_ms"]
    assert set(timings) == set(pipeline.STAGE_KEYS) | {"total"}
    assert all(isinstance(v, int) and v >= 0 for v in timings.values())

    # -- warnings are JSON-safe and well-formed --------------------------------
    json.dumps(result, allow_nan=False)  # must not raise on NaN
    for warning in result["warnings"]:
        assert warning["code"] in ("low_coverage", "no_segments", "low_confidence")
        assert isinstance(warning["message"], str) and warning["message"]

    # -- stage transitions ----------------------------------------------------
    states = {}
    for key, state, _detail, _ms in seen:
        states.setdefault(key, []).append(state)
    for key in ("decode", "track", "stroke", "segment", "recognise"):
        assert states[key][0] == "running"
        assert states[key][-1] == "done"
    assert states["spell"][-1] in ("done", "skipped")

    details = {key: detail for key, _state, detail, _ms in seen if detail}
    assert re.match(r"^\d+ frames · \d+×\d+ · [\d.]+ fps$", details["decode"])
    assert re.match(r"^\d+ / \d+ valid · [\d.]+% coverage$", details["track"])
    assert details["stroke"].endswith("steps at 60 Hz")
    assert details["segment"].endswith("character ranges found")
    assert details["recognise"].startswith("mean confidence") or details["recognise"] == "0 segments"

    # -- thumbnail ------------------------------------------------------------
    assert run.thumb_jpeg[:2] == b"\xff\xd8"


def test_pipeline_derives_duration_from_container_fps(tmp_path, inferencer):
    _, _, _, tail = _synthesize_text("hi", seed=2)
    frames = _pen_clip_frames(tail, tmp_path)
    n = len(frames)
    clip = _write_clip(frames, tmp_path / "clip.mp4")

    cap = cv2.VideoCapture(str(clip))
    container_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    run = pipeline.run_pipeline(clip, inferencer, {}, lambda *a: None, session_id="pipe-2")
    expected_n60 = max(2, int(round(n / container_fps * 60)))
    assert len(run.tail60) == expected_n60
    assert run.result["video"]["frames"] == n


def test_pipeline_single_frame_clip(tmp_path, inferencer):
    """1-frame video is fine: n60 = 2, spell skipped (no segments possible)."""
    _, _, _, tail = _synthesize_text("door", seed=7)
    frames = _pen_clip_frames(tail[:1], tmp_path)
    assert len(frames) == 1
    clip = _write_clip(frames, tmp_path / "clip.mp4")

    seen: list[tuple[str, str, str, int | None]] = []
    run = pipeline.run_pipeline(
        clip, inferencer, {"fps_hint": 30.0}, _record_notify(seen), session_id="pipe-3"
    )
    assert len(run.tail60) == 2
    assert np.isfinite(run.tail60).all()
    assert run.result["text"]["raw"] == ""
    states = {key: state for key, state, _d, _m in seen}
    assert states["spell"] == "skipped"
    spell_detail = next(d for k, s, d, _m in reversed(seen) if k == "spell")
    assert spell_detail == "no characters to correct"


def test_pipeline_no_pen_clip_fails_with_friendly_error(tmp_path, inferencer):
    """A clip without any pen raises the friendly tracking error at `track`."""
    rng = np.random.default_rng(0)
    frames = [
        np.clip(235 + rng.normal(0.0, 2.0, (HEIGHT, WIDTH, 3)), 0, 255).astype(np.uint8)
        for _ in range(12)
    ]
    clip = _write_clip(frames, tmp_path / "nopen.mp4")

    seen: list[tuple[str, str, str, int | None]] = []
    with pytest.raises(pipeline.PipelineError) as excinfo:
        pipeline.run_pipeline(clip, inferencer, {}, _record_notify(seen), session_id="pipe-4")
    assert str(excinfo.value) == pipeline.NO_PEN_MESSAGE

    states = {}
    for key, state, _detail, _ms in seen:
        states.setdefault(key, []).append(state)
    assert states["decode"][-1] == "done"
    assert states["track"][-1] == "error"
    # later stages stay pending (they never emit a transition at all)
    for key in ("stroke", "segment", "recognise", "spell"):
        assert key not in states or states[key] == ["pending"]


def test_render_tracked_video(tmp_path):
    """Annotated MP4 renders at native fps, decodes back, leaves no temp files."""
    _, _, _, tail = _synthesize_text("hi", seed=5)
    frames = _pen_clip_frames(tail[::2], tmp_path)
    n = len(frames)
    clip = _write_clip(frames, tmp_path / "clip.mp4")

    n60 = 2 * n
    tail60 = pipeline.resample_track(np.asarray(tail)[::2], n60)
    tip_frame = np.full((n60, 2), np.nan, dtype=np.float32)
    tip_frame[: n60 // 2] = tail60[: n60 // 2] + 0.01

    out = tmp_path / "tracked.mp4"
    pipeline.render_tracked_video(
        video_path=clip,
        out_path=out,
        tail=tail60,
        tip_frame=tip_frame,
        raw_text="hi",
        corrected_text="hi",
        segment_chars=["h", "i"],
    )
    assert out.is_file() and out.stat().st_size > 0
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n
    assert abs(cap.get(cv2.CAP_PROP_FPS) - 30.0) < 1.0
    cap.release()
    assert not [p for p in tmp_path.iterdir() if ".part" in p.name]
