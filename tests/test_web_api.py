"""HTTP API tests for the GhostTip web backend (FastAPI TestClient).

The main upload -> status -> result -> media -> label -> list flow runs the
real pipeline against the repo artifacts on a short synthetic clip; a
deterministic stub inferencer covers the "still processing" 409 path so the
conflict is not racy.  Kept fast (< ~40 s total).
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from hh.cli import _synthesize_text
from hh.decode.decode import Prediction
from hh.schema import CHARSET
from hh.synth.video import render_pen_frames
from hh.web import Settings, create_app, pipeline

REPO_ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
WIDTH, HEIGHT = 640, 360

pytestmark = pytest.mark.skipif(
    not (REPO_ARTIFACTS / "stroke_unet.pt").exists(),
    reason="repo artifacts not available",
)

EXPECTED_STAGES = [
    ("decode", "Decode frames"),
    ("track", "Track pen tail"),
    ("stroke", "Detect strokes"),
    ("segment", "Segment characters"),
    ("recognise", "Reconstruct & recognise"),
    ("spell", "Spell correct"),
]


# --------------------------------------------------------------------------
# fixtures / helpers
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """Short synthetic mp4 clip (every 2nd 60 Hz sample => ~30 fps)."""
    tmp = tmp_path_factory.mktemp("api-clip")
    _, _, _, tail = _synthesize_text("ok", seed=3)
    frames_tail = np.asarray(tail, dtype=np.float32)[::2]
    n = len(frames_tail)
    paths = render_pen_frames(
        frames_tail, str(tmp / "frames"), width=WIDTH, height=HEIGHT, fps=30, seed=0
    )
    clip_path = tmp / "clip.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (WIDTH, HEIGHT))
    assert writer.isOpened(), "mp4v encoder unavailable"
    for p in paths:
        writer.write(cv2.imread(p))
    writer.release()
    return clip_path.read_bytes(), n, int(n / 30 * 1000)


class _UnusedStub:
    """Inferencer stand-in for disk-only tests; never called."""

    def predict(self, *args, **kwargs):  # pragma: no cover
        raise AssertionError("inferencer should not be called in this test")


class _BlockingStub:
    """Inferencer stand-in that blocks inside ``predict`` until released."""

    def __init__(self) -> None:
        self.release = threading.Event()

    def predict(self, tail, *, spell=True, segments=None, progress=None):
        self.release.wait(timeout=60)
        t = len(tail)
        if progress is not None:
            progress("stroke", {"steps": t, "pen_down_frac": 0.0})
            progress("segment", {"count": 0, "segments": []})
            progress("recognise", {"count": 0, "mean_confidence": 0.0})
            progress("spell", {"raw": "", "corrected": ""})
        nan = np.full((t, 2), np.nan, dtype=np.float32)
        return Prediction(
            raw_text="", text="", labels=[], probs=[], segments=[],
            stroke_prob=np.full(t, 0.5, dtype=np.float32), tip=nan.copy(), tip_frame=nan,
        )


def _make_client(tmp_path, *, inferencer=None):
    settings = Settings(
        artifacts_dir=str(REPO_ARTIFACTS),
        sessions_dir=str(tmp_path / "sessions"),
        frontend_dist=str(tmp_path / "no-dist"),  # nonexistent: no static mount
        device="cpu",
    )
    return TestClient(create_app(settings, inferencer=inferencer))


def _poll_status(client, session_id, timeout=60.0):
    """Poll ``GET status`` until a final state (deadline-bounded)."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        r = client.get(f"/api/sessions/{session_id}/status")
        assert r.status_code == 200, r.text
        last = r.json()
        if last["status"] in ("done", "error"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"session {session_id} never reached a final state: {last}")


def _pen_jpeg() -> bytes:
    """A light frame with a dark elongated pen stub (tracker target)."""
    frame = np.full((HEIGHT, WIDTH, 3), 220, np.uint8)
    cv2.rectangle(frame, (300, 90), (322, 260), (40, 35, 30), -1)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


# --------------------------------------------------------------------------
# health / preflight
# --------------------------------------------------------------------------

def test_health(tmp_path):
    with _make_client(tmp_path) as client:
        r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["models"] == {"stroke": True, "recon": True, "clf": True}
    assert body["device"] == "cpu"
    assert body["version"]
    assert body["sessions_dir"].endswith("sessions")
    assert body["artifacts_dir"].endswith("artifacts")


def test_preflight(tmp_path):
    with _make_client(tmp_path, inferencer=_UnusedStub()) as client:
        r = client.post("/api/preflight", files={"frame": ("f.jpg", _pen_jpeg(), "image/jpeg")})
        assert r.status_code == 200
        body = r.json()
        assert body["detected"] is True
        x, y = body["tail"]
        assert isinstance(x, float) and isinstance(y, float)
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0

        # uniform light frame: no pen
        plain = np.full((HEIGHT, WIDTH, 3), 228, np.uint8)
        ok, buf = cv2.imencode(".jpg", plain)
        assert ok
        r2 = client.post("/api/preflight", files={"frame": ("p.jpg", buf.tobytes(), "image/jpeg")})
        assert r2.status_code == 200
        assert r2.json() == {"detected": False, "tail": None}

        # undecodable blob -> 400
        r3 = client.post("/api/preflight", files={"frame": ("x.jpg", b"not an image", "image/jpeg")})
        assert r3.status_code == 400
        assert isinstance(r3.json().get("detail"), str)


# --------------------------------------------------------------------------
# upload validation
# --------------------------------------------------------------------------

def test_upload_empty_video_400(tmp_path):
    with _make_client(tmp_path, inferencer=_UnusedStub()) as client:
        r = client.post("/api/sessions", files={"video": ("take.mp4", b"", "video/mp4")})
    assert r.status_code == 400
    assert isinstance(r.json().get("detail"), str)


def test_upload_bad_meta_400(tmp_path, clip):
    data, _n, _d = clip
    with _make_client(tmp_path, inferencer=_UnusedStub()) as client:
        r = client.post(
            "/api/sessions",
            files={"video": ("take.mp4", data, "video/mp4")},
            data={"meta": "not json"},
        )
    assert r.status_code == 400
    assert isinstance(r.json().get("detail"), str)


# --------------------------------------------------------------------------
# main flow: upload -> status -> result -> media -> label -> list
# --------------------------------------------------------------------------

def test_upload_poll_result_media_label_list(tmp_path, clip):
    data, n_frames, duration_ms = clip
    n60 = max(2, int(round(duration_ms / 1000 * 60)))

    with _make_client(tmp_path) as client:
        r = client.post(
            "/api/sessions",
            files={"video": ("take.mp4", data, "video/mp4")},
            data={"meta": json.dumps(
                {"duration_ms": duration_ms, "width": WIDTH, "height": HEIGHT, "fps_hint": 30.0}
            )},
        )
        assert r.status_code == 202
        session_id = r.json()["id"]
        assert r.json()["status"] == "queued"
        assert re.match(r"^\d{8}-\d{6}-[0-9a-f]{6}$", session_id)

        # -- status: fixed stage list, everything finished -------------------
        snap = _poll_status(client, session_id)
        assert snap["status"] == "done"
        assert snap["stage"] is None
        assert snap["error"] is None
        assert [(s["key"], s["label"]) for s in snap["stages"]] == EXPECTED_STAGES
        for stage in snap["stages"]:
            assert stage["state"] in ("done", "skipped")
            if stage["state"] == "done":
                assert isinstance(stage["ms"], int) and stage["ms"] >= 0
                assert isinstance(stage["detail"], str) and stage["detail"]

        # -- result -----------------------------------------------------------
        r = client.get(f"/api/sessions/{session_id}/result")
        assert r.status_code == 200
        assert "NaN" not in r.text  # JSON-safe output
        result = r.json()
        assert result["id"] == session_id
        assert result["video"]["frames"] == n_frames
        assert result["video"]["width"] == WIDTH and result["video"]["height"] == HEIGHT
        assert result["video"]["duration_ms"] == duration_ms
        assert result["video"]["resampled_hz"] == 60
        assert result["video"]["url"] == f"/api/sessions/{session_id}/media/video"
        assert len(result["track"]["tail"]) == n60
        assert all(row is not None and len(row) == 2 for row in result["track"]["tail"])
        assert len(result["stroke"]["prob"]) == n60
        assert all(0.0 <= p <= 1.0 for p in result["stroke"]["prob"])
        assert len(result["track"]["tip"]) == n60
        for row in result["track"]["tip"]:
            assert row is None or len(row) == 2  # nulls allowed outside segments
        assert set(result["timings_ms"]) == set(pipeline.STAGE_KEYS) | {"total"}
        assert all(isinstance(v, int) for v in result["timings_ms"].values())
        assert isinstance(result["text"]["raw"], str)
        assert isinstance(result["text"]["corrected"], str)
        assert 0.0 <= result["text"]["mean_confidence"] <= 1.0
        for seg in result["segments"]:
            assert 0 <= seg["start"] < seg["end"] <= n60
            assert seg["raw_char"] in CHARSET
            assert 0.0 <= seg["confidence"] <= 1.0
        for warning in result["warnings"]:
            assert warning["code"] in ("low_coverage", "no_segments", "low_confidence")
        assert result["label"] is None
        assert set(result["media"]) == {"video_url", "thumbnail_url", "tracked_video_url"}
        for url in result["media"].values():
            assert url.startswith(f"/api/sessions/{session_id}/media/")

        # -- on-disk artefacts -------------------------------------------------
        sess_dir = tmp_path / "sessions" / session_id
        assert (sess_dir / "result.json").is_file()
        tail_saved = np.load(sess_dir / "tail.npy")
        assert tail_saved.shape == (n60, 2) and tail_saved.dtype == np.float32
        assert (sess_dir / "thumb.jpg").read_bytes()[:2] == b"\xff\xd8"

        # -- media: video (inline + Range), thumbnail, tracked.mp4 -------------
        r = client.get(result["media"]["video_url"])
        assert r.status_code == 200
        assert r.headers["content-type"] == "video/mp4"
        assert r.headers["content-length"] == str(len(data))
        r_range = client.get(result["media"]["video_url"], headers={"Range": "bytes=0-99"})
        assert r_range.status_code == 206
        assert len(r_range.content) == 100

        r = client.get(result["media"]["thumbnail_url"])
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/jpeg"
        assert r.content[:2] == b"\xff\xd8"

        r = client.get(result["media"]["tracked_video_url"])
        assert r.status_code == 200
        assert r.headers["content-type"] == "video/mp4"
        assert len(r.content) > 0
        assert (sess_dir / "tracked.mp4").is_file()  # cached
        r2 = client.get(result["media"]["tracked_video_url"])
        assert r2.status_code == 200

        # -- label: set, then clear ---------------------------------------------
        r = client.post(f"/api/sessions/{session_id}/label", json={"text": "  ok take  "})
        assert r.status_code == 200
        assert r.json() == {"id": session_id, "label": "ok take"}
        labels_txt = (sess_dir / "labels.txt").read_text()
        assert labels_txt.startswith("# ground truth label for this take (GhostTip web capture)\n")
        assert "ok take" in labels_txt
        meta = json.loads((sess_dir / "meta.json").read_text())
        assert meta["label"] == "ok take"

        r = client.post(f"/api/sessions/{session_id}/label", json={"text": "   "})
        assert r.status_code == 200
        assert r.json()["label"] is None
        assert not (sess_dir / "labels.txt").exists()

        # -- sessions list --------------------------------------------------------
        r = client.get("/api/sessions")
        sessions = r.json()["sessions"]
        assert len(sessions) == 1
        entry = sessions[0]
        assert entry["id"] == session_id
        assert entry["status"] == "done"
        assert entry["text"] == result["text"]["corrected"]
        assert entry["raw_text"] == result["text"]["raw"]
        assert entry["mean_confidence"] == result["text"]["mean_confidence"]
        assert entry["frames"] == n_frames
        assert entry["coverage"] == result["track"]["coverage"]
        assert entry["duration_ms"] == duration_ms
        assert entry["label"] is None
        assert entry["created_at"]
        assert entry["thumbnail_url"] == f"/api/sessions/{session_id}/media/thumbnail"

        r = client.get("/api/sessions", params={"limit": 1})
        assert len(r.json()["sessions"]) == 1


# --------------------------------------------------------------------------
# 404 / 409 paths
# --------------------------------------------------------------------------

def test_unknown_and_invalid_ids_404(tmp_path):
    with _make_client(tmp_path, inferencer=_UnusedStub()) as client:
        unknown = "20260101-000000-aaa111"  # valid format, no directory
        assert client.get(f"/api/sessions/{unknown}/status").status_code == 404
        assert client.get(f"/api/sessions/{unknown}/result").status_code == 404
        assert client.get(f"/api/sessions/{unknown}/media/video").status_code == 404
        assert client.get(f"/api/sessions/{unknown}/media/thumbnail").status_code == 404
        assert client.get(f"/api/sessions/{unknown}/media/tracked.mp4").status_code == 404
        assert client.post(f"/api/sessions/{unknown}/label", json={"text": "x"}).status_code == 404

        bad = "bad..id"  # invalid format
        assert client.get(f"/api/sessions/{bad}/status").status_code == 404
        assert client.get("/api/sessions").json() == {"sessions": []}


def test_result_before_done_409(tmp_path, clip):
    data, _n, _d = clip
    stub = _BlockingStub()
    settings = Settings(
        artifacts_dir=str(REPO_ARTIFACTS),
        sessions_dir=str(tmp_path / "sessions"),
        frontend_dist=str(tmp_path / "no-dist"),
        device="cpu",
    )
    with TestClient(create_app(settings, inferencer=stub)) as client:
        r = client.post("/api/sessions", files={"video": ("take.mp4", data, "video/mp4")})
        assert r.status_code == 202
        session_id = r.json()["id"]

        # job is queued/processing while the stub blocks in predict
        r = client.get(f"/api/sessions/{session_id}/result")
        assert r.status_code == 409
        assert r.json()["detail"] == "Session is still processing"
        r = client.get(f"/api/sessions/{session_id}/media/tracked.mp4")
        assert r.status_code == 409

        stub.release.set()
        snap = _poll_status(client, session_id)
        assert snap["status"] == "done"
        r = client.get(f"/api/sessions/{session_id}/result")
        assert r.status_code == 200


def test_status_reconstructed_from_disk(tmp_path):
    sessions = tmp_path / "sessions"

    # interrupted: meta.json but no result.json and no active job
    interrupted = "20260101-010101-aaa111"
    (sessions / interrupted).mkdir(parents=True)
    (sessions / interrupted / "meta.json").write_text(
        json.dumps({"created_at": "2026-01-01T01:01:01Z", "label": None})
    )

    # finished before a restart: meta.json + result.json with timings
    finished = "20260101-010202-bbb222"
    (sessions / finished).mkdir(parents=True)
    result = {
        "id": finished,
        "created_at": "2026-01-01T01:02:02Z",
        "timings_ms": {"decode": 10, "track": 20, "stroke": 5, "segment": 1, "recognise": 7, "spell": 2, "total": 45},
        "text": {"raw": "x", "corrected": "x", "mean_confidence": 0.5},
        "video": {"frames": 10, "duration_ms": 333},
        "track": {"coverage": 0.9},
    }
    (sessions / finished / "meta.json").write_text(
        json.dumps({"created_at": "2026-01-01T01:02:02Z", "label": None})
    )
    (sessions / finished / "result.json").write_text(json.dumps(result))

    with _make_client(tmp_path, inferencer=_UnusedStub()) as client:
        snap = client.get(f"/api/sessions/{interrupted}/status").json()
        assert snap["status"] == "error"
        assert snap["error"] == "Session was interrupted before processing finished."
        assert all(s["state"] == "pending" for s in snap["stages"])

        snap = client.get(f"/api/sessions/{finished}/status").json()
        assert snap["status"] == "done"
        assert [s["state"] for s in snap["stages"]] == ["done"] * 6
        assert [s["ms"] for s in snap["stages"]] == [10, 20, 5, 1, 7, 2]

        r = client.get(f"/api/sessions/{finished}/result")
        assert r.status_code == 200
        assert r.json()["id"] == finished

        by_id = {e["id"]: e for e in client.get("/api/sessions").json()["sessions"]}
        assert by_id[interrupted]["status"] == "error"
        assert by_id[interrupted]["text"] is None
        assert by_id[finished]["status"] == "done"
        assert by_id[finished]["text"] == "x"
        assert by_id[finished]["frames"] == 10


# --------------------------------------------------------------------------
# misc: unknown /api path, model-load failure
# --------------------------------------------------------------------------

def test_unknown_api_path_returns_json_404(tmp_path):
    with _make_client(tmp_path, inferencer=_UnusedStub()) as client:
        r = client.get("/api/definitely-not-a-route")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/json")
    assert r.json() == {"detail": "Not found"}


def test_models_load_failure_reports_503(tmp_path, clip):
    data, _n, _d = clip
    settings = Settings(
        artifacts_dir=str(tmp_path / "missing-artifacts"),  # load will fail
        sessions_dir=str(tmp_path / "sessions"),
        frontend_dist=str(tmp_path / "no-dist"),
        device="cpu",
    )
    with TestClient(create_app(settings)) as client:  # no inferencer passed
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True  # route still answers
        assert body["models"] == {"stroke": False, "recon": False, "clf": False}

        r = client.post("/api/sessions", files={"video": ("take.mp4", data, "video/mp4")})
        assert r.status_code == 503
        assert "detail" in r.json()
        # nothing was persisted
        assert not (tmp_path / "sessions").exists()
