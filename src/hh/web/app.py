"""FastAPI application for the GhostTip web UI (local only).

``create_app`` wires the session store, the single background job worker and
the inference pipeline into the HTTP API of docs/web.md.  The inferencer is
loaded once at startup from ``settings.artifacts_dir`` unless one is passed
in (tests may supply a stub); a failed load keeps the app alive and surfaces
as a 503 on session creation.
"""
from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import __version__
from ..decode.decode import Inferencer
from ..track.pen_tail import track_frames
from . import pipeline
from .config import Settings
from .jobs import JobManager, fresh_stages
from .store import (
    MAX_LABEL_LEN,
    SessionStore,
    is_valid_session_id,
    new_session_id,
    utc_now_iso,
    video_extension_for,
)

logger = logging.getLogger("hh.web")

_NOT_FOUND = "Session not found."


class LabelBody(BaseModel):
    """Body of ``POST /api/sessions/{id}/label``."""

    text: str


class _AppState:
    """Mutable app state shared by the routes and the background worker."""

    def __init__(self, settings: Settings, store: SessionStore, manager: JobManager):
        self.settings = settings
        self.store = store
        self.manager = manager
        self.inferencer: Inferencer | None = None
        self.load_error: str | None = None
        self._tracked_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def tracked_lock(self, session_id: str) -> threading.Lock:
        """Per-session lock guarding the lazy tracked.mp4 render."""
        with self._locks_guard:
            lock = self._tracked_locks.get(session_id)
            if lock is None:
                lock = threading.Lock()
                self._tracked_locks[session_id] = lock
            return lock


def create_app(settings: Settings | None = None, *, inferencer: Any = None) -> FastAPI:
    """Build the GhostTip FastAPI app.

    ``inferencer`` may be a preloaded :class:`~hh.decode.decode.Inferencer`
    (or a test stub); when None it is loaded from the artifacts at startup.
    """
    settings = settings if settings is not None else Settings()
    store = SessionStore(settings.sessions_dir)
    manager = JobManager()
    state = _AppState(settings, store, manager)
    state.inferencer = inferencer

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state.inferencer is None:
            try:
                state.inferencer = Inferencer.from_artifacts(
                    settings.artifacts_dir, device=settings.device
                )
                logger.info("models loaded from %s (device=%s)", settings.artifacts_dir, settings.device)
            except Exception as exc:
                state.load_error = str(exc) or exc.__class__.__name__
                logger.error("model loading failed: %s", state.load_error, exc_info=True)
        yield
        manager.shutdown(wait=True)

    app = FastAPI(title="GhostTip", version=__version__, lifespan=lifespan)
    app.state.ghosttip = state

    # -- helpers -------------------------------------------------------------
    def require_valid_id(session_id: str) -> None:
        if not is_valid_session_id(session_id):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)

    def status_snapshot(session_id: str) -> dict[str, Any]:
        """Live job status, else the status reconstructed from disk."""
        snapshot = manager.status(session_id)
        if snapshot is not None:
            return snapshot
        if not store.session_exists(session_id):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        result = store.read_result(session_id)
        if result is not None:
            timings = result.get("timings_ms") or {}
            stages = [
                {
                    "key": key,
                    "label": label,
                    "state": "done",
                    "detail": "",
                    "ms": int(timings.get(key) or 0),
                }
                for key, label in pipeline.STAGES
            ]
            return {
                "id": session_id,
                "status": "done",
                "stage": None,
                "error": None,
                "stages": stages,
            }
        return {
            "id": session_id,
            "status": "error",
            "stage": None,
            "error": "Session was interrupted before processing finished.",
            "stages": fresh_stages(),
        }

    def make_runner(session_id: str):
        """The background job body for one uploaded session."""

        def run(notify: pipeline.Notify) -> dict[str, Any]:
            inferencer = state.inferencer
            if inferencer is None:
                raise pipeline.PipelineError("Models are not available.")
            video_path = store.video_path(session_id)
            if video_path is None:
                raise pipeline.PipelineError("Uploaded video file is missing.")
            meta = store.read_meta(session_id) or {}
            run_result = pipeline.run_pipeline(
                video_path, inferencer, meta, notify, session_id=session_id
            )
            store.write_result(session_id, run_result.result)
            np.save(store.tail_path(session_id), run_result.tail60)
            if run_result.thumb_jpeg:
                store.thumb_path(session_id).write_bytes(run_result.thumb_jpeg)
            return run_result.result

        return run

    # -- routes ----------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        models_ok = state.inferencer is not None
        return {
            "ok": True,
            "models": {"stroke": models_ok, "recon": models_ok, "clf": models_ok},
            "device": settings.device,
            "artifacts_dir": str(settings.artifacts_dir),
            "sessions_dir": str(settings.sessions_dir),
            "version": __version__,
        }

    @app.post("/api/preflight")
    async def preflight(frame: UploadFile = File(...)) -> dict[str, Any]:
        """Tracker opinion on a single JPEG/PNG frame (framing check)."""
        data = await frame.read()
        img = None
        if data:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode the uploaded image.")
        row = track_frames([img])[0]
        if np.isfinite(row).all():
            return {"detected": True, "tail": [round(float(row[0]), 5), round(float(row[1]), 5)]}
        return {"detected": False, "tail": None}

    @app.post("/api/sessions", status_code=202)
    async def create_session(video: UploadFile = File(...), meta: str | None = Form(None)) -> dict[str, Any]:
        """Accept a recorded blob, persist it and start the background job."""
        if state.inferencer is None:
            detail = "Models failed to load"
            if state.load_error:
                detail += f": {state.load_error}"
            raise HTTPException(status_code=503, detail=f"{detail} — cannot process sessions.")
        data = await video.read()
        if not data:
            raise HTTPException(status_code=400, detail="Empty video file.")
        meta_dict: dict[str, Any] = {}
        if meta:
            try:
                parsed = json.loads(meta)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="meta must be a JSON object.") from None
            if not isinstance(parsed, dict):
                raise HTTPException(status_code=400, detail="meta must be a JSON object.")
            meta_dict = parsed
        ext = video_extension_for(video.filename)
        session_id = new_session_id()
        session_dir = store.create_session(
            session_id, {"created_at": utc_now_iso(), "label": None, **meta_dict}
        )
        (session_dir / f"video{ext}").write_bytes(data)
        manager.submit(session_id, make_runner(session_id))
        logger.info("session %s: accepted %d bytes (%s)", session_id, len(data), ext)
        return {"id": session_id, "status": "queued"}

    @app.get("/api/sessions")
    def sessions_list(limit: int = 20) -> dict[str, Any]:
        """Session summaries, newest first."""
        limit = max(1, min(int(limit), 500))
        entries: list[dict[str, Any]] = []
        for session_id in store.list_session_ids():
            try:
                status = status_snapshot(session_id)
            except HTTPException:
                continue
            result = None
            if status["status"] == "done":
                result = manager.result(session_id) or store.read_result(session_id)
            entries.append(store.summarize(session_id, status, result))
        entries.sort(key=lambda entry: entry.get("created_at") or "", reverse=True)
        return {"sessions": entries[:limit]}

    @app.get("/api/sessions/{session_id}/status")
    def session_status(session_id: str) -> dict[str, Any]:
        require_valid_id(session_id)
        return status_snapshot(session_id)

    @app.get("/api/sessions/{session_id}/result")
    def session_result(session_id: str) -> dict[str, Any]:
        require_valid_id(session_id)
        status = status_snapshot(session_id)
        if status["status"] == "done":
            result = manager.result(session_id) or store.read_result(session_id)
            if result is None:
                raise HTTPException(status_code=409, detail="Session result is not available yet.")
            # The ground-truth label lives in meta.json (POST /label), so overlay it
            # on the stored result — a reopened session shows its saved label.
            meta = store.read_meta(session_id) or {}
            return {**result, "label": meta.get("label")}
        if status["status"] == "error":
            raise HTTPException(status_code=409, detail=status["error"] or "Session failed.")
        raise HTTPException(status_code=409, detail="Session is still processing")

    @app.get("/api/sessions/{session_id}/media/video")
    def session_video(session_id: str) -> FileResponse:
        require_valid_id(session_id)
        if not store.session_exists(session_id):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        path = store.video_path(session_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Uploaded video is missing.")
        media_type = "video/webm" if path.suffix.lower() == ".webm" else "video/mp4"
        return FileResponse(path, media_type=media_type)

    @app.get("/api/sessions/{session_id}/media/thumbnail")
    def session_thumbnail(session_id: str) -> FileResponse:
        require_valid_id(session_id)
        if not store.session_exists(session_id):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        path = store.thumb_path(session_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Thumbnail not available.")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/sessions/{session_id}/media/tracked.mp4")
    def session_tracked_video(session_id: str) -> FileResponse:
        require_valid_id(session_id)
        status = status_snapshot(session_id)  # 404 when unknown
        if status["status"] != "done":
            if status["status"] in ("queued", "processing"):
                raise HTTPException(status_code=409, detail="Session is still processing")
            raise HTTPException(status_code=409, detail=status["error"] or "Session failed.")
        out_path = store.tracked_path(session_id)
        if not out_path.is_file():
            with state.tracked_lock(session_id):
                if not out_path.is_file():
                    _render_tracked(session_id, out_path)
        if not out_path.is_file():
            raise HTTPException(status_code=500, detail="Tracked video could not be rendered.")
        return FileResponse(out_path, media_type="video/mp4")

    @app.post("/api/sessions/{session_id}/label")
    def save_label(session_id: str, body: LabelBody) -> dict[str, Any]:
        require_valid_id(session_id)
        if not store.session_exists(session_id):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        text = body.text.strip()
        if len(text) > MAX_LABEL_LEN:
            raise HTTPException(
                status_code=400, detail=f"Label is too long (max {MAX_LABEL_LEN} characters)."
            )
        store.set_label(session_id, text)
        return {"id": session_id, "label": text or None}

    def _render_tracked(session_id: str, out_path: Path) -> None:
        """Lazily render and cache the annotated MP4 for one done session."""
        result = store.read_result(session_id)
        if result is None:
            raise HTTPException(status_code=409, detail="Session result is not available yet.")
        video_path = store.video_path(session_id)
        if video_path is None:
            raise HTTPException(status_code=500, detail="Uploaded video is missing.")
        tail_path = store.tail_path(session_id)
        tail = (
            np.load(tail_path)
            if tail_path.is_file()
            else np.asarray(result["track"]["tail"], dtype=np.float32)
        )
        tip_rows = result["track"].get("tip") or []
        tip_frame = np.full((len(tail), 2), np.nan, dtype=np.float32)
        for i, row in enumerate(tip_rows[: len(tail)]):
            if row is not None:
                tip_frame[i, 0], tip_frame[i, 1] = float(row[0]), float(row[1])
        segment_chars = [seg.get("raw_char", "") for seg in result.get("segments", [])]
        text = result.get("text", {})
        try:
            pipeline.render_tracked_video(
                video_path=video_path,
                out_path=out_path,
                tail=tail,
                tip_frame=tip_frame,
                raw_text=text.get("raw", ""),
                corrected_text=text.get("corrected", ""),
                segment_chars=segment_chars,
            )
        except Exception as exc:
            logger.error("session %s: tracked render failed: %s", session_id, exc)
            raise HTTPException(status_code=500, detail=f"Tracked video render failed: {exc}") from exc

    # -- JSON 404 for unknown /api/* (must be registered before the mount) ---
    @app.api_route(
        "/api/{rest:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
    )
    async def api_not_found(rest: str) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Not found"})

    # -- static frontend (after all /api routes) ------------------------------
    dist = Path(settings.frontend_dist)
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")
    return app
