"""Session storage for the GhostTip web backend.

A session lives in ``<sessions_dir>/<id>/`` and holds the uploaded video,
``meta.json``, the decoded artefacts (``tail.npy``, ``thumb.jpg``,
``tracked.mp4``), ``result.json`` and an optional ``labels.txt``.  This module
owns session-id validation, the on-disk layout and the list summaries; it has
no FastAPI dependency.
"""
from __future__ import annotations

import json
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Session ids match ^[0-9A-Za-z_-]+$ (format YYYYMMDD-HHMMSS-<6 hex>).
SESSION_ID_RE = re.compile(r"^[0-9A-Za-z_-]+$")

# Upload extensions we accept for the recorded blob.
VIDEO_EXTENSIONS = (".webm", ".mp4", ".mov", ".mkv")

LABELS_HEADER = "# ground truth label for this take (GhostTip web capture)"

MAX_LABEL_LEN = 500


def new_session_id() -> str:
    """Return a fresh ``YYYYMMDD-HHMMSS-<6 hex>`` session id."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(3)}"


def is_valid_session_id(session_id: str) -> bool:
    """True when ``session_id`` is safe to use as a directory name."""
    return bool(SESSION_ID_RE.match(session_id))


def utc_now_iso() -> str:
    """Current UTC time as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def video_extension_for(filename: str | None) -> str:
    """Allowed upload extension for ``filename``, falling back to ``.webm``."""
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            return suffix
    return ".webm"


class SessionStore:
    """Read/write access to the on-disk session directories."""

    def __init__(self, sessions_dir: str | Path):
        self.sessions_dir = Path(sessions_dir)
        self._lock = threading.Lock()

    # -- paths -------------------------------------------------------------
    def dir_for(self, session_id: str) -> Path:
        return self.sessions_dir / session_id

    def meta_path(self, session_id: str) -> Path:
        return self.dir_for(session_id) / "meta.json"

    def result_path(self, session_id: str) -> Path:
        return self.dir_for(session_id) / "result.json"

    def tail_path(self, session_id: str) -> Path:
        return self.dir_for(session_id) / "tail.npy"

    def thumb_path(self, session_id: str) -> Path:
        return self.dir_for(session_id) / "thumb.jpg"

    def tracked_path(self, session_id: str) -> Path:
        return self.dir_for(session_id) / "tracked.mp4"

    def labels_path(self, session_id: str) -> Path:
        return self.dir_for(session_id) / "labels.txt"

    def video_path(self, session_id: str) -> Path | None:
        """The uploaded video file, or None when it is missing."""
        directory = self.dir_for(session_id)
        for ext in VIDEO_EXTENSIONS:
            candidate = directory / f"video{ext}"
            if candidate.is_file():
                return candidate
        return None

    def session_exists(self, session_id: str) -> bool:
        return self.dir_for(session_id).is_dir()

    # -- meta / result -----------------------------------------------------
    def create_session(self, session_id: str, meta: dict[str, Any]) -> Path:
        """Create the session directory and write ``meta.json``."""
        directory = self.dir_for(session_id)
        directory.mkdir(parents=True, exist_ok=True)
        self.write_meta(session_id, meta)
        return directory

    def read_meta(self, session_id: str) -> dict[str, Any] | None:
        return self._read_json(self.meta_path(session_id))

    def write_meta(self, session_id: str, meta: dict[str, Any]) -> None:
        self._write_json(self.meta_path(session_id), meta)

    def read_result(self, session_id: str) -> dict[str, Any] | None:
        return self._read_json(self.result_path(session_id))

    def write_result(self, session_id: str, result: dict[str, Any]) -> None:
        self._write_json(self.result_path(session_id), result)

    # -- labels ------------------------------------------------------------
    def set_label(self, session_id: str, text: str) -> None:
        """Update ``meta.json`` label and write/clear ``labels.txt``."""
        meta = self.read_meta(session_id) or {}
        meta["label"] = text or None
        self.write_meta(session_id, meta)
        labels = self.labels_path(session_id)
        if text:
            labels.write_text(f"{LABELS_HEADER}\n{text}\n")
        elif labels.exists():
            labels.unlink()

    # -- listing -----------------------------------------------------------
    def list_session_ids(self) -> list[str]:
        """All session ids that have a ``meta.json``, newest first."""
        if not self.sessions_dir.is_dir():
            return []
        ids = [
            entry.name
            for entry in self.sessions_dir.iterdir()
            if entry.is_dir() and is_valid_session_id(entry.name) and (entry / "meta.json").is_file()
        ]
        return sorted(ids, reverse=True)  # ids embed a timestamp; newest first

    def summarize(self, session_id: str, status: dict[str, Any], result: dict[str, Any] | None) -> dict[str, Any]:
        """One entry of the ``GET /api/sessions`` response."""
        meta = self.read_meta(session_id) or {}
        text = result.get("text", {}) if result else {}
        video = result.get("video", {}) if result else {}
        track = result.get("track", {}) if result else {}
        duration_ms = video.get("duration_ms", meta.get("duration_ms"))
        return {
            "id": session_id,
            "created_at": meta.get("created_at"),
            "status": status.get("status"),
            "text": text.get("corrected"),
            "raw_text": text.get("raw"),
            "mean_confidence": text.get("mean_confidence"),
            "duration_ms": duration_ms,
            "frames": video.get("frames"),
            "coverage": track.get("coverage"),
            "label": meta.get("label"),
            "thumbnail_url": f"/api/sessions/{session_id}/media/thumbnail",
        }

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _read_json(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            loaded = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return loaded if isinstance(loaded, dict) else None

    def _write_json(self, path: Path, payload: dict[str, Any]) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".part")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(path)
