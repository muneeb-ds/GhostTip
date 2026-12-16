"""Background job management: one worker thread, lock-protected snapshots.

The job table is in-memory.  ``GET status`` reads are lock-protected snapshots
of the stage list, so the API thread never observes a half-updated stage.
"""
from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from .pipeline import STAGES, Notify

logger = logging.getLogger("hh.web")

# work(notify) -> result dict; runs inside the single background worker.
Work = Callable[[Notify], dict[str, Any]]


def fresh_stages() -> list[dict[str, Any]]:
    """The fixed six-stage list in its initial ``pending`` state."""
    return [
        {"key": key, "label": label, "state": "pending", "detail": "", "ms": None}
        for key, label in STAGES
    ]


@dataclass
class Job:
    """One upload's processing record."""

    id: str
    status: str = "queued"  # queued | processing | done | error
    stage: str | None = None  # running stage key, None when queued/done/error
    error: str | None = None
    stages: list[dict[str, Any]] = field(default_factory=fresh_stages)
    result: dict[str, Any] | None = None


class JobManager:
    """In-memory job table backed by a single background worker."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hh-web")

    def submit(self, session_id: str, work: Work) -> None:
        """Queue ``work`` for the background worker and return immediately."""
        with self._lock:
            self._jobs[session_id] = Job(id=session_id)
        self._executor.submit(self._run, session_id, work)

    def status(self, session_id: str) -> dict[str, Any] | None:
        """Lock-protected snapshot of the job entry, or None when unknown."""
        with self._lock:
            job = self._jobs.get(session_id)
            if job is None:
                return None
            return {
                "id": job.id,
                "status": job.status,
                "stage": job.stage,
                "error": job.error,
                "stages": [dict(stage) for stage in job.stages],
            }

    def result(self, session_id: str) -> dict[str, Any] | None:
        """The stored result dict, only once the job is done."""
        with self._lock:
            job = self._jobs.get(session_id)
            if job is None or job.status != "done":
                return None
            return job.result

    def shutdown(self, wait: bool = True) -> None:
        """Stop the worker (used on app shutdown)."""
        self._executor.shutdown(wait=wait)

    # -- internals ---------------------------------------------------------
    def _run(self, session_id: str, work: Work) -> None:
        with self._lock:
            job = self._jobs[session_id]
            job.status = "processing"
        logger.info("session %s: job started", session_id)

        def notify(key: str, state: str, detail: str = "", ms: int | None = None) -> None:
            with self._lock:
                job = self._jobs.get(session_id)
                if job is None:
                    return
                for stage in job.stages:
                    if stage["key"] == key:
                        stage["state"] = state
                        stage["detail"] = detail
                        stage["ms"] = ms
                        break
                job.stage = next(
                    (s["key"] for s in job.stages if s["state"] == "running"), None
                )

        try:
            result = work(notify)
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            with self._lock:
                job = self._jobs[session_id]
                job.status = "error"
                job.error = message
                job.stage = None
            logger.warning("session %s: job failed: %s", session_id, message)
            return
        with self._lock:
            job = self._jobs[session_id]
            job.status = "done"
            job.stage = None
            job.result = result
        logger.info("session %s: job done", session_id)
