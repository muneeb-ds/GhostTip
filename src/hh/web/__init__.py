"""GhostTip web backend: FastAPI app, session store, pipeline and job manager.

See ``docs/web.md`` for the full contract.  The app is created with
:func:`create_app`; heavy per-session work runs in a single background worker
(:class:`hh.web.jobs.JobManager`).
"""
from __future__ import annotations

from .app import create_app
from .config import Settings

__all__ = ["create_app", "Settings"]
