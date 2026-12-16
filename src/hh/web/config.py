"""Settings for the local GhostTip web backend.

Every field can be overridden with an environment variable (``HH_ARTIFACTS``,
``HH_SESSIONS_DIR``, ``HH_FRONTEND_DIST``, ``HH_DEVICE``); explicit constructor
arguments always win.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    """Environment override with a fallback (empty strings count as unset)."""
    value = os.environ.get(name)
    return value if value else default


@dataclass
class Settings:
    """Paths and device used by ``hh serve`` / :func:`hh.web.create_app`."""

    artifacts_dir: str = field(default_factory=lambda: _env("HH_ARTIFACTS", "artifacts"))
    sessions_dir: str = field(default_factory=lambda: _env("HH_SESSIONS_DIR", "data/capture/web"))
    frontend_dist: str = field(default_factory=lambda: _env("HH_FRONTEND_DIST", "frontend/dist"))
    device: str = field(default_factory=lambda: _env("HH_DEVICE", "cpu"))
