"""Path bootstrap ensuring `src/` and `scripts/experiments/` resolve cleanly from any CWD."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent


def ensure_repo_paths() -> Path:
    """Insert repository `src/`, `scripts/experiments/`, and root onto `sys.path`."""
    for rel in ("src", "scripts/experiments", "scripts/studies", ""):
        p = str((REPO_ROOT / rel).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
    return REPO_ROOT
