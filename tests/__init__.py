"""Test package initializer ensuring `src/` and `scripts/experiments/` are importable."""

from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
for _rel in ("src", "scripts/experiments", "scripts/studies"):
    _p = str((_ROOT / _rel).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)
