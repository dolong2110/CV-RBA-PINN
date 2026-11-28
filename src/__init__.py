"""CV-RBA-PINN core library modules (PDE/PIDE solvers, reference oracles, calibration & hedging)."""

from __future__ import annotations

from pathlib import Path

_VERSION_FILE = Path(__file__).resolve().parent.parent / "VERSION"
__version__ = _VERSION_FILE.read_text(encoding="utf-8").strip() if _VERSION_FILE.is_file() else "1.0.0"

__all__ = ["__version__"]
