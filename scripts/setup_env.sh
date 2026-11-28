#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY_BIN="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

if [ ! -d "$VENV_DIR" ]; then
  echo "[setup] Creating virtual environment at $VENV_DIR"
  "$PY_BIN" -m venv "$VENV_DIR"
fi

echo "[setup] Installing runtime dependencies from requirements.txt"
"${VENV_DIR}/bin/python" -m pip install --upgrade pip >/dev/null
"${VENV_DIR}/bin/python" -m pip install -r requirements.txt
"${VENV_DIR}/bin/python" -m pip install --no-deps --no-build-isolation -e .

echo "[setup] Verifying core imports and frozen artifact checksums"
"${VENV_DIR}/bin/python" -c "import cvpinn, cvpinn_m3, heston_ref, spx_w8; print('[PASS] Core src/ imports OK')"
"${VENV_DIR}/bin/python" scripts/versioning.py verify-manifest
echo "[setup] Environment ready. Run: bash scripts/verify_all.sh"
