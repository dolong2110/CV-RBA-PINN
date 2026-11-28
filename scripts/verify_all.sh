#!/usr/bin/env bash
set -euo pipefail

# Single-command A-Z verification suite for CV-RBA-PINN.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
  else
    PY="python3"
  fi
fi

echo "================================================================"
echo " CV-RBA-PINN Full Verification Suite (VERSION $(cat VERSION))"
echo "================================================================"

echo "[1/6] Smoke gate (16 src/ modules + analytic Gates G2/G3)..."
"$PY" scripts/run_smoke_test.py

echo "[2/6] Frozen artifact SHA-256 manifest verification..."
"$PY" scripts/versioning.py verify-manifest

echo "[3/6] Offline CPU unit test suite (tests/)..."
PYTHONPATH="${ROOT_DIR}/src:${ROOT_DIR}/scripts/experiments:${ROOT_DIR}/scripts/studies:${PYTHONPATH:-}" "$PY" -m unittest discover -s tests -t . -v

echo "[4/6] Main comprehensive monograph verification (paper/main.tex)..."
"$PY" paper/verify_manuscripts.py

echo "[5/6] Standalone 3-paper companion suite audit (JCP, JEF, JBF)..."
"$PY" paper/papers/verify_split_papers.py

echo "[6/6] Double-blind & hygiene audit (paper/ and paper/papers/)..."
bash scripts/check_anonymity.sh

echo "================================================================"
echo " [ALL PASS] CV-RBA-PINN verification suite succeeded."
echo "================================================================"
