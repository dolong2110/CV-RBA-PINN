#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# CV-RBA-PINN Reproducibility Entrypoint (v1.0.0)
# ==============================================================================
# Maps every headline table and figure across the 2 flagship manuscripts to its
# exact verification or study command.
#
# Traceability Map:
#   Paper 1 (Journal of Computational Physics — paper/papers/paper1_pde_greeks.tex):
#     - Pre-training Gates G1/G2/G3 & 2D ADI convergence (Tables 2-3):
#         .venv/bin/python scripts/run_smoke_test.py
#         .venv/bin/python -m unittest discover -s tests -v
#     - NTK conditioning, 10-seed matched benchmark, P1/P2/TD/SLV/Bates &
#       equal-hardware ADI/Chebyshev Pareto frontier (Tables 4-11, Figs 1-6):
#         .venv/bin/python scripts/studies/paper1_jcp_pde_study.py
#         .venv/bin/python scripts/experiments/run_paper1_review_experiments.py
#         (Frozen reports: runs/paper1_jcp_pde_report.json, runs/paper1_review_compiled_tables.json)
#
#   Paper 2 (Journal of Empirical Finance — paper/papers/paper2_spx_calibration_hedging.tex):
#     - 248-day S&P 500 calibration, 2x2 factorial, 50k-label MLP comparison,
#       168-day rolling stability, crisis 13D Bates jumps (Tables 2-9, Figs 1-4):
#         .venv/bin/python scripts/studies/paper2_jef_calibration_study.py
#         (Frozen reports: runs/paper2_jef_calibration_report.json, runs/wrds_optionmetrics_report.json)
#     - Controlled CIR/Bates stress tests, 6,720 contract-day empirical DGV audit,
#       5d/10d multi-day rebalancing, TC frontiers & OTC strikes (Tables 10-17, Figs 5-7):
#         .venv/bin/python scripts/studies/paper3_jbf_hedging_study.py
#         .venv/bin/python scripts/experiments/run_band_throttling_study.py
#         .venv/bin/python scripts/experiments/generate_paper2_figures.py
#         (Frozen reports: runs/paper3_jbf_hedging_report.json, runs/paper2_band_throttling_report.json, runs/hedging_report.json)
#
# Usage:
#   ./reproduce.sh --quick       # Fast (<25s) full offline verification gate (default)
#   ./reproduce.sh --paper1      # Reproduce Paper 1 study artifacts + verify manuscripts
#   ./reproduce.sh --paper2      # Reproduce Paper 2 empirical study artifacts + verify manuscripts
#   ./reproduce.sh --manuscripts # Sync elsarticle templates & verify all PDFs + anonymity
#   ./reproduce.sh --help        # Print usage
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
  else
    PY="python3"
  fi
fi

MODE="${1:---quick}"

case "$MODE" in
  --quick)
    echo "[reproduce.sh] Running fast offline verification suite (~20s on CPU)..."
    bash scripts/verify_all.sh
    ;;
  --paper1)
    echo "[reproduce.sh] Running Paper 1 (JCP) PDE/PIDE & Pareto study driver..."
    "$PY" scripts/studies/paper1_jcp_pde_study.py
    "$PY" paper/papers/verify_split_papers.py
    ;;
  --paper2)
    echo "[reproduce.sh] Running Paper 2 (JEF) calibration & empirical hedging study drivers..."
    echo "Note: Raw WRDS OptionMetrics IvyDB US panels require an institutional license."
    "$PY" scripts/studies/paper2_jef_calibration_study.py
    "$PY" scripts/studies/paper3_jbf_hedging_study.py
    "$PY" paper/papers/verify_split_papers.py
    ;;
  --manuscripts)
    echo "[reproduce.sh] Syncing Elsevier elsarticle templates & running manuscript audits..."
    "$PY" paper/papers/sync_split_papers.py
    "$PY" paper/papers/verify_split_papers.py
    bash scripts/check_anonymity.sh --build-blind
    ;;
  --help|-h)
    sed -n '1,36p' "$0"
    ;;
  *)
    echo "Unknown option: $MODE (use --quick, --paper1, --paper2, --manuscripts, or --help)" >&2
    exit 2
    ;;
esac
