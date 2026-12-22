#!/usr/bin/env bash
# Run the complete pipeline: tuning -> lr selection -> all studies -> figures.
# Every step skips work that is already done, so the script can be re-run after an interruption.
# Usage:  bash scripts/run_all.sh [python-executable]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${1:-python}"
"$PY" scripts/run_sweep.py tune --workers 2
"$PY" scripts/select_lr.py
"$PY" scripts/run_sweep.py edge --workers 3     # one lr step beyond the grid where the best lr is at its edge
"$PY" scripts/select_lr.py                      # re-select including the edge runs
"$PY" scripts/run_sweep.py main wd_frac tasks long --workers 2
"$PY" scripts/make_figures.py
"$PY" scripts/make_tables.py
