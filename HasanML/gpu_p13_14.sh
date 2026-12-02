#!/usr/bin/env bash
# paper13 (linear baselines) then paper14 (1D-CNN teacher -> logistic-regression KD), 2026-11-27.
# CPU only (numpy/scipy L-BFGS, 1 BLAS thread per worker), niced so it can share the box.
set -u
cd "$(dirname "$0")"
PY=$PWD/.venv-p12/bin/python
LOG=$PWD/gpu_logs/p13_14
mkdir -p "$LOG"
st() { echo "$(date '+%F %T') $*" >> "$LOG/status.txt"; }
for p in paper13 paper14; do
  st "$p start"
  (cd $p && nice $PY -m src.run --workers ${WORKERS:-10} > "$LOG/$p.log" 2>&1)
  st "$p exit=$?"
done
st "ALL DONE"
