#!/usr/bin/env bash
# =============================================================================
# gpu_p5_11.sh: run paper5-paper11 stages on the GPU box (RTX 4000 Ada, 28 CPUs, 30 GB)
#
#   bash gpu_p5_11.sh smoke            # tests (parallel) -> prepare (serial) -> quick (parallel)
#   bash gpu_p5_11.sh tests|prepare|quick
#   bash gpu_p5_11.sh default          # DEFAULT, 5 seeds, every paper in $PAPERS in parallel on GPU
#                                      #   (+ EXTRA_<paper>="--ablations X" runs X in the same process)
#   bash gpu_p5_11.sh ablations NAME   # NAME = comma list passed to --ablations (per paper via ABL_<paper>)
#
# Why the shape:
#   * make_splits spawns min(#records, cpu_count) processes that each import torch
#     (~0.4 GB each), so record preparation runs one paper at a time and GPU jobs
#     are started STAGGER seconds apart (their cached loads then do not overlap).
#   * on CUDA the seeds of one config run sequentially in one process; the models are
#     small, so several papers share the GPU in parallel. OMP_NUM_THREADS caps the
#     CPU threads per process so 7 processes fit in 28 logical CPUs.
#   * parallel stages pass --skip-rr-check: lightgbm_sanity uses n_jobs=-1 (28 OpenMP
#     threads, ignores OMP_NUM_THREADS) and 5+ concurrent copies thrash for >10 min.
#     The serial prepare stage already wrote results/rr_sanity.json for every paper.
# Status lines go to gpu_logs/status.txt, full output to gpu_logs/<paper>.<stage>.log.
# =============================================================================
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT=$PWD
PY="${PY:-$ROOT/.venv-seq/bin/python}"
PAPERS="${PAPERS:-paper5 paper6 paper7 paper8 paper9 paper10 paper11}"
STAGGER="${STAGGER:-45}"
THREADS="${THREADS:-4}"
SEEDS="${SEEDS:-0 1 2 3 4}"
LOG=$ROOT/gpu_logs
mkdir -p "$LOG"

note() { echo "$(date '+%F %T') $*" | tee -a "$LOG/status.txt"; }

one() {  # one <paper> <stage-tag> <args...>
  local p=$1 tag=$2; shift 2
  ( cd "$ROOT/$p" && OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS "$PY" "$@" ) \
      > "$LOG/$p.$tag.log" 2>&1
  local rc=$?
  note "$p $tag exit=$rc"
  return $rc
}

stage_tests() {
  note "=== tests start: $PAPERS"
  for p in $PAPERS; do one "$p" tests -m pytest -q tests/test_pipeline.py -p no:cacheprovider & done
  wait; note "=== tests done"
}

stage_prepare() {
  note "=== prepare start (serial)"
  for p in $PAPERS; do THREADS=$(nproc) one "$p" prepare -m src.run_experiment --prepare-only; done
  note "=== prepare done"
}

stage_quick() {
  note "=== quick start"
  for p in $PAPERS; do one "$p" quick -m src.run_experiment --quick --skip-rr-check & sleep 20; done
  wait; note "=== quick done"
}

stage_default() {
  note "=== default start: $PAPERS seeds $SEEDS"
  # EXTRA_<paper> adds per-paper args, e.g. EXTRA_paper5="--ablations R8_last" (same process, same splits)
  for p in $PAPERS; do
    local v="EXTRA_$p"
    one "$p" default -m src.run_experiment --seeds $SEEDS --skip-rr-check ${!v:-} &
    sleep "$STAGGER"
  done
  wait; note "=== default done"
}

stage_ablations() {
  local tag=${1:?ablation list}
  note "=== ablations $tag start: $PAPERS"
  for p in $PAPERS; do
    local v="ABL_$p"; local list="${!v:-$tag}"
    one "$p" "abl_${tag//,/_}" -m src.run_experiment --seeds $SEEDS --no-default --skip-rr-check --ablations "$list" &
    sleep "$STAGGER"
  done
  wait; note "=== ablations $tag done"
}

case "${1:-}" in
  smoke)     stage_tests; stage_prepare; stage_quick ;;
  tests)     stage_tests ;;
  prepare)   stage_prepare ;;
  quick)     stage_quick ;;
  default)   stage_default ;;
  ablations) stage_ablations "${2:-}" ;;
  *) sed -n '2,18p' "$0"; exit 1 ;;
esac
