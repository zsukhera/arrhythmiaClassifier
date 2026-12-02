#!/usr/bin/env bash
# paper12, wide Farag-style CNN teachers (cnn_s ~22k, cnn_m ~98k, cnn_l ~429k params), 2026-11-26.
# One results dir per teacher (paper12/results_<size>); the S0 baseline, beat index, caches and
# the self-distillation students are SHARED from paper12/results through symlinks (read only),
# so nothing already trained is re-run and the ResNet results are left untouched.
# Teachers run one after another on the GPU, then the KD grids (CPU, all 28 threads) one after
# another: running both pools at once would not fit in 30 GB RAM.
#   bash gpu_p12_cnn.sh            # all three sizes
#   bash gpu_p12_cnn.sh cnn_m      # one size
set -u
cd "$(dirname "$0")/paper12"
PY=../.venv-p12/bin/python
LOG=../gpu_logs/p12_cnn
mkdir -p "$LOG"
SIZES=${*:-cnn_s cnn_m cnn_l}
st() { echo "$(date '+%F %T') $*" >> "$LOG/status.txt"; }
run() {  # run <size> <stage> <args...>
  local size=$1 stage=$2; shift 2
  st "$size $stage start"
  $PY -m src.run_experiment --stage "$stage" --teacher-size "$size" --results-dir "results_$size" "$@" \
      > "$LOG/$size.$stage.log" 2>&1
  local rc=$?
  st "$size $stage exit=$rc"
  return $rc
}
link_shared() {  # results_<size> -> shared pieces of results/
  local d=results_$1
  mkdir -p "$d/student"
  for f in cache beat_index.csv beat_index_full.csv folds.json baseline.json beat_counts.md; do
    [ -e "$d/$f" ] || ln -s "../results/$f" "$d/$f"
  done
  for s in results/student/S0 results/student/kd_self_* results/student/final_kd_self_*; do
    [ -e "$s" ] || continue
    [ -e "$d/student/$(basename "$s")" ] || ln -sfn "../../$s" "$d/student/$(basename "$s")"
  done
}
for s in $SIZES; do link_shared "$s"; done
for s in $SIZES; do run "$s" teacher --gpu-workers 4 || st "$s teacher FAILED"; done
for s in $SIZES; do
  [ -f "results_$s/teacher/teacher_default_${s}_weighted_ce.json" ] || { st "$s skipped (no teacher)"; continue; }
  run "$s" ensemble
  run "$s" distill --kd-sources resnet_oof,resnet_insample,self
  run "$s" report
done
st "ALL DONE"
