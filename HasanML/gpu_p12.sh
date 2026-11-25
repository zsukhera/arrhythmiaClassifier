#!/usr/bin/env bash
# paper12 driver for the GPU box (gpu-lab-Precision-3680, RTX 4000 Ada 20 GB, 28 threads, 30 GB RAM).
# Code is rsynced from the laptop (no git pull on the box).  Venv: HasanML/.venv-p12
# (Python 3.12, tensorflow[and-cuda] 2.19.1, tf_keras 2.19, tfmot 0.8.0, tf2onnx 1.16.1).
#   bash gpu_p12.sh tests            # unit tests
#   bash gpu_p12.sh quick            # every stage on 3 DS1 records, 2 epochs
#   bash gpu_p12.sh stage <name> [extra args]   # e.g. stage teacher --ablations
#   bash gpu_p12.sh main             # prepare -> baseline -> teacher -> ensemble -> distill -> quantize -> binary -> report
set -u
cd "$(dirname "$0")/paper12"
PY=../.venv-p12/bin/python
LOG=../gpu_logs/p12
mkdir -p "$LOG"
st() { echo "$(date '+%F %T') $*" >> "$LOG/status.txt"; }
run() {  # run <name> <args...>
  local name=$1; shift
  st "$name start: $*"
  $PY -m src.run_experiment "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  st "$name exit=$rc"
  return $rc
}
case "${1:-}" in
  tests) $PY -m pytest tests -q -p no:warnings > "$LOG/tests.log" 2>&1; st "tests exit=$?";;
  quick) run quick --quick --stage all --force;;
  stage) shift; s=$1; shift; run "$s" --stage "$s" "$@";;
  main)
    for s in prepare baseline teacher ensemble distill quantize binary report; do
      run "$s" --stage "$s" || { st "STOPPED at $s"; exit 1; }
    done;;
  *) echo "usage: $0 tests|quick|stage <name> [args]|main"; exit 2;;
esac
