#!/usr/bin/env bash
# paper12, 4- and 5-class runs with the cnn_m teacher (best DS2 teacher of the 11-26 wave), 2026-11-27.
# Results: paper12/results_cnn_m/mc4, mc5 (fresh: own beat index / S0 / teacher / KD). Serial (30 GB RAM).
#   bash gpu_p12_mc.sh          # 4 then 5
#   bash gpu_p12_mc.sh 5        # one
set -u
cd "$(dirname "$0")/paper12"
PY=../.venv-p12/bin/python
LOG=../gpu_logs/p12_mc
mkdir -p "$LOG"
st() { echo "$(date '+%F %T') $*" >> "$LOG/status.txt"; }
for k in ${*:-4 5}; do
  st "mc$k start"
  $PY -m src.run_experiment --stage all --classes "$k" --teacher-size cnn_m \
      --results-dir "results_cnn_m/mc$k" --kd-sources resnet_oof,resnet_insample,self --gpu-workers 4 \
      > "$LOG/mc$k.log" 2>&1
  st "mc$k exit=$?"
done
st "ALL DONE"
