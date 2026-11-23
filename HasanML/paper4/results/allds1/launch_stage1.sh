#!/bin/bash
# kanformer2 stage 1: grouped 5-fold CV on DS1, seed 0, 40 epochs. Resumable (finished folds are skipped).
cd "$(dirname "$0")/../.."
PY=../../.venv-torch/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
L=results/allds1/logs
setsid nohup $PY -m src.allds1 --mode cv --seeds 0 --variant V1_plain V0_fixB V1_noz > $L/qA.log 2>&1 &
setsid nohup $PY -m src.allds1 --mode cv --seeds 0 --variant V1_noctx V1_mlp_noctx V0_mlp_noctx V1_mlp_noctx+V1_rrext V1_mlp_noctx+V1_rrbranch V1_mlp_noctx+V1_rrext_branch > $L/qB.log 2>&1 &
setsid nohup $PY -m src.allds1 --mode cv --seeds 0 --variant V1_mlp V1_rrext V1_rrbranch > $L/qC.log 2>&1 &
