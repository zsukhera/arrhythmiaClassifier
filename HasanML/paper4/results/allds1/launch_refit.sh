#!/bin/bash
# kanformer2: refit on all DS1 for E* (from CV) epochs, 3 seeds. Primary = V1_noctx (chosen on OOF); others for reporting only.
cd "$(dirname "$0")/../.."
PY=../../.venv-torch/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
L=results/allds1/logs
setsid nohup $PY -m src.allds1 --mode refit --seeds 0 1 2 --variant V1_noctx V1_mlp_noctx > $L/rf1.log 2>&1 &
setsid nohup $PY -m src.allds1 --mode refit --seeds 0 1 2 --variant V0_mlp_noctx V1_noctx+V0_fixB > $L/rf2.log 2>&1 &
setsid nohup $PY -m src.allds1 --mode refit --seeds 0 1 2 --variant V1_plain V0_fixB > $L/rf3.log 2>&1 &
