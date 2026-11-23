#!/bin/bash
# kanformer2 stage 2: extra CV seeds for the top stage-1 candidates + focal/sampler on the KAN no-context base. Resumable.
cd "$(dirname "$0")/../.."
PY=../../.venv-torch/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
L=results/allds1/logs
setsid nohup $PY -m src.allds1 --mode cv --seeds 1 2 --variant V1_noctx > $L/s2a.log 2>&1 &
setsid nohup $PY -m src.allds1 --mode cv --seeds 1 2 --variant V1_mlp_noctx > $L/s2b.log 2>&1 &
setsid nohup $PY -m src.allds1 --mode cv --seeds 1 2 --variant V0_mlp_noctx > $L/s2c.log 2>&1 &
setsid nohup $PY -m src.allds1 --mode cv --seeds 0 1 2 --variant V1_noctx+V0_fixB > $L/s2d.log 2>&1 &
