#!/bin/bash
# kanformer2 stage 1 (revised): context variants limited to V1_plain/V0_fixB (context is 4-5x slower);
# all other knobs are screened on the no-context base.  Resumable.
cd "$(dirname "$0")/../.."
PY=../../.venv-torch/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
L=results/allds1/logs
setsid nohup $PY -m src.allds1 --mode cv --seeds 0 --variant V1_plain V0_fixB > $L/qA.log 2>&1 &
setsid nohup $PY -m src.allds1 --mode cv --seeds 0 --variant V1_noctx+V1_noz V1_mlp_noctx+V1_noz > $L/qD.log 2>&1 &
