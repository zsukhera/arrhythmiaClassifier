#!/bin/bash
# Launched by the main session 2026-11-20 so kanformer2 can finish without the laptop.
cd /home/i230510/Desktop/arrhythmiaClassifier/HasanML/paper4
PY=../../.venv-torch/bin/python
V="V1_noctx V1_mlp_noctx V0_mlp_noctx V1_noctx+V0_fixB V1_plain V0_fixB"
echo "=== start $(date)"
$PY -m src.allds1 --mode cvsum --variant $V > results/allds1/cvsum_final.log 2>&1
$PY -m src.allds1 --mode table --variant $V > results/allds1/table_final.log 2>&1
$PY -m src.allds1 --mode evalrefit --variant $V > results/allds1/evalrefit_final.log 2>&1
# primary = V1_noctx (chosen on DS1 OOF in stage 2); export to a new folder, old teacher untouched
$PY -m src.export_teacher_v2 --variant V1_noctx --seeds 0 1 2 --out-dir results/teacher_v2 > results/allds1/export_v2.log 2>&1
echo "=== ALL_DONE $(date)"
