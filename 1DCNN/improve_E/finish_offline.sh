#!/bin/bash
# cnn-improve-2: deterministic re-generation of all result tables (no training). Log: logs/finish_offline.log
cd /home/i230510/Desktop/arrhythmiaClassifier/1DCNN/improve_E
PY=../../.venv/bin/python
export OMP_NUM_THREADS=4 PYTHONPATH=../../HasanML/paper3
$PY analyze.py table
$PY select.py
$PY analyze.py gate --variants FZ S_rand X_both K_XLW
[ -f results/int8_size_k.json ] || $PY int8size.py --variants FZ_E80 K_XLW K_LW K_XL K_XW --tag _k
$PY maketable.py
$PY ds2metrics.py FZ:100 FZ_E80:80 X_both:100 K_XLW:100 S_rand:100
echo ALL_DONE
