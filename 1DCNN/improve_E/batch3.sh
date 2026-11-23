#!/bin/bash
cd /home/i230510/Desktop/arrhythmiaClassifier/1DCNN/improve_E
sleep 60
while pgrep -f 'batch2.sh' >/dev/null; do sleep 30; done
../../.venv/bin/python e.py --variants X_svdb X_both X_incart A_warp A_wander --splits full cv5 --seeds 0 1 2 --full-seeds 0 1 2 3 4 --workers 20 > logs/batch3.log 2>&1
