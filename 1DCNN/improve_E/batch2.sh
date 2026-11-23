#!/bin/bash
cd /home/i230510/Desktop/arrhythmiaClassifier/1DCNN/improve_E
while pgrep -f 'e.py --variants FZ ' >/dev/null; do sleep 30; done
../../.venv/bin/python e.py --variants COS S_aami S_rand RR_ratio RR_prev RR_short RR_cv RR_sofar RR_all C4_ref W96 W128 WP96 L2 F16 F24 C2 --splits full cv5 --seeds 0 1 2 --full-seeds 0 1 2 3 4 --workers 20 > logs/batch2.log 2>&1
