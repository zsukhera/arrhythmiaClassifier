# paper6 BiRNN tagger summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 729093 | 46.92 ± 1.12 | 24.68 ± 6.77 | 31.56 ± 4.57 | 82.83 ± 5.64 | 53.57 ± 5.23 | 46.78 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 91.51 ± 0.43 | 89.03 ± 0.00 | 96.60 ± 0.17 | 91.51 ± 0.43 | 39.03 ± 0.94 | 48.78 ± 1.18 | 64.27 ± 1.92 | 91.38 ± 0.40 | 0.57 ± 0.02 | 12.00 ± 3.83 | 10.85 ± 2.75 | 85.45 ± 3.90 | 86.04 ± 6.28 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 92.00 | 89.03 | 96.80 | 92.00 | 39.31 | 49.14 | 64.87 | 9.69 | 9.77 | 88.89 | 88.78 | 0.0569 → 0.0497 (T=2.25) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.156 | 91.71 | 68.48 | 60.85 | 64.44 | 94.57 | 79.87 | 91.71 | 92.92 | 66.70 |

## Consistency check of Mousavi & Afghah's DS2 numbers (computed)

Their Se give e = 346 errors in 49,248 beats: plain accuracy 99.30 %, one-vs-rest 1 - 2e/3 = 99.53 % (= their reported 99.53). Implied N,S,V macro-F1 from their Se/PPV: 96.68. Compare our OvR accuracy with their 99.53, never our plain accuracy.

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| Mousavi & Afghah 2019 seq2seq (reported, not reproduced) | 3-class N,S,V | "ACC" 99.53 (OvR; plain <= ~99.3) | not reported | 88.94 | 92.57 | 99.94 | ICASSP 2019 Table III |
