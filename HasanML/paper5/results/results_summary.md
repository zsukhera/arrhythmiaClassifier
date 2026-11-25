# paper5 MultiLevelRNN summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 153381 | 51.07 ± 1.37 | 38.79 ± 7.44 | 36.14 ± 8.00 | 87.29 ± 4.59 | 63.66 ± 4.81 | 52.16 |
| R8_last | 5 | 153381 | 49.53 ± 1.62 | 40.83 ± 8.86 | 34.71 ± 4.03 | 83.09 ± 2.72 | 57.43 ± 5.33 | 50.09 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 82.53 ± 3.76 | 89.03 ± 0.00 | 93.01 ± 1.51 | 82.53 ± 3.76 | 33.13 ± 2.66 | 41.42 ± 3.32 | 54.54 ± 4.41 | 85.14 ± 2.86 | 0.39 ± 0.06 | 11.50 ± 5.09 | 9.26 ± 3.75 | 89.15 ± 4.14 | 50.39 ± 10.70 |
| R8_last | 86.05 ± 3.03 | 89.03 ± 0.00 | 94.42 ± 1.21 | 86.05 ± 3.03 | 34.87 ± 1.71 | 43.59 ± 2.14 | 58.00 ± 2.86 | 87.66 ± 1.90 | 0.45 ± 0.06 | 12.35 ± 4.54 | 8.30 ± 2.74 | 87.53 ± 4.42 | 61.12 ± 8.44 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 87.57 | 89.03 | 95.03 | 87.57 | 34.80 | 43.50 | 57.92 | 8.71 | 10.83 | 90.87 | 57.32 | 0.0175 → 0.0203 (T=1.04) | n/a |
| R8_last | 89.02 | 89.03 | 95.61 | 89.02 | 36.17 | 45.21 | 60.28 | 10.18 | 9.70 | 91.21 | 65.52 | 0.0318 → 0.0300 (T=1.39) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.560 | 89.60 | 72.00 | 51.88 | 60.30 | 91.77 | 77.16 | 89.60 | 88.69 | 58.60 |
| R8_last | collapsed P(arr)=1-P(N) | 0.174 | 82.75 | 77.08 | 36.46 | 49.51 | 83.45 | 69.55 | 82.75 | 90.16 | 61.95 |

## Does stacking / the second level help? (DS1-val macro-F1 sel, mean over seeds)

- DEFAULT: 51.07 (params 153381)
- R8_last: 49.53 (params 153381)

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| Essa & Xie 2021 CNN-LSTM ensemble [B] (reported, not reproduced) | 4-class N,S,V,F | 95.81 | 71.06 (avg F1) | 65.51 | 66.19 | 93.91 | IEEE Access 2021 (per-class values from a partial read) |
| Ahmadabadi & Sadr 2026 hierarchical [A] (reported, not reproduced) | split/PPV/F1 NOT verified (abstract only) | 97.23 | not in abstract | 93.23 | n/a | 97.07 | Sci. Rep. 2026 abstract |
