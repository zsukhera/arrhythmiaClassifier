# paper5 MultiLevelRNN summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

**Protocol all_ds1.** E* = median best epoch count of a patient-grouped K-fold CV over all DS1 records (seed 0, early stopping on the held-out fold); every seed is then refitted on ALL DS1 records for exactly E* epochs (same lr schedule, last weights). The 'DS1-val' columns below are the CV's out-of-fold DS1 predictions (held-out patients, identical for every seed, so their std is 0); temperature, binary threshold and offsets are fitted on them. DS2 is evaluated once.

| config | E* | fold best epochs | fold sel F1 (mean ± std) | OOF DS1 sel F1 |
|---|---|---|---|---|
| DEFAULT | 9 | [2, 41, 14, 3, 9] | 73.96 ± 12.38 | 71.65 |

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 153251 | 71.65 ± 0.00 | 64.19 ± 0.00 | 20.95 ± 0.00 | 79.07 ± 0.00 | 93.33 ± 0.00 | 71.65 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 88.07 ± 3.85 | 89.74 ± 0.00 | 92.04 ± 2.57 | 88.07 ± 3.85 | 61.31 ± 5.25 | n/a | 61.31 ± 5.25 | 89.46 ± 2.78 | 0.53 ± 0.08 | 24.10 ± 2.99 | 25.60 ± 9.55 | 94.62 ± 1.10 | 52.79 ± 16.58 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 92.38 | 89.74 | 94.92 | 92.38 | 64.49 | n/a | 64.49 | 18.35 | 29.13 | 95.19 | 61.20 | 0.0134 → 0.0103 (T=0.97) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.812 | 95.98 | 72.00 | 86.53 | 78.60 | 98.72 | 88.19 | 95.98 | 93.66 | 72.39 |

## Does stacking / the second level help? (DS1-val macro-F1 sel, mean over seeds)

- DEFAULT: 71.65 (params 153251)

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| Essa & Xie 2021 CNN-LSTM ensemble [B] (reported, not reproduced) | 4-class N,S,V,F | 95.81 | 71.06 (avg F1) | 65.51 | 66.19 | 93.91 | IEEE Access 2021 (per-class values from a partial read) |
| Ahmadabadi & Sadr 2026 hierarchical [A] (reported, not reproduced) | split/PPV/F1 NOT verified (abstract only) | 97.23 | not in abstract | 93.23 | n/a | 97.07 | Sci. Rep. 2026 abstract |
