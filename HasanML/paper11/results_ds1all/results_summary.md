# paper11 results summary

All rows for our models are computed by `src/run_experiment.py` from saved predictions. Selection = free-running DS1-val macro-F1 over N,S,V,F; DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (the paper-style 'ACC'); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

**Protocol all_ds1.** E* = median best epoch count of a patient-grouped K-fold CV over all DS1 records (seed 0, early stopping on the held-out fold, free-running); every seed is then refitted on ALL DS1 records for exactly E* epochs (same lr / teacher-forcing schedules, last weights). The 'DS1-val' columns below are the CV's out-of-fold DS1 predictions (held-out patients, identical for every seed, so their std is 0); temperature and binary threshold are fitted on them.

| config | E* | fold best epochs | fold FR sel F1 (mean ± std) | OOF DS1 FR sel F1 |
|---|---|---|---|---|
| DEFAULT | 22 | [2, 21, 22, 23, 34] | 76.34 ± 16.40 | 70.63 |

## DS1-val (patient-wise validation, free-running; teacher-forced is diagnostic only)

| config | seeds | params | macro-F1 sel (FR) | macro-F1 sel (TF) | TF − FR | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 1,682,531 | 70.63 ± 0.00 | 75.91 ± 0.00 | +5.28 | 55.93 ± 0.00 | 43.89 ± 0.00 | 92.82 ± 0.00 | 52.56 ± 0.00 | 70.63 |

## DS2 (inter-patient test, free-running), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | macro-F1 N,S,V,F | macro-F1 N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 94.86 ± 0.40 | 89.74 ± 0.00 | 96.57 ± 0.27 | 94.86 ± 0.40 | 70.28 ± 2.79 | n/a | 70.28 ± 2.79 | 94.22 ± 0.48 | 0.71 ± 0.02 | 17.99 ± 7.72 | 32.16 ± 6.94 | 90.89 ± 1.50 | 91.00 ± 2.92 |

## DS2, logit-averaged ensemble of the seeds

| config | seeds | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | Se F | ECE before → after T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 95.19 | 89.74 | 96.79 | 95.19 | 70.02 | n/a | 70.02 | 14.10 | 32.46 | 92.30 | 93.37 | n/a | 0.0312 → 0.0184 (T=2.00) |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | DS2 acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed | 0.548 | 95.64 | 67.50 | 87.07 | 76.04 | 98.85 | 86.82 | 95.64 | 95.62 | 76.16 |

## Error propagation (seed 0, free-running)

| config | split | acc(t given t-1 right) | acc(t given t-1 wrong) | mean error run | runs ≥ 3 |
|---|---|---|---|---|---|
| DEFAULT | val | 97.31 | 29.35 | 3.37 | 16.39 |
| DEFAULT | ds2 | 97.45 | 52.29 | 1.87 | 13.26 |

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| paper5-10 (RNN, BiRNN, LSTM, DenseGRU, CNN+Transformer, KAN) | same pipeline | see ../paper{5..10}/results*/results_summary.md | | | | | computed by those folders |
| Mousavi & Afghah 2019 (reported, not reproduced) | 3-class N,S,V | "ACC" 99.53 (OvR); implied plain 99.30 | implied 96.68 (from their Se/PPV) | 88.94 | 92.57 | 99.94 | ICASSP 2019 Table III |

Consistency check of the paper's numbers (computed): total DS2 errors e = 346 of 49,248 beats gives plain accuracy 99.30 % and 1 − 2e/3 = 99.53 %, which is the reported 99.53: the paper's ACC is the one-vs-rest mean.
