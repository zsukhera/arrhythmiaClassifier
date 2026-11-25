# paper11 results summary

All rows for our models are computed by `src/run_experiment.py` from saved predictions. Selection = free-running DS1-val macro-F1 over N,S,V,F; DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (the paper-style 'ACC'); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

## DS1-val (patient-wise validation, free-running; teacher-forced is diagnostic only)

| config | seeds | params | macro-F1 sel (FR) | macro-F1 sel (TF) | TF − FR | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 1,682,821 | 50.58 ± 1.68 | 60.53 ± 1.69 | +9.96 | 25.18 ± 7.97 | 24.98 ± 6.43 | 84.45 ± 3.55 | 63.49 ± 9.15 | 49.41 |

## DS2 (inter-patient test, free-running), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | macro-F1 N,S,V,F | macro-F1 N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 88.70 ± 3.11 | 89.03 ± 0.00 | 95.48 ± 1.24 | 88.70 ± 3.11 | 38.34 ± 0.88 | 47.93 ± 1.10 | 62.14 ± 1.60 | 89.83 ± 1.67 | 0.52 ± 0.06 | 14.50 ± 4.62 | 9.75 ± 3.05 | 83.49 ± 3.19 | 78.47 ± 5.52 |

## DS2, logit-averaged ensemble of the seeds

| config | seeds | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | Se F | ECE before → after T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 90.74 | 89.03 | 96.30 | 90.74 | 38.48 | 48.10 | 62.97 | 11.81 | 9.09 | 85.10 | 80.97 | 2.06 | 0.0235 → 0.0230 (T=1.18) |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | DS2 acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed | 0.747 | 93.66 | 66.28 | 73.38 | 69.65 | 97.04 | 83.05 | 93.66 | 92.18 | 66.20 |

## Error propagation (seed 0, free-running)

| config | split | acc(t given t-1 right) | acc(t given t-1 wrong) | mean error run | runs ≥ 3 |
|---|---|---|---|---|---|
| DEFAULT | val | 92.95 | 45.94 | 2.14 | 10.01 |
| DEFAULT | ds2 | 93.62 | 45.22 | 2.16 | 16.54 |

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| paper6 BiRNN tagger, paper7-10 | | n/a | n/a | n/a | n/a | n/a | no results in this repository |
| Mousavi & Afghah 2019 (reported, not reproduced) | 3-class N,S,V | "ACC" 99.53 (OvR); implied plain 99.30 | implied 96.68 (from their Se/PPV) | 88.94 | 92.57 | 99.94 | ICASSP 2019 Table III |

Consistency check of the paper's numbers (computed): total DS2 errors e = 346 of 49,248 beats gives plain accuracy 99.30 % and 1 − 2e/3 = 99.53 %, which is the reported 99.53: the paper's ACC is the one-vs-rest mean.
