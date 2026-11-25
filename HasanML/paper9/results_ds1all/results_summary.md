# paper9 CNNTransformer summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

**Protocol all_ds1.** E* = median best epoch count of a patient-grouped K-fold CV over all DS1 records (seed 0, early stopping on the held-out fold); every seed is then refitted on ALL DS1 records for exactly E* epochs (same lr schedule, last weights). The 'DS1-val' columns below are the CV's out-of-fold DS1 predictions (held-out patients, identical for every seed, so their std is 0); temperature, binary threshold and offsets are fitted on them. DS2 is evaluated once.

| config | E* | fold best epochs | fold sel F1 (mean ± std) | OOF DS1 sel F1 |
|---|---|---|---|---|
| DEFAULT | 18 | [18, 8, 8, 20, 50] | 79.54 ± 14.64 | 83.53 |

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 252847 | 83.53 ± 0.00 | 59.32 ± 0.00 | 75.07 ± 0.00 | 83.32 ± 0.00 | 88.43 ± 0.00 | 83.53 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 91.38 ± 0.92 | 89.74 ± 0.00 | 94.26 ± 0.61 | 91.38 ± 0.92 | 63.86 ± 3.13 | n/a | 63.86 ± 3.13 | 92.13 ± 0.68 | 0.62 ± 0.02 | 22.58 ± 5.79 | 18.14 ± 3.63 | 95.14 ± 0.41 | 62.47 ± 7.23 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 92.26 | 89.74 | 94.84 | 92.26 | 64.04 | n/a | 64.04 | 18.73 | 16.38 | 95.31 | 65.56 | 0.0199 → 0.0608 (T=0.32) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.571 | 95.24 | 90.33 | 71.07 | 79.55 | 95.80 | 88.43 | 95.24 | 94.69 | 78.07 |

## Is the KAN head (paper4) earning its cost? Transformer baseline vs KAN-Former

paper4's KAN-Former rows are in the reference table below (3-class, all-DS1 training: not the same protocol). Compare on DS1-val macro-F1 after re-running paper4 with this exact split if needed.

Xia et al. report accuracy 97.66 % (97.93 % with Icentia11k pretraining); it is unknown whether this is plain or one-vs-rest accuracy, so both of ours are listed (DS2 table: 'acc (plain)' and 'OvR acc').
- DEFAULT: DS1-val macro-F1 sel 83.53, DS2 plain acc 91.38 / OvR 94.26

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| Xia, Xiong, Wang 2023 CNN+Transformer (+DAE) (reported, not reproduced) | AAMI 5-class (abstract only) | 97.66 (97.93 with Icentia11k DAE); plain or OvR unknown | not verified | n/a | n/a | n/a | BSPC 86:105271, 2023 (abstract) |
