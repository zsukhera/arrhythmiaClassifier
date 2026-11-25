# paper9 CNNTransformer summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 252977 | 45.92 ± 3.80 | 27.62 ± 9.92 | 25.73 ± 9.73 | 86.55 ± 15.18 | 57.86 ± 10.20 | 47.94 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 82.58 ± 7.12 | 89.03 ± 0.00 | 93.03 ± 2.85 | 82.58 ± 7.12 | 35.55 ± 6.20 | 44.44 ± 7.75 | 59.01 ± 10.28 | 85.96 ± 5.09 | 0.41 ± 0.15 | 19.62 ± 5.52 | 11.10 ± 5.04 | 82.04 ± 22.15 | 65.13 ± 22.61 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 89.32 | 89.03 | 95.73 | 89.32 | 39.78 | 49.73 | 66.00 | 18.84 | 12.54 | 94.54 | 83.20 | 0.0245 → 0.0453 (T=1.23) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.616 | 91.72 | 70.62 | 60.51 | 65.18 | 94.32 | 80.24 | 91.72 | 90.05 | 61.76 |

## Is the KAN head (paper4) earning its cost? Transformer baseline vs KAN-Former

paper4's KAN-Former rows are in the reference table below (3-class, all-DS1 training: not the same protocol). Compare on DS1-val macro-F1 after re-running paper4 with this exact split if needed.

Xia et al. report accuracy 97.66 % (97.93 % with Icentia11k pretraining); it is unknown whether this is plain or one-vs-rest accuracy, so both of ours are listed (DS2 table: 'acc (plain)' and 'OvR acc').
- DEFAULT: DS1-val macro-F1 sel 45.92, DS2 plain acc 82.58 / OvR 93.03

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| Xia, Xiong, Wang 2023 CNN+Transformer (+DAE) (reported, not reproduced) | AAMI 5-class (abstract only) | 97.66 (97.93 with Icentia11k DAE); plain or OvR unknown | not verified | n/a | n/a | n/a | BSPC 86:105271, 2023 (abstract) |
