# paper8 DenseGRU summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

**Protocol all_ds1.** E* = median best epoch count of a patient-grouped K-fold CV over all DS1 records (seed 0, early stopping on the held-out fold); every seed is then refitted on ALL DS1 records for exactly E* epochs (same lr schedule, last weights). The 'DS1-val' columns below are the CV's out-of-fold DS1 predictions (held-out patients, identical for every seed, so their std is 0); temperature, binary threshold and offsets are fitted on them. DS2 is evaluated once.

| config | E* | fold best epochs | fold sel F1 (mean ± std) | OOF DS1 sel F1 |
|---|---|---|---|---|
| DEFAULT | 23 | [24, 33, 11, 17, 23] | 78.34 ± 15.41 | 70.65 |

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 744239 | 70.65 ± 0.00 | 55.08 ± 0.00 | 35.23 ± 0.00 | 88.65 ± 0.00 | 61.36 ± 0.00 | 70.65 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 93.05 ± 1.87 | 89.74 ± 0.00 | 95.37 ± 1.25 | 93.05 ± 1.87 | 66.51 ± 3.22 | n/a | 66.51 ± 3.22 | 92.75 ± 1.46 | 0.64 ± 0.06 | 14.01 ± 2.52 | 24.43 ± 10.57 | 95.85 ± 1.35 | 80.36 ± 13.59 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 95.14 | 89.74 | 96.76 | 95.14 | 70.29 | n/a | 70.29 | 13.77 | 28.56 | 96.68 | 92.98 | 0.0105 → 0.0132 (T=1.10) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.764 | 96.07 | 66.21 | 93.60 | 77.56 | 99.48 | 87.70 | 96.07 | 95.40 | 75.87 |

## Guo et al. 2019 per-class F1 vs ours (DS2)

| row | F1 N | F1 S | F1 V | F1 F | mean of 4 |
|---|---|---|---|---|---|
| Guo 2019, trained on balanced DS1 + svdb (reported, not reproduced; per 10-s window) | 92.67 | 60.85 | 89.51 | 62.65 | 76.42 (our arithmetic) |
| DEFAULT (ours, per beat) | 96.36 | 16.47 | 86.69 | nan | nan |

MSHAN (Karmel et al., Front. Artif. Intell. 9:1867173, 2026): DS1/DS2 accuracy 96.25 %, macro-F1 95.16 %, but classes N, L, R, A, V (not AAMI): related, NOT comparable.

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| Guo, Sim, Matuszewski 2019 DenseNet+GRU (DS1+svdb training) (reported, not reproduced) | AAMI, per 10-s window | not reported | 76.42 (our mean of their 4 per-class F1) | n/a (F1 60.85) | n/a | n/a (F1 89.51) | Biocybern. Biomed. Eng. 2019 (preprint arXiv:1810.04121) |
