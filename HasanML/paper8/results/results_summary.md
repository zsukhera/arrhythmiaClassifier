# paper8 DenseGRU summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 745009 | 46.52 ± 1.38 | 27.47 ± 11.46 | 23.86 ± 11.25 | 81.16 ± 5.28 | 59.42 ± 10.79 | 46.82 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 81.76 ± 2.55 | 89.03 ± 0.00 | 92.71 ± 1.02 | 81.76 ± 2.55 | 35.30 ± 0.97 | 44.13 ± 1.21 | 58.80 ± 1.61 | 85.19 ± 1.60 | 0.34 ± 0.05 | 14.47 ± 2.04 | 4.97 ± 1.11 | 81.44 ± 7.37 | 78.23 ± 5.70 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 83.50 | 89.03 | 93.40 | 83.50 | 37.04 | 46.30 | 61.74 | 15.51 | 5.46 | 85.75 | 87.32 | 0.0786 → 0.0708 (T=1.08) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.689 | 85.32 | 52.81 | 37.87 | 44.11 | 89.33 | 67.83 | 85.32 | 83.58 | 45.22 |

## Guo et al. 2019 per-class F1 vs ours (DS2)

| row | F1 N | F1 S | F1 V | F1 F | mean of 4 |
|---|---|---|---|---|---|
| Guo 2019, trained on balanced DS1 + svdb (reported, not reproduced; per 10-s window) | 92.67 | 60.85 | 89.51 | 62.65 | 76.42 (our arithmetic) |
| DEFAULT (ours, per beat) | 89.59 | 7.34 | 79.47 | 0.10 | 44.13 |

MSHAN (Karmel et al., Front. Artif. Intell. 9:1867173, 2026): DS1/DS2 accuracy 96.25 %, macro-F1 95.16 %, but classes N, L, R, A, V (not AAMI): related, NOT comparable.

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| Guo, Sim, Matuszewski 2019 DenseNet+GRU (DS1+svdb training) (reported, not reproduced) | AAMI, per 10-s window | not reported | 76.42 (our mean of their 4 per-class F1) | n/a (F1 60.85) | n/a | n/a (F1 89.51) | Biocybern. Biomed. Eng. 2019 (preprint arXiv:1810.04121) |
