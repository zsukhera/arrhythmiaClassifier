# paper10 SimpleKAN summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

**Protocol all_ds1.** E* = median best epoch count of a patient-grouped K-fold CV over all DS1 records (seed 0, early stopping on the held-out fold); every seed is then refitted on ALL DS1 records for exactly E* epochs (same lr schedule, last weights). The 'DS1-val' columns below are the CV's out-of-fold DS1 predictions (held-out patients, identical for every seed, so their std is 0); temperature, binary threshold and offsets are fitted on them. DS2 is evaluated once.

| config | E* | fold best epochs | fold sel F1 (mean ± std) | OOF DS1 sel F1 |
|---|---|---|---|---|
| DEFAULT | 108 | [129, 101, 118, 101, 108] | 64.32 ± 13.50 | 63.09 |

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 17232 | 63.09 ± 0.00 | 26.27 ± 0.00 | 18.83 ± 0.00 | 87.06 ± 0.00 | 60.14 ± 0.00 | 63.09 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 93.01 ± 1.16 | 89.74 ± 0.00 | 95.34 ± 0.77 | 93.01 ± 1.16 | 67.90 ± 3.43 | n/a | 67.90 ± 3.43 | 93.06 ± 0.84 | 0.66 ± 0.03 | 27.73 ± 10.14 | 33.53 ± 3.18 | 92.36 ± 2.13 | 67.25 ± 10.18 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 95.01 | 89.74 | 96.68 | 95.01 | 71.67 | n/a | 71.67 | 26.78 | 44.52 | 94.35 | 75.00 | 0.0314 → 0.0412 (T=1.06) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.953 | 95.66 | 58.76 | 98.15 | 73.51 | 99.87 | 85.57 | 95.66 | 96.44 | 83.05 |

## KAN vs MLP (DS1-val macro-F1 sel, mean over seeds; params)

- DEFAULT: 63.09 (params 17232)
- LightGBM on the same features (DEFAULT feature set): DS1-val macro-F1 sel 100.00; DS2 acc 95.78, macro-F1 sel 77.62, Se S 41.64

## int8 LUT (K7) vs float, seed 0

- agreement with the float model: DS1-val 99.99 %, DS2 99.11 %; LUT DS2 macro-F1 sel 61.68
- memory 119.4 KB (1904 edges x 64 int8), ops/beat {'lut_lookups': 1904, 'int_adds': 1904, 'index_calc': 90, 'layernorm_tanh_float_ops': 384}
- paper3's int8 student is ~10 KB (reports/cnn-improve.md), so compare against that budget.

## Pruning (K6): 50 % of edges removed per layer within 1 point of DS1-val macro-F1 (99.91 -> 99.29); edges kept [672, 256, 24] of [1344, 512, 48]

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| MAK-Net, Zhao et al. 2025 (CNN+BiGRU+KAN) (reported, not reproduced) | AAMI 5-class, 60/20/20 BEAT split (not inter-patient) | 99.8 | 98.88 | n/a | n/a | n/a | Sensors 25(13):3928 (not comparable) |
| Jain & Yadav 2025 DenseKAN on Kaggle features (reported, not reproduced) | 5-class, split not stated (not comparable) | 93 (97 with LSTM) | n/a | n/a | n/a | n/a | GreenAI 2025 |
