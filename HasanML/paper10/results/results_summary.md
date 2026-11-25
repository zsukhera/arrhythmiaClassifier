# paper10 SimpleKAN summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 17520 | 44.18 ± 1.46 | 30.92 ± 8.14 | 26.03 ± 5.05 | 70.17 ± 6.45 | 45.88 ± 0.92 | 43.75 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 87.00 ± 1.81 | 89.03 ± 0.00 | 94.80 ± 0.72 | 87.00 ± 1.81 | 38.73 ± 1.08 | 48.41 ± 1.34 | 64.29 ± 1.72 | 88.70 ± 0.94 | 0.50 ± 0.03 | 40.70 ± 10.87 | 26.62 ± 2.28 | 85.15 ± 1.09 | 56.49 ± 4.36 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 88.18 | 89.03 | 95.27 | 88.18 | 39.68 | 49.60 | 66.03 | 43.88 | 29.74 | 85.50 | 57.24 | 0.0350 → 0.0481 (T=1.19) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.122 | 82.08 | 90.08 | 36.99 | 52.45 | 81.10 | 70.70 | 82.08 | 88.84 | 61.94 |

## KAN vs MLP (DS1-val macro-F1 sel, mean over seeds; params)

- DEFAULT: 44.18 (params 17520)
- LightGBM on the same features (DEFAULT feature set): DS1-val macro-F1 sel 42.10; DS2 acc 86.23, macro-F1 sel 41.03, Se S 9.15

## int8 LUT (K7) vs float, seed 0

- agreement with the float model: DS1-val 98.98 %, DS2 99.22 %; LUT DS2 macro-F1 sel 48.76
- memory 121.4 KB (1936 edges x 64 int8), ops/beat {'lut_lookups': 1936, 'int_adds': 1936, 'index_calc': 90, 'layernorm_tanh_float_ops': 384}
- paper3's int8 student is ~10 KB (reports/cnn-improve.md), so compare against that budget.

## Pruning (K6): 70 % of edges removed per layer within 1 point of DS1-val macro-F1 (42.83 -> 42.61); edges kept [403, 154, 24] of [1344, 512, 80]

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| MAK-Net, Zhao et al. 2025 (CNN+BiGRU+KAN) (reported, not reproduced) | AAMI 5-class, 60/20/20 BEAT split (not inter-patient) | 99.8 | 98.88 | n/a | n/a | n/a | Sensors 25(13):3928 (not comparable) |
| Jain & Yadav 2025 DenseKAN on Kaggle features (reported, not reproduced) | 5-class, split not stated (not comparable) | 93 (97 with LSTM) | n/a | n/a | n/a | n/a | GreenAI 2025 |
