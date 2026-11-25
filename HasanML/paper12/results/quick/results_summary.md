# paper12 results (3-class N,S,V)

Protocol all_ds1: students and teachers train on all 22 DS1 records; every choice (teacher gate, T_cal, KD grid, ensemble weight, logit offsets, thresholds) is made on patient-grouped 3-fold CV over DS1 (out-of-fold = held-out patients). DS2 is evaluated once per frozen configuration. Mean ± std over seeds; 'ens' = logit-averaged seeds.

plain acc = 1 - e. micro-F1 equals plain accuracy (asserted in code). The 'predict all N' baseline on DS2 is 65.06 %.

## DS2 (inter-patient test), 3-class N/S/V

| row | macro-F1 (N,S,V) | Se_S | PPV_S | Se_V | PPV_V | plain acc | params | INT8 size |
|---|---|---|---|---|---|---|---|---|
| Farag 2023 Model 6 (reported, not reproduced) | 92.17 | 81.6 | 82.7 | 95.0 | n/a | 98.18 (avg acc) | 1,267 | ~7 KB |
| paper3 p1_best (as given, 5 seeds) | 90.27 ± 0.77 | 81.2 | 75.0 | 94.9 | n/a | 97.63 ± 0.25 | 1,267 | 10.6 KB |
| S0 = paper3 p1_best re-run here (1 seeds) | 71.70 ± 0.00 | 97.81 ± 0.00 | 99.93 ± 0.00 | 100.00 ± 0.00 | 9.09 ± 0.00 | 99.21 ± 0.00 | 1,267 | 10.9 KB |
| S0 ensemble | 71.70 | 97.81 | 99.93 | 100.00 | 9.09 | 99.21 |  |  |
| KD pipeline check: Distiller with alpha = 0 | 26.28 ± 0.00 | 0.00 ± 0.00 | nan ± nan | 0.00 ± 0.00 | nan ± nan | 65.06 ± 0.00 | 1,267 |  |
| Teacher default_medium_weighted_ce (fp32, 1-seed ensemble) | 49.58 | 74.13 | 63.12 | 0.00 | nan | 75.85 | 148623 |  |
| Teacher ResNet+LSTM ensemble (w = 0.5, arithmetic) | 44.61 | 29.82 | 98.60 | 100.00 | 0.44 | 75.35 |  |  |
| KD student, source self (T=4, alpha=0.7, fp32) | 26.28 ± 0.00 | 0.00 ± 0.00 | nan ± nan | 0.00 ± 0.00 | nan ± nan | 65.06 ± 0.00 | 1,267 |  |
| KD student, source resnet_oof (T=4, alpha=0.7, fp32) | 26.28 ± 0.00 | 0.00 ± 0.00 | nan ± nan | 0.00 ± 0.00 | nan ± nan | 65.06 ± 0.00 | 1,267 |  |
| KD final + logit offsets (fp32; offsets [0.0, 0.55, 0.0]) | 26.28 ± 0.00 | 0.00 ± 0.00 | nan ± nan | 0.00 ± 0.00 | nan ± nan | 65.06 ± 0.00 | 1,267 |  |
| S0 + logit offsets (fp32; [0.0, 2.55, 2.1]) | 74.57 ± 0.00 | 99.51 ± 0.00 | 98.67 ± 0.00 | 100.00 ± 0.00 | 14.29 ± 0.00 | 99.36 ± 0.00 | 1,267 |  |
| S0 INT8 PTQ | 82.89 ± 0.00 | 98.30 ± 0.00 | 99.93 ± 0.00 | 100.00 ± 0.00 | 33.33 ± 0.00 | 99.38 ± 0.00 | 1,267 | 10.9 KB |
| KD final INT8 PTQ | 26.28 ± 0.00 | 0.00 ± 0.00 | nan ± nan | 0.00 ± 0.00 | nan ± nan | 65.06 ± 0.00 | 1,267 | 10.9 KB |
| KD final INT8 PTQ + logit offsets | 26.28 ± 0.00 | 0.00 ± 0.00 | nan ± nan | 0.00 ± 0.00 | nan ± nan | 65.06 ± 0.00 | 1,267 | 10.9 KB |

## Is KD better than S0? (paired bootstrap over the 22 DS2 records, 50 resamples)

- Frozen KD cell: source **self**, T = 4, alpha = 0.7 (best DS1-OOF macro-F1 of the grid, seeds [0]).
- Mean over seeds of (KD_i - S0_i): -45.42 points, 95 % CI [-66.40, -45.42], P(diff > 0) = 0.00.
- 1-seed ensembles (KD ens - S0 ens): -45.42, 95 % CI [-66.40, -45.42].
- Verdict: significant at 95 % (the CI over patients excludes 0).

## DS1 out-of-fold (patient-wise CV; the numbers every choice was made on)

| row | macro-F1 (N,S,V) | Se_S | PPV_S | Se_V | PPV_V | plain acc | params | INT8 size |
|---|---|---|---|---|---|---|---|---|
| S0 (OOF, 10 seeds) | 30.35 ± 0.00 | 0.52 ± 0.00 | 4.08 ± 0.00 | 0.10 ± 0.00 | 100.00 ± 0.00 | 81.34 ± 0.00 | 1,267 |  |
| Teacher default_medium_weighted_ce (per-seed mean) | 35.43 ± 0.00 | 4.12 ± 0.00 | 4.27 ± 0.00 | 5.24 ± 0.00 | 96.30 ± 0.00 | 81.87 ± 0.00 |  |  |
| Teacher default_medium_weighted_ce (seed ensemble) | 35.43 | 4.12 | 4.27 | 5.24 | 96.30 | 81.87 |  |  |
| paper7 LSTM (its own CV OOF) | 93.34 | 69.59 | 98.90 | 99.60 | 99.20 | 98.21 |  |  |
| Teacher ResNet+LSTM | 92.75 | 67.01 | 99.24 | 99.40 | 99.40 | 98.09 |  |  |
| KD frozen cell (OOF, seeds [0]) | 30.18 ± 0.00 | 0.26 ± 0.00 | 0.78 ± 0.00 | 0.00 ± 0.00 | nan ± nan | 81.03 ± 0.00 | 1,267 |  |
| KD frozen cell + offsets (OOF; offsets fitted on these beats) | 32.69 ± 0.00 | 65.98 ± 0.00 | 8.70 ± 0.00 | 0.00 ± 0.00 | nan ± nan | 62.12 ± 0.00 | 1,267 |  |

## Teacher gate (OOF macro-F1 must beat S0 by >= 1.0 point; Se_S and PPV_S not both lower)

- TEACHER GATE default_medium_weighted_ce: OOF macro-F1 35.43 vs S0 30.35 (delta +5.08, need >= 1.0) -> PASS
- TEACHER GATE ResNet+LSTM (w=0.5, arithmetic): OOF macro-F1 92.75 vs S0 30.35 -> PASS

- default_medium_weighted_ce: T_cal 0.500; OOF ECE 0.4141 -> 0.3503, NLL 0.9565 -> 0.8491; E* 2 (fold best epochs [2, 1, 2])

## KD grid (student CV over DS1, OOF macro-F1 N,S,V, mean of seeds [0]); S0 on the same seeds: 30.35

| source | T | alpha | OOF macro-F1 | OOF Se_S | OOF PPV_S |
|---|---|---|---|---|---|
| self | 4 | 0.7 | 30.18 | 0.26 | 0.78 |
| resnet_oof | 4 | 0.7 | 27.79 | 0.52 | 0.17 |

## INT8 and ESP32 fit check

- S0: PTQ drop on DS2 -11.19 macro-F1 points (target <= 0.5).
- final_kd_self_T4_a0.7: PTQ drop on DS2 +0.00 macro-F1 points (target <= 0.5).
- Fit check (deploy seed 0): {"size_bytes": 11136, "size_limit": 13363.199999999999, "activ_peak_bytes": 1476, "arena_limit": 32768, "ops": ["CONCATENATION", "CONV_2D", "FULLY_CONNECTED", "QUANTIZE", "REDUCE_MAX", "RESHAPE", "SOFTMAX", "TANH"], "ops_not_in_tflm": [], "ok": true}
- Input quantisation KD vs paper3 deployed: ECG 0.0366724/20 vs 0.0335408598/22; RR 0.0065875/-128 vs 0.00671685766/-128 -> CHANGED: update the firmware constants (deploy/model_kd_meta.h).

## Binary Normal vs Arrhythmia (aami), DS2, threshold fitted on DS1 OOF

| model | thr | acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | ROC-AUC | PR-AUC | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| S0-bin (dedicated, hard labels) | 0.02 | 98.67 | 99.93 | 96.39 | 98.13 | 97.99 | 98.55 | 99.83 | 99.37 | 99.40 |
| KD-bin (dedicated, distilled) | 0.01 | 34.94 | 100.00 | 34.94 | 51.78 | 0.00 | 25.89 | 17.25 | 24.62 | 51.78 |
| S0 3-class collapsed | 0.07 | 99.14 | 99.93 | 97.65 | 98.78 | 98.71 | 99.06 | 99.98 | 99.95 | 99.50 |
| KD 3-class collapsed | 0.56 | 65.06 | 0.00 | nan | 0.00 | 100.00 | 39.42 | 79.61 | 85.56 | 0.28 |
| KD-bin INT8 PTQ | 0.01 | 34.94 | 100.00 | 34.94 | 51.78 | 0.00 | 25.89 | 8.33 | 24.05 | nan |
| KD-bin INT8 QAT | 0.01 | 34.94 | 100.00 | 34.94 | 51.78 | 0.00 | 25.89 | 23.13 | 26.23 | nan |

## Binary Normal vs Arrhythmia (raw), DS2, threshold fitted on DS1 OOF

| model | thr | acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | ROC-AUC | PR-AUC | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| S0-bin (dedicated, hard labels) | 0.02 | 89.83 | 79.11 | 97.75 | 87.45 | 98.53 | 89.45 | 80.97 | 88.82 | 87.57 |
| KD-bin (dedicated, distilled) | 0.01 | 44.76 | 100.00 | 44.76 | 61.84 | 0.00 | 30.92 | 34.08 | 55.77 | 61.84 |
| S0 3-class collapsed | 0.07 | 89.37 | 78.06 | 97.72 | 86.79 | 98.53 | 88.95 | 78.31 | 87.63 | 87.26 |
| KD 3-class collapsed | 0.56 | 55.24 | 0.00 | nan | 0.00 | 100.00 | 35.58 | 68.60 | 80.56 | 0.22 |

