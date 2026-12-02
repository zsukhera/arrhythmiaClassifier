# paper12 results (3-class N,S,V)

Protocol all_ds1: students and teachers train on all 22 DS1 records; every choice (teacher gate, T_cal, KD grid, ensemble weight, logit offsets, thresholds) is made on patient-grouped 5-fold CV over DS1 (out-of-fold = held-out patients). DS2 is evaluated once per frozen configuration. Mean ± std over seeds; 'ens' = logit-averaged seeds.

plain acc = 1 - e. micro-F1 equals plain accuracy (asserted in code). The 'predict all N' baseline on DS2 is 89.74 %.

## DS2 (inter-patient test), 3-class N/S/V

| row | macro-F1 (N,S,V) | Se_S | PPV_S | Se_V | PPV_V | plain acc | params | INT8 size |
|---|---|---|---|---|---|---|---|---|
| Farag 2023 Model 6 (reported, not reproduced) | 92.17 | 81.6 | 82.7 | 95.0 | n/a | 98.18 (avg acc) | 1,267 | ~7 KB |
| paper3 p1_best (as given, 5 seeds) | 90.27 ± 0.77 | 81.2 | 75.0 | 94.9 | n/a | 97.63 ± 0.25 | 1,267 | 10.6 KB |
| S0 = paper3 p1_best re-run here (10 seeds) | 89.70 ± 1.46 | 79.85 ± 4.38 | 72.29 ± 5.35 | 94.49 ± 0.98 | 94.81 ± 0.93 | 97.51 ± 0.37 | 1,267 |  |
| S0 ensemble | 91.35 | 83.23 | 76.34 | 95.34 | 95.70 | 97.92 |  |  |
| KD pipeline check: Distiller with alpha = 0 | 89.70 ± 1.46 | 79.85 ± 4.38 | 72.29 ± 5.35 | 94.49 ± 0.98 | 94.81 ± 0.93 | 97.51 ± 0.37 | 1,267 |  |
| Teacher default_cnn_s_weighted_ce (fp32, 5-seed ensemble) | 72.40 | 60.04 | 33.96 | 92.80 | 67.50 | 91.62 | 21763 |  |
| Teacher ResNet+LSTM ensemble (w = 0.6, arithmetic) | 74.66 | 42.46 | 39.41 | 93.20 | 79.57 | 94.26 |  |  |
| KD student, source self (T=1, alpha=0.9, fp32) | 85.91 ± 3.94 | 61.36 ± 15.34 | 64.82 ± 5.71 | 96.35 ± 0.42 | 97.20 ± 0.21 | 97.14 ± 0.50 | 1,267 |  |
| KD student, source resnet_insample (T=4, alpha=0.9, fp32) | 82.14 ± 0.88 | 89.35 ± 2.71 | 48.52 ± 2.57 | 88.18 ± 1.37 | 84.58 ± 2.58 | 94.72 ± 0.44 | 1,267 |  |
| KD student, source resnet_oof (T=1, alpha=0.9, fp32) | 84.90 ± 1.01 | 85.10 ± 4.19 | 53.55 ± 1.98 | 93.00 ± 0.60 | 89.21 ± 2.06 | 95.93 ± 0.26 | 1,267 |  |
| KD final + logit offsets (fp32; offsets [0.0, 0.0, -0.5]) | 82.21 ± 0.81 | 92.60 ± 1.14 | 47.04 ± 2.31 | 82.39 ± 1.82 | 91.98 ± 1.46 | 94.80 ± 0.39 | 1,267 |  |
| S0 + logit offsets (fp32; [0.0, 0.8, -2.8]) | 84.79 ± 1.25 | 87.37 ± 1.84 | 54.88 ± 3.67 | 80.57 ± 2.39 | 98.96 ± 0.23 | 96.17 ± 0.40 | 1,267 |  |

## Is KD better than S0? (paired bootstrap over the 22 DS2 records, 1000 resamples)

- Frozen KD cell: source **resnet_insample**, T = 4, alpha = 0.9 (best DS1-OOF macro-F1 of the grid, seeds [0, 1, 2]).
- Mean over seeds of (KD_i - S0_i): -7.56 points, 95 % CI [-11.05, -1.09], P(diff > 0) = 0.01.
- 10-seed ensembles (KD ens - S0 ens): -8.07, 95 % CI [-11.75, -1.19].
- Verdict: significant at 95 % (the CI over patients excludes 0).

## DS1 out-of-fold (patient-wise CV; the numbers every choice was made on)

| row | macro-F1 (N,S,V) | Se_S | PPV_S | Se_V | PPV_V | plain acc | params | INT8 size |
|---|---|---|---|---|---|---|---|---|
| S0 (OOF, 10 seeds) | 57.32 ± 2.36 | 21.76 ± 3.82 | 18.98 ± 3.17 | 88.42 ± 1.19 | 43.58 ± 4.96 | 87.95 ± 1.80 | 1,267 |  |
| Teacher default_cnn_s_weighted_ce (per-seed mean) | 63.63 ± 1.00 | 61.19 ± 4.76 | 32.89 ± 6.20 | 85.70 ± 3.92 | 41.05 ± 3.34 | 87.49 ± 1.00 |  |  |
| Teacher default_cnn_s_weighted_ce (seed ensemble) | 63.96 | 61.97 | 32.05 | 86.56 | 41.51 | 87.79 |  |  |
| paper7 LSTM (its own CV OOF) | 58.97 | 51.38 | 8.39 | 87.06 | 60.00 | 84.45 |  |  |
| Teacher ResNet+LSTM | 65.58 | 60.49 | 29.94 | 89.07 | 47.69 | 89.54 |  |  |
| KD frozen cell (OOF, seeds [0, 1, 2]) | 70.35 ± 2.08 | 56.64 ± 4.61 | 32.39 ± 1.23 | 85.69 ± 0.92 | 64.23 ± 5.49 | 93.11 ± 0.91 | 1,267 |  |
| KD frozen cell + offsets (OOF; offsets fitted on these beats) | 71.57 ± 2.35 | 60.84 ± 6.72 | 30.44 ± 1.71 | 79.59 ± 1.34 | 74.74 ± 6.56 | 94.08 ± 0.78 | 1,267 |  |

## Teacher gate (OOF macro-F1 must beat S0 by >= 1.0 point; Se_S and PPV_S not both lower)

- TEACHER GATE default_cnn_s_weighted_ce: OOF macro-F1 63.63 vs S0 57.32 (delta +6.31, need >= 1.0) -> PASS
- TEACHER GATE ResNet+LSTM (w=0.6, arithmetic): OOF macro-F1 65.58 vs S0 57.32 -> PASS

- default_cnn_s_weighted_ce: T_cal 1.602; OOF ECE 0.0584 -> 0.0269, NLL 0.3819 -> 0.3315; E* 4 (fold best epochs [3, 55, 4, 4, 4, 4, 40, 30, 5, 3, 3, 43, 5, 4, 9, 4, 48, 3, 4, 5, 5, 23, 4, 4, 15])

## KD grid (student CV over DS1, OOF macro-F1 N,S,V, mean of seeds [0, 1, 2]); S0 on the same seeds: 57.62

| source | T | alpha | OOF macro-F1 | OOF Se_S | OOF PPV_S |
|---|---|---|---|---|---|
| resnet_insample | 4 | 0.9 | 70.35 | 56.64 | 32.39 |
| resnet_insample | 8 | 0.9 | 70.10 | 55.30 | 33.44 |
| resnet_insample | 2 | 0.9 | 67.63 | 51.34 | 30.01 |
| resnet_insample | 4 | 0.7 | 67.10 | 44.74 | 29.61 |
| resnet_insample | 1 | 0.9 | 66.67 | 51.06 | 31.14 |
| resnet_insample | 8 | 0.7 | 66.36 | 42.97 | 28.64 |
| resnet_insample | 2 | 0.7 | 64.51 | 40.32 | 27.39 |
| resnet_oof | 1 | 0.9 | 63.14 | 42.06 | 44.35 |
| self | 1 | 0.9 | 62.82 | 28.25 | 22.76 |
| resnet_insample | 1 | 0.7 | 62.56 | 34.92 | 24.77 |
| self | 4 | 0.9 | 62.12 | 31.04 | 23.28 |
| self | 1 | 0.7 | 61.72 | 28.99 | 23.87 |
| self | 8 | 0.9 | 61.55 | 32.10 | 24.44 |
| resnet_insample | 8 | 0.5 | 61.50 | 24.79 | 20.09 |
| self | 2 | 0.7 | 61.21 | 29.20 | 24.01 |
| self | 2 | 0.9 | 61.21 | 29.20 | 22.90 |
| resnet_oof | 2 | 0.9 | 61.05 | 42.48 | 43.65 |
| resnet_oof | 4 | 0.9 | 60.93 | 42.02 | 44.90 |
| resnet_insample | 2 | 0.5 | 60.85 | 26.69 | 20.04 |
| self | 4 | 0.7 | 60.64 | 28.18 | 22.01 |
| self | 8 | 0.7 | 60.63 | 27.51 | 22.71 |
| self | 2 | 0.5 | 60.39 | 24.79 | 21.22 |
| resnet_oof | 8 | 0.9 | 60.28 | 41.95 | 45.19 |
| resnet_insample | 4 | 0.5 | 60.08 | 23.34 | 18.31 |
| self | 4 | 0.5 | 59.90 | 26.06 | 21.68 |
| resnet_oof | 4 | 0.7 | 59.89 | 32.73 | 39.32 |
| resnet_oof | 1 | 0.7 | 59.83 | 28.67 | 35.89 |
| self | 1 | 0.5 | 59.70 | 23.73 | 21.02 |
| self | 8 | 0.5 | 59.57 | 25.53 | 22.08 |
| resnet_oof | 2 | 0.7 | 59.26 | 32.45 | 38.71 |
| self | 2 | 0.3 | 58.92 | 23.48 | 21.59 |
| resnet_oof | 8 | 0.7 | 58.84 | 29.10 | 35.12 |
| self | 1 | 0.3 | 58.76 | 23.94 | 21.59 |
| self | 4 | 0.3 | 58.02 | 21.82 | 20.30 |
| resnet_insample | 1 | 0.5 | 57.78 | 22.92 | 19.05 |
| self | 8 | 0.3 | 57.67 | 23.45 | 21.41 |
| resnet_insample | 4 | 0.3 | 56.95 | 16.84 | 14.05 |
| resnet_insample | 8 | 0.3 | 56.62 | 16.77 | 13.76 |
| resnet_insample | 1 | 0.3 | 56.56 | 18.82 | 16.56 |
| resnet_insample | 2 | 0.3 | 56.26 | 18.47 | 15.11 |
| resnet_oof | 2 | 0.5 | 56.03 | 19.53 | 24.30 |
| resnet_oof | 1 | 0.5 | 55.94 | 16.81 | 22.17 |
| resnet_oof | 8 | 0.5 | 55.72 | 20.27 | 24.82 |
| resnet_oof | 4 | 0.5 | 55.44 | 19.67 | 24.88 |
| resnet_oof | 1 | 0.3 | 55.20 | 17.30 | 18.90 |
| resnet_oof | 2 | 0.3 | 54.78 | 14.19 | 17.24 |
| resnet_oof | 8 | 0.3 | 54.52 | 15.25 | 17.88 |
| resnet_oof | 4 | 0.3 | 54.16 | 14.72 | 18.21 |

