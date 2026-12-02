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
| Teacher default_cnn_l_weighted_ce (fp32, 5-seed ensemble) | 70.11 | 39.79 | 36.77 | 92.52 | 63.11 | 93.00 | 429315 |  |
| Teacher ResNet+LSTM ensemble (w = 0.8, arithmetic) | 70.73 | 36.15 | 35.85 | 92.92 | 68.66 | 93.54 |  |  |
| KD student, source resnet_oof (T=2, alpha=0.7, fp32) | 80.77 ± 5.87 | 46.65 ± 19.07 | 63.94 ± 10.24 | 89.36 ± 1.14 | 92.62 ± 2.83 | 96.61 ± 0.69 | 1,267 |  |
| KD student, source resnet_insample (T=4, alpha=0.9, fp32) | 84.93 ± 4.67 | 61.64 ± 16.92 | 72.88 ± 6.08 | 90.61 ± 0.89 | 91.06 ± 1.53 | 96.84 ± 0.49 | 1,267 |  |
| KD student, source self (T=1, alpha=0.9, fp32) | 85.91 ± 3.94 | 61.36 ± 15.34 | 64.82 ± 5.71 | 96.35 ± 0.42 | 97.20 ± 0.21 | 97.14 ± 0.50 | 1,267 |  |
| KD final + logit offsets (fp32; offsets [0.0, 1.15, -0.3]) | 86.68 ± 0.98 | 82.78 ± 7.63 | 61.91 ± 3.36 | 88.26 ± 1.11 | 94.43 ± 0.64 | 96.62 ± 0.24 | 1,267 |  |
| S0 + logit offsets (fp32; [0.0, 0.8, -2.8]) | 84.79 ± 1.25 | 87.37 ± 1.84 | 54.88 ± 3.67 | 80.57 ± 2.39 | 98.96 ± 0.23 | 96.17 ± 0.40 | 1,267 |  |

## Is KD better than S0? (paired bootstrap over the 22 DS2 records, 1000 resamples)

- Frozen KD cell: source **resnet_insample**, T = 4, alpha = 0.9 (best DS1-OOF macro-F1 of the grid, seeds [0, 1, 2]).
- Mean over seeds of (KD_i - S0_i): -4.77 points, 95 % CI [-7.72, -0.27], P(diff > 0) = 0.02.
- 10-seed ensembles (KD ens - S0 ens): -3.31, 95 % CI [-6.40, -0.25].
- Verdict: significant at 95 % (the CI over patients excludes 0).

## DS1 out-of-fold (patient-wise CV; the numbers every choice was made on)

| row | macro-F1 (N,S,V) | Se_S | PPV_S | Se_V | PPV_V | plain acc | params | INT8 size |
|---|---|---|---|---|---|---|---|---|
| S0 (OOF, 10 seeds) | 57.32 ± 2.36 | 21.76 ± 3.82 | 18.98 ± 3.17 | 88.42 ± 1.19 | 43.58 ± 4.96 | 87.95 ± 1.80 | 1,267 |  |
| Teacher default_cnn_l_weighted_ce (per-seed mean) | 67.38 ± 1.13 | 48.90 ± 4.67 | 29.11 ± 3.99 | 86.62 ± 1.51 | 58.40 ± 2.16 | 92.10 ± 0.55 |  |  |
| Teacher default_cnn_l_weighted_ce (seed ensemble) | 67.99 | 48.31 | 30.52 | 89.12 | 58.16 | 92.32 |  |  |
| paper7 LSTM (its own CV OOF) | 58.97 | 51.38 | 8.39 | 87.06 | 60.00 | 84.45 |  |  |
| Teacher ResNet+LSTM | 68.17 | 48.94 | 29.00 | 89.76 | 59.79 | 92.52 |  |  |
| KD frozen cell (OOF, seeds [0, 1, 2]) | 66.88 ± 1.55 | 22.53 ± 1.26 | 23.92 ± 2.18 | 84.28 ± 0.43 | 76.44 ± 6.02 | 94.67 ± 0.64 | 1,267 |  |
| KD frozen cell + offsets (OOF; offsets fitted on these beats) | 68.68 ± 1.76 | 42.16 ± 6.92 | 22.48 ± 4.18 | 76.96 ± 1.97 | 81.97 ± 4.53 | 94.25 ± 0.38 | 1,267 |  |

## Teacher gate (OOF macro-F1 must beat S0 by >= 1.0 point; Se_S and PPV_S not both lower)

- TEACHER GATE default_cnn_l_weighted_ce: OOF macro-F1 67.38 vs S0 57.32 (delta +10.06, need >= 1.0) -> PASS
- TEACHER GATE ResNet+LSTM (w=0.8, arithmetic): OOF macro-F1 68.17 vs S0 57.32 -> PASS

- default_cnn_l_weighted_ce: T_cal 1.944; OOF ECE 0.0455 -> 0.0245, NLL 0.2883 -> 0.2211; E* 13 (fold best epochs [33, 24, 2, 15, 9, 14, 16, 2, 11, 4, 20, 16, 32, 11, 15, 13, 9, 2, 18, 9, 8, 8, 20, 19, 5])

## KD grid (student CV over DS1, OOF macro-F1 N,S,V, mean of seeds [0, 1, 2]); S0 on the same seeds: 57.62

| source | T | alpha | OOF macro-F1 | OOF Se_S | OOF PPV_S |
|---|---|---|---|---|---|
| resnet_insample | 4 | 0.9 | 66.88 | 22.53 | 23.92 |
| resnet_insample | 2 | 0.9 | 66.13 | 20.83 | 22.68 |
| resnet_insample | 8 | 0.5 | 65.74 | 22.74 | 24.67 |
| resnet_insample | 2 | 0.7 | 65.68 | 23.91 | 24.43 |
| resnet_insample | 8 | 0.7 | 65.41 | 20.34 | 24.27 |
| resnet_insample | 8 | 0.9 | 65.23 | 17.16 | 21.64 |
| resnet_insample | 4 | 0.7 | 65.00 | 20.20 | 21.87 |
| resnet_insample | 1 | 0.9 | 64.65 | 26.38 | 25.92 |
| resnet_insample | 4 | 0.5 | 63.91 | 20.30 | 21.16 |
| resnet_insample | 8 | 0.3 | 63.84 | 21.43 | 22.90 |
| resnet_insample | 2 | 0.5 | 63.49 | 19.88 | 21.69 |
| resnet_insample | 4 | 0.3 | 63.48 | 22.07 | 23.07 |
| resnet_insample | 1 | 0.7 | 63.41 | 24.12 | 23.64 |
| self | 1 | 0.9 | 62.82 | 28.25 | 22.76 |
| resnet_oof | 2 | 0.7 | 62.62 | 24.93 | 16.80 |
| resnet_oof | 2 | 0.9 | 62.43 | 27.08 | 17.86 |
| resnet_insample | 1 | 0.5 | 62.31 | 22.42 | 22.82 |
| resnet_oof | 1 | 0.9 | 62.24 | 31.50 | 19.56 |
| self | 4 | 0.9 | 62.12 | 31.04 | 23.28 |
| self | 1 | 0.7 | 61.72 | 28.99 | 23.87 |
| self | 8 | 0.9 | 61.55 | 32.10 | 24.44 |
| resnet_insample | 2 | 0.3 | 61.47 | 18.08 | 18.48 |
| self | 2 | 0.7 | 61.21 | 29.20 | 24.01 |
| self | 2 | 0.9 | 61.21 | 29.20 | 22.90 |
| resnet_oof | 1 | 0.5 | 60.99 | 21.93 | 17.53 |
| resnet_insample | 1 | 0.3 | 60.89 | 22.18 | 21.25 |
| resnet_oof | 1 | 0.7 | 60.89 | 27.82 | 20.18 |
| self | 4 | 0.7 | 60.64 | 28.18 | 22.01 |
| self | 8 | 0.7 | 60.63 | 27.51 | 22.71 |
| self | 2 | 0.5 | 60.39 | 24.79 | 21.22 |
| self | 4 | 0.5 | 59.90 | 26.06 | 21.68 |
| resnet_oof | 4 | 0.7 | 59.76 | 17.69 | 12.32 |
| self | 1 | 0.5 | 59.70 | 23.73 | 21.02 |
| self | 8 | 0.5 | 59.57 | 25.53 | 22.08 |
| resnet_oof | 8 | 0.7 | 59.29 | 18.50 | 12.96 |
| resnet_oof | 4 | 0.9 | 59.10 | 19.35 | 13.74 |
| self | 2 | 0.3 | 58.92 | 23.48 | 21.59 |
| resnet_oof | 2 | 0.5 | 58.85 | 23.16 | 17.13 |
| self | 1 | 0.3 | 58.76 | 23.94 | 21.59 |
| self | 4 | 0.3 | 58.02 | 21.82 | 20.30 |
| resnet_oof | 8 | 0.9 | 57.88 | 14.30 | 10.15 |
| resnet_oof | 4 | 0.5 | 57.74 | 19.67 | 16.24 |
| self | 8 | 0.3 | 57.67 | 23.45 | 21.41 |
| resnet_oof | 8 | 0.5 | 57.26 | 14.16 | 12.43 |
| resnet_oof | 1 | 0.3 | 56.64 | 16.14 | 15.15 |
| resnet_oof | 2 | 0.3 | 55.29 | 17.48 | 15.11 |
| resnet_oof | 8 | 0.3 | 54.99 | 12.36 | 11.37 |
| resnet_oof | 4 | 0.3 | 54.53 | 13.74 | 12.25 |

