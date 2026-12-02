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
| Teacher default_cnn_m_weighted_ce (fp32, 5-seed ensemble) | 78.86 | 71.69 | 47.93 | 91.96 | 73.59 | 94.39 | 98307 |  |
| Teacher ResNet+LSTM ensemble (w = 0.8, arithmetic) | 80.25 | 71.53 | 49.89 | 92.49 | 77.32 | 95.00 |  |  |
| KD student, source resnet_insample (T=2, alpha=0.7, fp32) | 87.32 ± 1.69 | 80.91 ± 7.77 | 67.19 ± 4.65 | 92.00 ± 0.82 | 89.07 ± 3.01 | 96.87 ± 0.31 | 1,267 |  |
| KD student, source resnet_oof (T=2, alpha=0.9, fp32) | 72.77 ± 4.33 | 28.60 ± 14.13 | 37.03 ± 8.75 | 88.71 ± 1.17 | 89.19 ± 2.68 | 94.92 ± 0.50 | 1,267 |  |
| KD student, source self (T=1, alpha=0.9, fp32) | 85.91 ± 3.94 | 61.36 ± 15.34 | 64.82 ± 5.71 | 96.35 ± 0.42 | 97.20 ± 0.21 | 97.14 ± 0.50 | 1,267 |  |
| KD final + logit offsets (fp32; offsets [0.0, 1.05, -0.5]) | 85.47 ± 0.95 | 89.64 ± 1.99 | 54.41 ± 3.58 | 88.38 ± 0.92 | 93.42 ± 1.45 | 96.02 ± 0.41 | 1,267 |  |
| S0 + logit offsets (fp32; [0.0, 0.8, -2.8]) | 84.79 ± 1.25 | 87.37 ± 1.84 | 54.88 ± 3.67 | 80.57 ± 2.39 | 98.96 ± 0.23 | 96.17 ± 0.40 | 1,267 |  |

## Is KD better than S0? (paired bootstrap over the 22 DS2 records, 1000 resamples)

- Frozen KD cell: source **resnet_insample**, T = 2, alpha = 0.7 (best DS1-OOF macro-F1 of the grid, seeds [0, 1, 2]).
- Mean over seeds of (KD_i - S0_i): -2.38 points, 95 % CI [-4.76, +0.72], P(diff > 0) = 0.05.
- 10-seed ensembles (KD ens - S0 ens): -2.19, 95 % CI [-4.18, +0.05].
- Verdict: **no significant gain** at 95 % (the CI over patients includes 0).

## DS1 out-of-fold (patient-wise CV; the numbers every choice was made on)

| row | macro-F1 (N,S,V) | Se_S | PPV_S | Se_V | PPV_V | plain acc | params | INT8 size |
|---|---|---|---|---|---|---|---|---|
| S0 (OOF, 10 seeds) | 57.32 ± 2.36 | 21.76 ± 3.82 | 18.98 ± 3.17 | 88.42 ± 1.19 | 43.58 ± 4.96 | 87.95 ± 1.80 | 1,267 |  |
| Teacher default_cnn_m_weighted_ce (per-seed mean) | 67.88 ± 1.77 | 52.20 ± 5.77 | 27.21 ± 5.87 | 86.20 ± 1.42 | 62.03 ± 6.63 | 92.32 ± 1.17 |  |  |
| Teacher default_cnn_m_weighted_ce (seed ensemble) | 67.65 | 51.38 | 27.84 | 87.33 | 59.38 | 92.20 |  |  |
| paper7 LSTM (its own CV OOF) | 58.97 | 51.38 | 8.39 | 87.06 | 60.00 | 84.45 |  |  |
| Teacher ResNet+LSTM | 67.81 | 51.91 | 27.30 | 88.09 | 60.15 | 92.25 |  |  |
| KD frozen cell (OOF, seeds [0, 1, 2]) | 63.79 ± 1.85 | 22.18 ± 3.05 | 20.49 ± 2.44 | 83.80 ± 0.62 | 65.59 ± 6.20 | 93.18 ± 0.82 | 1,267 |  |
| KD frozen cell + offsets (OOF; offsets fitted on these beats) | 66.50 ± 1.35 | 46.54 ± 5.53 | 20.85 ± 1.88 | 72.11 ± 2.12 | 76.00 ± 8.50 | 93.27 ± 0.56 | 1,267 |  |

## Teacher gate (OOF macro-F1 must beat S0 by >= 1.0 point; Se_S and PPV_S not both lower)

- TEACHER GATE default_cnn_m_weighted_ce: OOF macro-F1 67.88 vs S0 57.32 (delta +10.57, need >= 1.0) -> PASS
- TEACHER GATE ResNet+LSTM (w=0.8, arithmetic): OOF macro-F1 67.81 vs S0 57.32 -> PASS

- default_cnn_m_weighted_ce: T_cal 1.337; OOF ECE 0.0162 -> 0.0167, NLL 0.2660 -> 0.2527; E* 12 (fold best epochs [12, 32, 2, 56, 24, 13, 21, 2, 31, 18, 16, 20, 2, 31, 10, 5, 16, 2, 3, 19, 12, 2, 3, 3, 9])

## KD grid (student CV over DS1, OOF macro-F1 N,S,V, mean of seeds [0, 1, 2]); S0 on the same seeds: 57.62

| source | T | alpha | OOF macro-F1 | OOF Se_S | OOF PPV_S |
|---|---|---|---|---|---|
| resnet_insample | 2 | 0.7 | 63.79 | 22.18 | 20.49 |
| resnet_insample | 2 | 0.5 | 63.59 | 24.58 | 21.85 |
| resnet_insample | 2 | 0.9 | 63.59 | 20.76 | 18.52 |
| resnet_insample | 1 | 0.9 | 63.46 | 23.59 | 19.98 |
| resnet_insample | 4 | 0.7 | 63.03 | 20.06 | 17.37 |
| self | 1 | 0.9 | 62.82 | 28.25 | 22.76 |
| resnet_insample | 4 | 0.9 | 62.72 | 19.63 | 17.18 |
| resnet_insample | 8 | 0.9 | 62.66 | 20.02 | 17.45 |
| resnet_oof | 2 | 0.9 | 62.61 | 34.53 | 17.89 |
| resnet_oof | 1 | 0.9 | 62.49 | 36.23 | 19.39 |
| self | 4 | 0.9 | 62.12 | 31.04 | 23.28 |
| resnet_insample | 1 | 0.7 | 62.10 | 21.19 | 19.42 |
| resnet_insample | 4 | 0.3 | 61.82 | 20.55 | 18.34 |
| self | 1 | 0.7 | 61.72 | 28.99 | 23.87 |
| resnet_insample | 8 | 0.3 | 61.65 | 20.30 | 19.46 |
| self | 8 | 0.9 | 61.55 | 32.10 | 24.44 |
| resnet_insample | 4 | 0.5 | 61.43 | 19.49 | 17.59 |
| resnet_oof | 2 | 0.7 | 61.40 | 26.84 | 16.62 |
| resnet_insample | 8 | 0.7 | 61.28 | 18.26 | 16.59 |
| resnet_insample | 1 | 0.5 | 61.24 | 20.73 | 18.43 |
| self | 2 | 0.7 | 61.21 | 29.20 | 24.01 |
| self | 2 | 0.9 | 61.21 | 29.20 | 22.90 |
| resnet_insample | 2 | 0.3 | 61.20 | 21.82 | 18.97 |
| self | 4 | 0.7 | 60.64 | 28.18 | 22.01 |
| self | 8 | 0.7 | 60.63 | 27.51 | 22.71 |
| resnet_insample | 8 | 0.5 | 60.50 | 16.24 | 14.16 |
| self | 2 | 0.5 | 60.39 | 24.79 | 21.22 |
| resnet_insample | 1 | 0.3 | 60.36 | 21.29 | 20.24 |
| resnet_oof | 4 | 0.7 | 60.04 | 21.33 | 14.75 |
| self | 4 | 0.5 | 59.90 | 26.06 | 21.68 |
| self | 1 | 0.5 | 59.70 | 23.73 | 21.02 |
| resnet_oof | 1 | 0.7 | 59.63 | 23.83 | 15.43 |
| self | 8 | 0.5 | 59.57 | 25.53 | 22.08 |
| resnet_oof | 4 | 0.9 | 59.47 | 22.88 | 14.61 |
| resnet_oof | 8 | 0.7 | 59.23 | 20.16 | 13.58 |
| resnet_oof | 2 | 0.5 | 58.99 | 20.94 | 14.86 |
| self | 2 | 0.3 | 58.92 | 23.48 | 21.59 |
| resnet_oof | 8 | 0.9 | 58.83 | 20.87 | 13.42 |
| self | 1 | 0.3 | 58.76 | 23.94 | 21.59 |
| resnet_oof | 4 | 0.5 | 58.47 | 20.23 | 14.51 |
| self | 4 | 0.3 | 58.02 | 21.82 | 20.30 |
| resnet_oof | 2 | 0.3 | 57.88 | 16.84 | 13.68 |
| self | 8 | 0.3 | 57.67 | 23.45 | 21.41 |
| resnet_oof | 8 | 0.5 | 57.56 | 16.03 | 11.96 |
| resnet_oof | 1 | 0.5 | 57.42 | 19.24 | 14.21 |
| resnet_oof | 8 | 0.3 | 57.18 | 14.83 | 12.54 |
| resnet_oof | 4 | 0.3 | 56.77 | 16.98 | 14.04 |
| resnet_oof | 1 | 0.3 | 55.73 | 17.06 | 13.78 |

