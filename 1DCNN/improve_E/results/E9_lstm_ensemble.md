# E9: CNN (FZ) + LSTM+RR probability averaging

Weight chosen on DS1 records ['115', '207', '220', '223'] (CNN trained without them: 3 seeds; LSTM heldout models: 5 seeds). **Limitation:** the LSTM used these records for early stopping, so its val probabilities are optimistic.

Chosen w_LSTM = **0.65** (val macro F1).

| w_LSTM | val Acc | F1 | PREC | Se N | Se S | Se V | PPV S | PPV V |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 79.93 | 60.11 | 67.98 | 81.47 | 37.96 | 79.94 | 80.00 | 26.91 |
| 0.1 | 80.06 | 60.20 | 69.03 | 81.59 | 37.23 | 80.53 | 82.93 | 27.11 |
| 0.2 | 80.32 | 60.58 | 69.89 | 81.80 | 37.23 | 81.41 | 85.00 | 27.52 |
| 0.3 | 80.71 | 60.83 | 70.24 | 82.28 | 37.23 | 80.97 | 85.71 | 27.90 |
| 0.4 | 81.68 | 62.12 | 71.33 | 83.26 | 38.69 | 81.70 | 87.60 | 29.18 |
| 0.5 | 83.73 | 63.71 | 72.62 | 85.50 | 38.69 | 82.43 | 88.33 | 32.15 |
| 0.6 | 85.51 | 64.90 | 73.13 | 87.54 | 38.32 | 82.14 | 86.78 | 35.26 |
| 0.65 | 85.86 | 65.01 | 72.87 | 87.97 | 37.96 | 81.99 | 85.25 | 36.08 |
| 0.7 | 85.99 | 64.65 | 71.74 | 88.21 | 37.23 | 81.26 | 81.60 | 36.49 |
| 0.8 | 86.56 | 64.90 | 69.79 | 88.85 | 37.96 | 80.97 | 74.29 | 37.90 |
| 0.9 | 86.90 | 64.23 | 66.46 | 89.42 | 37.96 | 78.92 | 63.41 | 38.86 |
| 1.0 | 87.65 | 64.43 | 65.74 | 90.41 | 37.96 | 77.31 | 59.43 | 40.71 |

## DS2 (test only)

| model | Acc | F1 | PREC | Se N | Se S | Se V | PPV S | PPV V |
|---|---|---|---|---|---|---|---|---|
| full: FZ(all DS1) + LSTM refit, CNN only, mean of seed pairs | 97.60 | 90.07 | 88.87 | 98.47 | 80.68 | 95.27 | 74.33 | 93.29 |
| full: FZ(all DS1) + LSTM refit, CNN only, ensemble | 98.01 | 91.64 | 90.96 | 98.82 | 82.47 | 95.78 | 78.99 | 94.81 |
| full: FZ(all DS1) + LSTM refit, LSTM only, mean of seed pairs | 88.30 | 68.13 | 62.09 | 89.20 | 66.91 | 88.18 | 36.61 | 51.19 |
| full: FZ(all DS1) + LSTM refit, LSTM only, ensemble | 92.86 | 78.21 | 72.75 | 93.70 | 73.71 | 92.30 | 60.55 | 59.07 |
| full: FZ(all DS1) + LSTM refit, w=0.65, mean of seed pairs | 91.70 | 74.47 | 69.17 | 92.73 | 70.95 | 89.28 | 47.55 | 61.33 |
| full: FZ(all DS1) + LSTM refit, w=0.65, ensemble | 96.82 | 87.67 | 85.85 | 97.82 | 76.70 | 94.60 | 74.12 | 84.62 |
| held-out pair: FZ lstmho + LSTM heldout, CNN only, mean of seed pairs | 97.50 | 89.89 | 88.67 | 98.42 | 83.47 | 92.84 | 69.58 | 97.52 |
| held-out pair: FZ lstmho + LSTM heldout, CNN only, ensemble | 97.57 | 90.17 | 89.02 | 98.48 | 84.10 | 92.74 | 70.36 | 97.81 |
| held-out pair: FZ lstmho + LSTM heldout, LSTM only, mean of seed pairs | 93.18 | 73.59 | 70.62 | 95.24 | 48.01 | 90.58 | 44.26 | 69.89 |
| held-out pair: FZ lstmho + LSTM heldout, LSTM only, ensemble | 94.43 | 77.37 | 74.78 | 96.20 | 52.42 | 94.07 | 53.62 | 72.51 |
| held-out pair: FZ lstmho + LSTM heldout, w=0.65, mean of seed pairs | 95.14 | 79.98 | 78.42 | 96.93 | 56.54 | 92.47 | 57.04 | 80.16 |
| held-out pair: FZ lstmho + LSTM heldout, w=0.65, ensemble | 97.09 | 87.04 | 86.80 | 98.43 | 68.75 | 94.82 | 71.36 | 90.41 |
