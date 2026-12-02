# paper13 results: linear models, binary Normal vs Arrhythmia (S or V), DS2

Same beats / folds / labels as paper12 (3-class beat set, label `y_bin_aami`). Every choice (feature set, lambda, class balance) by DS1 out-of-fold PR-AUC (patient-grouped 5-fold CV); threshold = max OOF arrhythmia F1; DS2 used once per frozen model. Linear models are deterministic (no seeds).

## Frozen models (DS2)

| model | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | params |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg [rr_morph_tmpl, lam 0.0001, bal True] | 87.17 | 66.51 | 90.36 | 76.62 | 99.19 | 95.84 | 98.81 | 92.41 | 80.19 | 30 |
| ridge [rr_morph_tmpl, lam 0.001, bal False] | 90.48 | 79.54 | 86.40 | 82.83 | 98.57 | 96.62 | 98.67 | 91.68 | 76.90 | 30 |

Reference (paper12, DS2, same beats, threshold on DS1 OOF): tiny CNN S0-bin macro-F1 83.46 / ROC-AUC 98.08; S0 3-class collapsed 85.69 / 99.07; KD 3-class collapsed 91.26 / 98.97.

## Best cell per feature set (DS2; descriptive, each frozen by OOF within its set)

| model | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | params |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg|rr [lam 0.001, bal True] | 84.23 | 92.05 | 59.88 | 72.56 | 92.95 | 92.86 | 96.42 | 83.04 | 73.95 | 9 |
| logreg|rr_morph [lam 0.0001, bal True] | 91.86 | 86.83 | 84.06 | 85.42 | 98.12 | 96.96 | 98.58 | 90.70 | 76.50 | 25 |
| logreg|rr_morph_tmpl [lam 0.0001, bal True] | 87.17 | 66.51 | 90.36 | 76.62 | 99.19 | 95.84 | 98.81 | 92.41 | 80.19 | 30 |
| logreg|rr_raw [lam 0.1, bal True] | 88.64 | 90.33 | 71.65 | 79.91 | 95.91 | 95.34 | 98.05 | 86.43 | 54.49 | 73 |
| logreg|all [lam 0.1, bal True] | 93.33 | 89.28 | 86.85 | 88.05 | 98.45 | 97.51 | 98.89 | 93.40 | 62.06 | 94 |
| ridge|rr [lam 0.1, bal True] | 86.03 | 90.51 | 64.76 | 75.50 | 94.37 | 93.98 | 96.17 | 78.63 | 72.96 | 9 |
| ridge|rr_morph [lam 0.01, bal False] | 90.99 | 94.03 | 75.97 | 84.04 | 96.60 | 96.34 | 98.53 | 89.87 | 72.57 | 25 |
| ridge|rr_morph_tmpl [lam 0.001, bal False] | 90.48 | 79.54 | 86.40 | 82.83 | 98.57 | 96.62 | 98.67 | 91.68 | 76.90 | 30 |
| ridge|rr_raw [lam 0.1, bal True] | 86.23 | 90.95 | 65.05 | 75.85 | 94.42 | 94.06 | 97.41 | 81.78 | 49.13 | 73 |
| ridge|all [lam 1e-05, bal False] | 90.58 | 74.65 | 93.21 | 82.91 | 99.38 | 96.84 | 98.56 | 92.97 | 70.86 | 94 |

## Largest standardised coefficients, logreg (positive = towards arrhythmia)

- std: -4.808
- energy: +4.503
- log pre/loc: -2.975
- post/glob: -2.811
- pre/loc: +2.179
- tmpl rel RMS diff: -2.168
- post/loc: +2.128
- tmpl rel QRS diff: +1.802
- tmpl corr: -1.774
- QRS |area|: -1.265
- pre/glob: -1.061
- tmpl corr QRS: +0.884

## Largest standardised coefficients, ridge (positive = towards arrhythmia)

- pre/loc: +0.430
- energy: +0.405
- tmpl corr: -0.393
- std: -0.380
- log pre/loc: -0.377
- tmpl rel RMS diff: -0.359
- pre/glob: -0.356
- tmpl rel QRS diff: +0.300
- QRS |area|: -0.289
- tmpl corr QRS: +0.239
- pre-post: +0.126
- post/loc: +0.094
