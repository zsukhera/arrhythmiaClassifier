# paper14 results: 1D-CNN teacher -> logistic-regression student, binary N vs S/V (DS2)

Teacher = tiny matched-filter 1D-CNN (Farag 2023; paper3 p1_best, 1,267 params; runs trained in paper12), 10-seed ensemble. Student = logistic regression on paper13 features. Every choice by DS1 out-of-fold PR-AUC (patient-grouped 5-fold CV, leakage-free teacher banks); threshold = max OOF arrhythmia F1; DS2 used once per frozen row.

## DS2

| row | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | agree w/ teacher | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Teacher: 1D-CNN 3-class collapsed (1 - P(N)) | 85.33 | 57.75 | 99.35 | 73.04 | 99.96 | 95.63 | 99.22 | 96.47 | 80.06 |  | 1,267 |
| Teacher: 1D-CNN 2-class twin | 79.56 | 45.14 | 99.83 | 62.16 | 99.99 | 94.37 | 99.09 | 96.62 | 74.24 |  | 1,267 |
| LR-hard (alpha 0) [rr_morph, lam 0.001, bal 1] | 92.29 | 91.58 | 81.52 | 86.26 | 97.63 | 97.01 | 98.69 | 91.18 | 75.98 | 94.2 | 25 |
| LR-KD [rr_morph, lam 0.001, bal 1, cnn3_oof, T 2, alpha 0.9] | 88.38 | 69.67 | 90.87 | 78.87 | 99.20 | 96.17 | 98.03 | 91.44 | 78.42 | 97.6 | 25 |
| Linear regression on teacher logit [rr_morph, lam 0.001, bal 1, cnn3_oof] | 84.84 | 57.69 | 96.37 | 72.17 | 99.75 | 95.44 | 97.44 | 90.29 | 77.97 | 98.3 | 25 |

## Paired record bootstrap on DS2 (A - B, points; 95 % CI)

- **kd_minus_hard**: macro_f1 -3.91 [-15.22, +4.82], P(>0) 0.32; roc_auc -0.66 [-1.47, +0.11], P(>0) 0.08; pr_auc +0.26 [-5.18, +8.68], P(>0) 0.60
- **hard_minus_teacher**: macro_f1 +6.96 [-3.38, +24.47], P(>0) 0.70; roc_auc -0.53 [-0.91, -0.13], P(>0) 0.00; pr_auc -5.29 [-13.44, -1.04], P(>0) 0.00
- **kd_minus_teacher**: macro_f1 +3.05 [-1.97, +10.92], P(>0) 0.92; roc_auc -1.19 [-2.06, -0.16], P(>0) 0.00; pr_auc -5.03 [-9.13, -0.46], P(>0) 0.02
- **lin_logit_minus_teacher**: macro_f1 -0.49 [-3.70, +4.11], P(>0) 0.52; roc_auc -1.79 [-3.38, -0.36], P(>0) 0.00; pr_auc -6.18 [-10.05, -1.01], P(>0) 0.00

## Best KD cell per teacher bank (DS2, descriptive)

| row | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | agree w/ teacher | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn3_oof [rr_morph, lam 0.001, bal 1, cnn3_oof, T 2, alpha 0.9] | 88.38 | 69.67 | 90.87 | 78.87 | 99.20 | 96.17 | 98.03 | 91.44 | 78.42 | 97.6 | 25 |

## Per feature set: hard vs KD vs logit regression (DS2, descriptive)

| row | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | agree w/ teacher | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rr / LR-hard (alpha 0) [rr, lam 0.001, bal 1] | 84.23 | 92.05 | 59.88 | 72.56 | 92.95 | 92.86 | 96.42 | 83.04 | 73.95 | 89.7 | 9 |
| rr / LR-KD [rr, lam 0.001, bal 0, cnn3_oof, T 2, alpha 0.9] | 86.09 | 91.26 | 64.55 | 75.62 | 94.27 | 93.96 | 96.41 | 83.04 | 76.57 | 90.8 | 9 |
| rr / Linear regression on teacher logit [rr, lam 0.001, bal 0, cnn3_oof] | 86.56 | 89.38 | 66.63 | 76.35 | 94.88 | 94.32 | 96.05 | 77.91 | 74.17 | 91.2 | 9 |
| rr_morph / LR-hard (alpha 0) [rr_morph, lam 0.001, bal 1] | 92.29 | 91.58 | 81.52 | 86.26 | 97.63 | 97.01 | 98.69 | 91.18 | 75.98 | 94.2 | 25 |
| rr_morph / LR-KD [rr_morph, lam 0.001, bal 1, cnn3_oof, T 2, alpha 0.9] | 88.38 | 69.67 | 90.87 | 78.87 | 99.20 | 96.17 | 98.03 | 91.44 | 78.42 | 97.6 | 25 |
| rr_morph / Linear regression on teacher logit [rr_morph, lam 0.001, bal 1, cnn3_oof] | 84.84 | 57.69 | 96.37 | 72.17 | 99.75 | 95.44 | 97.44 | 90.29 | 77.97 | 98.3 | 25 |

## Largest standardised coefficients, LR-hard (alpha 0) (positive = towards arrhythmia)

- log pre/loc: -2.604
- energy: +2.447
- std: -2.055
- QRS |area|: -1.767
- post/glob: -1.490
- pre/loc: +1.384
- post/loc: +1.269
- irregularity: +0.694
- pre/glob: -0.685
- max: -0.646
- min: -0.511
- min slope: -0.502

## Largest standardised coefficients, LR-KD (positive = towards arrhythmia)

- energy: +4.030
- std: -3.437
- log pre/loc: -2.059
- post/loc: +1.719
- post/glob: -1.647
- max: -1.189
- pre-post: -1.102
- QRS |area|: -1.049
- pre/loc: +0.835
- T mean: +0.482
- ptp: -0.464
- T min: -0.236

## Largest standardised coefficients, Linear regression on teacher logit (positive = towards arrhythmia)

- std: -7.718
- energy: +6.657
- post/glob: -3.195
- post/loc: +2.207
- log pre/loc: -1.983
- pre-post: -1.394
- max: -1.291
- pre/loc: +1.114
- pre/post: -0.738
- T mean: +0.657
- min: -0.609
- T min: -0.425

## Top-15 grid cells by OOF PR-AUC

| cell | OOF PR-AUC | OOF ROC-AUC |
|---|---|---|
| logreg|rr_morph|lam0.001|bal1|cnn3_oof|a0.9|T2 | 78.42 | 93.79 |
| ridge_logit|rr_morph|lam0.001|bal1|cnn3_oof|a0|T1 | 77.97 | 94.79 |
| logreg|rr|lam0.001|bal0|cnn3_oof|a0.9|T2 | 76.57 | 95.89 |
| logreg|rr_morph|lam0.001|bal1 | 75.98 | 95.55 |
| logreg|rr_morph|lam0.001|bal0|cnn3_oof|a0.9|T2 | 75.81 | 93.03 |
| ridge_logit|rr_morph|lam0.001|bal0|cnn3_oof|a0|T1 | 75.46 | 95.10 |
| logreg|rr|lam0.001|bal1|cnn3_oof|a0.9|T2 | 74.34 | 95.26 |
| ridge_logit|rr|lam0.001|bal0|cnn3_oof|a0|T1 | 74.17 | 95.23 |
| logreg|rr|lam0.001|bal1 | 73.95 | 95.98 |
| ridge_logit|rr|lam0.001|bal1|cnn3_oof|a0|T1 | 72.80 | 94.61 |
| logreg|rr|lam0.001|bal0 | 70.60 | 94.31 |
| logreg|rr_morph|lam0.001|bal0 | 69.00 | 93.06 |
