# paper14 results: 1D-CNN teacher -> logistic-regression student, binary N vs S/V (DS2)

Teacher = tiny matched-filter 1D-CNN (Farag 2023; paper3 p1_best, 1,267 params; runs trained in paper12), 10-seed ensemble. Student = logistic regression on paper13 features. Every choice by DS1 out-of-fold PR-AUC (patient-grouped 5-fold CV, leakage-free teacher banks); threshold = max OOF arrhythmia F1; DS2 used once per frozen row.

## DS2

| row | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | agree w/ teacher | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Teacher: 1D-CNN 3-class collapsed (1 - P(N)) | 85.33 | 57.75 | 99.35 | 73.04 | 99.96 | 95.63 | 99.22 | 96.47 | 80.06 |  | 1,267 |
| Teacher: 1D-CNN 2-class twin | 79.56 | 45.14 | 99.83 | 62.16 | 99.99 | 94.37 | 99.09 | 96.62 | 74.24 |  | 1,267 |
| LR-hard (alpha 0) [rr_morph_tmpl, lam 0.0001, bal 1] | 87.17 | 66.51 | 90.36 | 76.62 | 99.19 | 95.84 | 98.81 | 92.41 | 80.19 | 97.1 | 30 |
| LR-KD [rr_morph_tmpl, lam 0.0001, bal 1, cnn3_oof, T 2, alpha 1] | 88.18 | 67.89 | 92.94 | 78.46 | 99.41 | 96.18 | 97.67 | 90.58 | 80.94 | 97.9 | 30 |
| Linear regression on teacher logit [rr_morph_tmpl, lam 0.01, bal 1, cnn3_oof] | 85.57 | 59.09 | 97.23 | 73.51 | 99.81 | 95.63 | 97.67 | 91.71 | 79.60 | 98.4 | 30 |

## Paired record bootstrap on DS2 (A - B, points; 95 % CI)

- **kd_minus_hard**: macro_f1 +1.02 [-2.75, +5.08], P(>0) 0.71; roc_auc -1.14 [-3.01, -0.09], P(>0) 0.01; pr_auc -1.84 [-7.77, +3.86], P(>0) 0.26
- **hard_minus_teacher**: macro_f1 +1.84 [-3.69, +10.59], P(>0) 0.67; roc_auc -0.41 [-1.11, +0.05], P(>0) 0.04; pr_auc -4.06 [-10.59, -0.01], P(>0) 0.03
- **kd_minus_teacher**: macro_f1 +2.85 [-1.32, +8.98], P(>0) 0.89; roc_auc -1.55 [-3.52, -0.25], P(>0) 0.01; pr_auc -5.89 [-12.68, -0.29], P(>0) 0.02
- **lin_logit_minus_teacher**: macro_f1 +0.23 [-3.23, +4.82], P(>0) 0.60; roc_auc -1.55 [-3.98, -0.08], P(>0) 0.01; pr_auc -4.76 [-11.23, +0.59], P(>0) 0.05

## Best KD cell per teacher bank (DS2, descriptive)

| row | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | agree w/ teacher | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn3_oof [rr_morph_tmpl, lam 0.0001, bal 1, cnn3_oof, T 2, alpha 1] | 88.18 | 67.89 | 92.94 | 78.46 | 99.41 | 96.18 | 97.67 | 90.58 | 80.94 | 97.9 | 30 |
| cnn3_insample [rr_morph_tmpl, lam 0.001, bal 0, cnn3_insample, T 4, alpha 1] | 93.62 | 93.50 | 84.22 | 88.62 | 98.00 | 97.54 | 98.97 | 93.82 | 78.94 | 94.4 | 30 |
| cnnbin_insample [rr_morph_tmpl, lam 0.001, bal 0, cnnbin_insample, T 4, alpha 1] | 92.91 | 93.34 | 82.13 | 87.38 | 97.68 | 97.23 | 98.73 | 92.53 | 79.07 | 94.0 | 30 |

## Per feature set: hard vs KD vs logit regression (DS2, descriptive)

| row | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | agree w/ teacher | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rr / LR-hard (alpha 0) [rr, lam 0.001, bal 1] | 84.23 | 92.05 | 59.88 | 72.56 | 92.95 | 92.86 | 96.42 | 83.04 | 73.95 | 89.7 | 9 |
| rr / LR-KD [rr, lam 0.0001, bal 0, cnn3_oof, T 2, alpha 1] | 85.47 | 91.72 | 62.88 | 74.61 | 93.81 | 93.60 | 96.34 | 82.14 | 77.17 | 90.4 | 9 |
| rr / Linear regression on teacher logit [rr, lam 0.01, bal 0, cnn3_oof] | 86.74 | 89.40 | 67.08 | 76.65 | 94.99 | 94.41 | 96.15 | 78.49 | 74.28 | 91.3 | 9 |
| rr_morph / LR-hard (alpha 0) [rr_morph, lam 0.0001, bal 1] | 91.86 | 86.83 | 84.06 | 85.42 | 98.12 | 96.96 | 98.58 | 90.70 | 76.50 | 94.9 | 25 |
| rr_morph / LR-KD [rr_morph, lam 0.0001, bal 1, cnn3_oof, T 2, alpha 1] | 87.48 | 65.60 | 93.60 | 77.14 | 99.49 | 96.01 | 97.61 | 90.14 | 79.87 | 98.0 | 25 |
| rr_morph / Linear regression on teacher logit [rr_morph, lam 0.0001, bal 1, cnn3_oof] | 84.69 | 57.41 | 96.13 | 71.89 | 99.74 | 95.40 | 97.37 | 90.05 | 78.05 | 98.3 | 25 |
| rr_morph_tmpl / LR-hard (alpha 0) [rr_morph_tmpl, lam 0.0001, bal 1] | 87.17 | 66.51 | 90.36 | 76.62 | 99.19 | 95.84 | 98.81 | 92.41 | 80.19 | 97.1 | 30 |
| rr_morph_tmpl / LR-KD [rr_morph_tmpl, lam 0.0001, bal 1, cnn3_oof, T 2, alpha 1] | 88.18 | 67.89 | 92.94 | 78.46 | 99.41 | 96.18 | 97.67 | 90.58 | 80.94 | 97.9 | 30 |
| rr_morph_tmpl / Linear regression on teacher logit [rr_morph_tmpl, lam 0.01, bal 1, cnn3_oof] | 85.57 | 59.09 | 97.23 | 73.51 | 99.81 | 95.63 | 97.67 | 91.71 | 79.60 | 98.4 | 30 |
| rr_raw / LR-hard (alpha 0) [rr_raw, lam 0.1, bal 1] | 88.64 | 90.33 | 71.65 | 79.91 | 95.91 | 95.34 | 98.05 | 86.43 | 54.49 | 92.5 | 73 |
| rr_raw / LR-KD [rr_raw, lam 0.0001, bal 1, cnn3_oof, T 1, alpha 1] | 83.57 | 73.37 | 68.10 | 70.64 | 96.07 | 93.74 | 96.53 | 76.56 | 68.46 | 94.5 | 73 |
| rr_raw / Linear regression on teacher logit [rr_raw, lam 0.01, bal 1, cnn3_oof] | 86.06 | 87.21 | 66.45 | 75.43 | 94.97 | 94.17 | 96.33 | 64.51 | 64.04 | 92.4 | 73 |
| all / LR-hard (alpha 0) [all, lam 0.1, bal 1] | 93.33 | 89.28 | 86.85 | 88.05 | 98.45 | 97.51 | 98.89 | 93.40 | 62.06 | 94.9 | 94 |
| all / LR-KD [all, lam 0.0001, bal 1, cnn3_oof, T 4, alpha 1] | 86.11 | 64.22 | 89.18 | 74.67 | 99.11 | 95.53 | 98.01 | 89.05 | 75.49 | 97.9 | 94 |
| all / Linear regression on teacher logit [all, lam 0.0001, bal 1, cnn3_oof] | 86.23 | 64.53 | 89.23 | 74.90 | 99.11 | 95.56 | 97.85 | 88.81 | 75.80 | 97.9 | 94 |

## Largest standardised coefficients, LR-hard (alpha 0) (positive = towards arrhythmia)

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

## Largest standardised coefficients, LR-KD (positive = towards arrhythmia)

- std: -7.634
- energy: +6.640
- post/glob: -4.796
- pre-post: -3.383
- post/loc: +3.194
- pre/glob: +2.468
- log pre/loc: -1.224
- pre/loc: -1.214
- max: -1.166
- tmpl corr QRS: -0.662
- tmpl corr: +0.613
- T mean: +0.526

## Largest standardised coefficients, Linear regression on teacher logit (positive = towards arrhythmia)

- energy: +3.892
- std: -3.170
- log pre/loc: -2.095
- post/glob: -1.901
- post/loc: +1.515
- max: -1.499
- QRS |area|: -1.466
- pre/loc: +1.298
- pre/post: -0.762
- pre-post: -0.700
- T mean: +0.570
- ptp: -0.455

## Top-15 grid cells by OOF PR-AUC

| cell | OOF PR-AUC | OOF ROC-AUC |
|---|---|---|
| logreg|rr_morph_tmpl|lam0.0001|bal1|cnn3_oof|a1|T2 | 80.94 | 95.38 |
| logreg|rr_morph_tmpl|lam0.0001|bal1|cnn3_oof|a0.5|T2 | 80.83 | 96.13 |
| logreg|rr_morph_tmpl|lam0.0001|bal1|cnn3_oof|a0.9|T2 | 80.70 | 95.53 |
| logreg|rr_morph_tmpl|lam0.0001|bal1|cnn3_oof|a0.5|T4 | 80.62 | 95.77 |
| logreg|rr_morph_tmpl|lam0.001|bal1|cnn3_oof|a1|T4 | 80.58 | 94.65 |
| logreg|rr_morph_tmpl|lam0.0001|bal1|cnn3_oof|a1|T4 | 80.56 | 95.51 |
| logreg|rr_morph_tmpl|lam0.001|bal1|cnn3_oof|a0.9|T4 | 80.54 | 94.68 |
| logreg|rr_morph_tmpl|lam0.0001|bal1|cnn3_oof|a0.9|T4 | 80.52 | 95.55 |
| logreg|rr_morph_tmpl|lam0.0001|bal1|cnn3_oof|a0.5|T1 | 80.50 | 96.50 |
| logreg|rr_morph_tmpl|lam0.001|bal1|cnn3_oof|a1|T2 | 80.25 | 93.94 |
| logreg|rr_morph_tmpl|lam0.0001|bal1 | 80.19 | 96.11 |
| logreg|rr_morph_tmpl|lam0.001|bal1|cnn3_oof|a0.9|T2 | 80.17 | 94.13 |
| logreg|rr_morph_tmpl|lam0.001|bal1|cnn3_oof|a0.5|T4 | 80.12 | 94.84 |
| logreg|rr_morph_tmpl|lam0.001|bal1|cnn3_oof|a0.5|T2 | 80.10 | 95.07 |
| logreg|rr_morph|lam0.0001|bal1|cnn3_oof|a1|T2 | 79.87 | 95.14 |
