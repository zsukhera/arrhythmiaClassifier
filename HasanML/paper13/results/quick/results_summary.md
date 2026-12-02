# paper13 results: linear models, binary Normal vs Arrhythmia (S or V), DS2

Same beats / folds / labels as paper12 (3-class beat set, label `y_bin_aami`). Every choice (feature set, lambda, class balance) by DS1 out-of-fold PR-AUC (patient-grouped 5-fold CV); threshold = max OOF arrhythmia F1; DS2 used once per frozen model. Linear models are deterministic (no seeds).

## Frozen models (DS2)

| model | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | params |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg [rr_morph, lam 0.0001, bal True] | 91.86 | 86.83 | 84.06 | 85.42 | 98.12 | 96.96 | 98.58 | 90.70 | 76.50 | 25 |
| ridge [rr, lam 0.0001, bal False] | 86.40 | 89.64 | 66.10 | 76.09 | 94.75 | 94.22 | 96.15 | 78.59 | 70.53 | 9 |

Reference (paper12, DS2, same beats, threshold on DS1 OOF): tiny CNN S0-bin macro-F1 83.46 / ROC-AUC 98.08; S0 3-class collapsed 85.69 / 99.07; KD 3-class collapsed 91.26 / 98.97.

## Best cell per feature set (DS2; descriptive, each frozen by OOF within its set)

| model | macro-F1 | Se arr | PPV arr | F1 arr | Spe | acc | ROC-AUC | PR-AUC | OOF PR-AUC | params |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg|rr [lam 0.0001, bal True] | 84.14 | 92.07 | 59.68 | 72.42 | 92.89 | 92.81 | 96.43 | 83.15 | 73.34 | 9 |
| logreg|rr_morph [lam 0.0001, bal True] | 91.86 | 86.83 | 84.06 | 85.42 | 98.12 | 96.96 | 98.58 | 90.70 | 76.50 | 25 |
| ridge|rr [lam 0.0001, bal False] | 86.40 | 89.64 | 66.10 | 76.09 | 94.75 | 94.22 | 96.15 | 78.59 | 70.53 | 9 |
| ridge|rr_morph [lam 0.0001, bal False] | 84.93 | 61.29 | 88.67 | 72.48 | 99.11 | 95.23 | 98.32 | 88.68 | 68.72 | 25 |

## Largest standardised coefficients, logreg (positive = towards arrhythmia)

- std: -5.487
- energy: +5.067
- log pre/loc: -3.031
- post/glob: -2.529
- pre/loc: +2.240
- post/loc: +2.089
- QRS |area|: -1.351
- pre/glob: -1.145
- min: -0.835
- pre-post: -0.746
- irregularity: +0.691
- max: -0.656

## Largest standardised coefficients, ridge (positive = towards arrhythmia)

- pre/loc: +0.786
- pre/glob: -0.709
- log pre/loc: -0.635
- pre-post: +0.385
- post/glob: +0.365
- irregularity: +0.096
- pre/post: -0.082
- post/loc: -0.006
