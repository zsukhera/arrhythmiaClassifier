# paper13: linear models for binary Normal vs Arrhythmia (inter-patient MIT-BIH)

Logistic regression and linear (ridge) regression on hand-made beat features, trained with
**hard labels only**. It is the linear baseline and the shared code base for paper14
(knowledge distillation from the 1D-CNN into logistic regression). Built 2026-11-27.

## Why this exists (decision trail)

1. paper12 (2026-11-25/26) tried to improve the Farag tiny CNN (paper3 p1_best, 1,267 params,
   DS2 3-class macro-F1 89.7) by distilling from bigger teachers: a 1D ResNet and wide
   Farag-style CNNs of 22k / 98k / 429k params. **No teacher helped** (best KD student 87.3,
   not significant; cnn_s and cnn_l significantly worse). Self-distillation from the CNN's own
   10-seed ensemble also hurt (85.9).
2. Per-record DS2 analysis (2026-11-27) showed why the big models lose: they are not worse at
   finding S/V beats; they raise many more **false alarms on the normal beats of unseen
   patients**, mostly patients with irregular rhythm (219, 222: AF/flutter), plus record 232
   (most DS2 S beats are there, read as V by the big models). The bottleneck is patient
   variety (22 training patients), not model capacity: small, constrained models generalise
   better on this split.
3. That points to models that cannot memorise patients. De Chazal et al. 2004, the paper the
   DS1/DS2 split comes from, used **linear discriminants on RR + morphology features** and was
   competitive on the inter-patient split. paper13 tests how far a linear model gets here,
   with features that encode patient-relative information.

## Data (nothing rebuilt)

Everything is read from `../paper12/results` so the beats, labels and folds are identical to
paper3/paper12 and the numbers are directly comparable:

- `beat_index_full.csv`: the 3-class (N, S, V) beat set of the 44 non-paced MIT-BIH
  records, DS1 (22 records, training) / DS2 (22 records, test) of de Chazal 2004.
  `fold` = paper12's patient-grouped 5-fold CV over DS1 (every fold has S and V beats).
- `cache/student.npz`: the Farag inputs, i.e. a 64-sample beat segment (128 Hz, R peak at
  index 32, mean subtracted) and 4 RR features (pre/post RR over causal 80- and 400-beat
  means).
- Label `y_bin_aami`: 0 = N, 1 = S or V. F and Q beats are not in the 3-class beat set.
  `y_bin_raw` (symbol != 'N') is available through `task.label`.

## Features (`src/features.py`)

| block | n | content | why |
|---|---|---|---|
| rr | 8 | Farag's 4 RR ratios, pre/post, pre-post, **irregularity** (causal rolling std of pre/local over the last 8 beats of the record), log pre/local | prematurity is the main S cue; irregularity separates AF (irregular but normal beats) from isolated premature beats, which is exactly where the big CNNs raised false alarms |
| morph | 16 | R amplitude, max/min/ptp and their positions, energy, QRS width at 50 % of R, QRS area, P/T region means, T max/min, max/min slope, std | classic V cues (wide, large, inverted QRS) |
| tmpl | 5 | correlation, QRS correlation, relative RMS / R / QRS difference to the patient's **own running template** (causal EMA of the previous beats of the same record, weight 0.05) | per-patient normalisation: "is this beat different from this patient's usual beat", which needs no labels and transfers across patients |
| raw | 64 | the segment itself | contrast: a linear model on raw samples is a single fixed template |

Sets compared: `rr`, `rr_morph`, `rr_morph_tmpl`, `rr_raw`, `all`. Everything is causal
except post_RR (one beat of latency, the same trade-off as Farag Sec 3). Features are
standardised on the training rows of each fit.

## Models (`src/linear.py`)

- **Logistic regression**: L2 penalty `lam` on standardised features (bias not penalised),
  optional class-balanced sample weights, solved by L-BFGS. It is convex, so it is
  deterministic (no seeds, no early stopping). The same solver has a KD term for paper14
  (alpha = 0 here).
- **Ridge regression** ("linear regression as a classifier"): weighted least squares on +-1
  targets, closed form; the raw score is thresholded. Included because paper1 is a
  ridge-regression method and the user asked about linear regression; least squares is not a
  natural classifier, and logistic regression is expected to beat it.

## Protocol

- Grid: feature set (5) x model (2) x lam {1e-5 ... 1e-1} (5) x class balance (2) = 100 cells.
- Each cell: 5 patient-grouped CV fits on DS1, giving out-of-fold (OOF) scores, plus 1 fit on
  all DS1, scored on DS2.
- **Selection**: per model, the cell with the best **OOF PR-AUC**. It is threshold-free and
  sensitive to the minority class; paper12 showed thresholds can make F1 comparisons
  misleading.
- **Threshold**: maximises OOF arrhythmia F1 (paper12's rule), then applied unchanged to DS2.
- DS2 is evaluated once per frozen cell. The "per feature set" table is descriptive only.
- Reported: macro-F1 (N and arrhythmia), Se/PPV/F1 for arrhythmia, specificity, accuracy,
  ROC-AUC, PR-AUC, parameter count (features + 1), and the largest standardised coefficients
  (interpretability).

## Run

```
cd HasanML/paper13
python -m pytest -q tests          # 8 tests (gradient, sklearn match, soft-label identity, causality, no CV leakage)
python -m src.run --quick          # smoke test
python -m src.run                  # full grid -> results/results_summary.md, results/results.json
```
On the GPU box: `bash HasanML/gpu_p13_14.sh` (paper13 then paper14, logs in
`gpu_logs/p13_14/`). The venv is `HasanML/.venv-p12` (numpy, scipy, scikit-learn, pyyaml).
No GPU is needed: about 600 L-BFGS fits run in parallel processes, one BLAS thread each.

## Results (2026-11-27, full grid, 100 cells, 26 s on the box)

DS2, frozen by OOF PR-AUC (full table: `results/results_summary.md`):

| model | params | macro-F1 | Se arr | PPV arr | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| logistic regression [rr_morph_tmpl, lam 1e-4, balanced] | 30 | 87.17 | 66.51 | 90.36 | 98.81 | 92.41 |
| ridge regression [rr_morph_tmpl, lam 1e-3] | 30 | 90.48 | 79.54 | 86.40 | 98.67 | 91.68 |
| ref: tiny CNN 2-class twin (paper12) | 1,267 | 83.46 | | | 98.08 | |
| ref: tiny CNN 3-class collapsed (paper12) | 1,267 | 85.69 | | | 99.07 | |

Findings:
- A 30-weight logistic regression is close to the 1,267-param CNN at ranking beats (ROC-AUC
  98.8 vs 98.1 / 99.1). Patient-relative features (RR ratios, irregularity, running template)
  carry most of the signal on this split.
- macro-F1 is dominated by how well the OOF threshold transfers to DS2 (Se 67 % here). Ridge
  ranks worse but gets a better F1 because its threshold landed better. Compare models on
  ROC-AUC / PR-AUC first.
- The `all` set (with raw samples) has the best DS2 numbers (93.3 macro-F1, 98.9 ROC-AUC) but
  the worst OOF PR-AUC (62), so it was correctly not selected. DS1 OOF and DS2 disagree again
  (as in paper12).
- Coefficients: `std` (-4.8) and `energy` (+4.5) are collinear and partly cancel, so don't
  read them one by one. The prematurity (pre/loc) and template-difference terms have the
  expected signs.
