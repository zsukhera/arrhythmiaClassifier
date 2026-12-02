# paper14: knowledge distillation from the tiny 1D-CNN into logistic regression (binary)

Teacher = the Farag (2023) tiny matched-filter 1D-CNN (paper3 p1_best, 1,267 params), as a
10-seed ensemble whose runs were trained in paper12. Student = logistic regression on paper13's
features. Task = binary Normal vs Arrhythmia (S or V), inter-patient MIT-BIH. Built 2026-11-27
at the user's request: "1DCNN as the teacher and logistic regression as the student".

## Why this experiment, and what to expect

- In paper12 KD failed because every **big** teacher generalised worse to new patients than
  the tiny CNN. Here the teacher is the tiny CNN itself, the best model we have on DS2. The
  student is far smaller still (about 10-100 weights), so the classic KD premise (strong
  teacher, weak student) holds.
- Logistic regression is convex. Soft labels cannot help it "escape" anything; they change
  what it fits: the teacher's probability surface instead of 0/1 labels. Expected effects:
  (a) label smoothing / denoising of ambiguous beats, (b) transfer of the CNN's morphology
  knowledge into weights on hand-made features. Expected risk: the student also copies the
  teacher's mistakes (record 232, threshold bias).
- Prior warning from paper12's binary table: the distilled binary CNN looked better on
  macro-F1 (90.3 vs 83.5) but was **worse on ROC-AUC** (96.7 vs 98.1). The gain came from where
  the threshold fell, not from separating the classes better. So paper14 selects on OOF
  PR-AUC and reports ROC-AUC / PR-AUC next to F1.

## Teacher banks (`src/banks.py`): no leakage

The teacher's arrhythmia probability is p = 1 - P(N) from the 3-class CNN (`cnn3`) or P(arr)
from its 2-class twin (`cnnbin`, `S0bin_aami` in paper12), averaged over seeds. The student
distils the logit z = log(p / (1-p)). The teacher labels a beat differently depending on what
the student is trained for:

| bank | final student (all DS1) | CV student of fold f (trained on folds != f) |
|---|---|---|
| `cnn3_oof` | beat in fold j <- CNN trained without fold j (OOF: the teacher never saw the beat) | beat in fold j <- CNN `pair{j,f}`, trained without folds j and f |
| `cnn3_insample` | CNN trained on all DS1 (classic KD: the teacher saw the beat) | CNN `fold{f}`, trained on exactly the student's folds |
| `cnnbin_insample` | as above, 2-class twin | as above (the twin has no pair runs, hence no OOF bank) |

In every case the held-out fold f influences nothing the CV student f is trained on, so the
OOF numbers used for selection are honest. This is asserted at run time and tested
(`tests/test_p14.py` encodes each fake teacher's training folds in its logits and reads them
back).

## Student and loss (paper13 `src/linear.py`)

    s = w.x + b
    loss = mean_c[ (1-alpha) BCE(y, sigma(s)) + alpha T^2 BCE(sigma(z/T), sigma(s/T)) ] + lam/2 ||w||^2

This is Hinton et al. (2015) KD for one sigmoid output; T^2 keeps the soft-term gradient
scale constant across T. alpha = 0 gives paper13's logistic regression (the hard-label
control), alpha = 1 gives pure distillation. Also included: **linear regression on the teacher
logit** (logit matching, Ba & Caruana 2014). This is the one sensible use of *linear*
regression in KD: regress the teacher's logit instead of 0/1 labels.

## Grid and protocol

- KD cells: 5 feature sets x 3 banks x T {1, 2, 4} x alpha {0.5, 0.9, 1.0} x lam {1e-4, 1e-3, 1e-2}
  x class balance (2) = 810.
- Hard control: 5 x lam (5) x balance (2) = 50. Logit regression: 5 x 3 banks x 3 x 2 = 90.
- Each cell: 5 CV fits (OOF on DS1) + 1 final fit (DS2).
- Selection per family (hard / KD / logit regression) by **OOF PR-AUC**; threshold = max OOF
  arrhythmia F1; DS2 evaluated once.
- Caveat: the KD family has 18x more cells than the hard family, so its *OOF* score is more
  optimistically selected. DS2 is untouched by selection, so DS2 comparisons stay fair.
- Significance: paired bootstrap over the 22 DS2 records (2000 resamples) of KD - hard, and of
  each family - teacher (macro-F1 at each model's own threshold, ROC-AUC, PR-AUC).
- Also reported: **fidelity**, i.e. the fraction of DS2 beats where the student's decision
  matches the teacher's (did KD make the student copy the teacher?); best KD cell per bank;
  hard vs KD per feature set (does KD help weak features such as raw samples more?); and the
  largest coefficients.

## Run

```
cd HasanML/paper14
python -m pytest -q tests        # 4 tests (bank leakage, alpha=0 == paper13, pure KD follows teacher, grid)
python -m src.run --quick
python -m src.run                # -> results/results_summary.md, results/results.json
```
It needs `../paper12/results` (S0 and S0bin_aami logits) and `../paper13`. The box driver is
`HasanML/gpu_p13_14.sh`.

## Results (2026-11-27, full grid, 950 cells, 9.4 min on the box)

DS2 (full tables: `results/results_summary.md`):

| row | params | macro-F1 | ROC-AUC | PR-AUC | agree w/ teacher |
|---|---|---|---|---|---|
| teacher: 1D-CNN 3-class collapsed, 10 seeds | 1,267 | 85.33 | **99.22** | **96.47** | |
| teacher: 1D-CNN 2-class twin | 1,267 | 79.56 | 99.09 | 96.62 | |
| LR-hard [rr_morph_tmpl, lam 1e-4, bal] | 30 | 87.17 | 98.81 | 92.41 | 97.1 |
| **LR-KD (frozen by OOF)** [rr_morph_tmpl, cnn3_oof, T 2, alpha 1] | 30 | 88.18 | 97.67 | 90.58 | 97.9 |
| linear regression on teacher logit [cnn3_oof] | 30 | 85.57 | 97.67 | 91.71 | 98.4 |

Paired record bootstrap, KD - hard: macro-F1 +1.02 [-2.75, +5.08] (n.s.), ROC-AUC
**-1.14 [-3.01, -0.09]** (significantly worse), PR-AUC -1.84 [-7.77, +3.86].

Findings:
- The frozen KD student copies the teacher more (agreement 97.1 -> 97.9 %; pure
  distillation, alpha = 1, was chosen) but **separates the classes worse** than hard-label LR.
  Its small macro-F1 edge is a threshold effect, not significant.
- **Open hint (descriptive, not a valid result):** the best cell of the *in-sample* bank
  (classic KD, `cnn3_insample`, T 4, alpha 1) reaches DS2 93.62 macro-F1 / 98.97 ROC-AUC /
  93.82 PR-AUC, better than hard LR on every metric. It lost the OOF selection (78.9 vs 80.9
  for `cnn3_oof`). Either in-sample soft labels really help, or this is DS2 noise; the
  DS1-OOF criterion cannot tell (same problem as paper12). A fair test would need a selection
  set that resembles DS2, or the in-sample bank fixed in advance and tested alone.
- Per feature set, KD helps a little with the weakest features (rr only: macro-F1 84.2 -> 85.5)
  and hurts with raw samples (rr_raw: ROC-AUC 98.1 -> 96.5).
- Overall: KD did not improve a model on this inter-patient split in any of paper12 / paper14
  under the pre-registered selection rule.
