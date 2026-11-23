# kanformer2: KAN-Former retrained on all of DS1, with settings chosen by patient-grouped CV

Agent: kanformer2, 2026-11-19/20.
- Box: RTX 4000 Ada, `$ROOT/.venv-torch`. `P4=$ROOT/HasanML/paper4`; `PY=$ROOT/.venv-torch/bin/python`; commands run from `$P4`.
- DS2 was used only for the final evaluation of refit models. Every choice was made on DS1 grouped-CV OOF: the variant, the epoch count E* and the temperature.
- No distillation and no student training were done.

## TL;DR

1. **Training on all of DS1 does not fix S for the KAN-Former.**
   - Primary model (chosen on CV), DS2 3-class:
     - 3-seed mean: acc 94.94, macro F1 68.3, Se N/S/V 98.2 / **17.1** / 94.2, PPV_S 45.2.
     - Ensemble: acc 95.33, F1 67.6, **Se_S 13.2**, PPV_S 43.3, Se_V 95.2.
   - Old Fix B teacher ensemble: acc 94.58, F1 70.0, Se_S 25.0, PPV_S 34.6.
   - The faithful 1D-CNN reaches Se_S 80.7, and Farag Model 6 reaches 81.6.
2. **Why: record 232 (1,382 of DS2's 1,837 S beats).**
   - The new ensemble detects only 55 of record 232's S beats. It calls 709 V and 618 N.
   - Excluding record 232, its Se_S is 41%. The old Fix B ensemble gets 72% excluding 232 and 10% on 232.
   - The model fits DS1 S almost perfectly (train-fit Se_S 88%, acc 99.5), so it memorises patient morphology. That does not transfer to 232's long runs of APCs in sinus bradycardia.
   - DS1 has no comparable record, so grouped CV cannot select for it either.
3. **Grouped CV on DS1 is itself hard for S.** OOF Se_S is 26–62% for every variant, and fold 2 (207/114/112/106/115) has Se_S ≈ 0. The DS1 CV ranking is clear, though:
   - **(a)** The per-window z-score is already in the pipeline (`preprocess.normalisation: zscore`). Removing it costs 3–4 pp OOF F1 (69.7 → 65.4 KAN; 69.2 → 66.2 MLP). Keep it.
   - **(b)** Plain CE on the natural distribution beats balanced sampler + focal on F1 (69.4 vs 65.8 KAN; 69.1 vs 67.5 MLP, 3 seeds each). Focal/sampler raises Se_S (57 vs 43) but halves PPV_S, and on DS2 it is worse everywhere (Se_S 22, PPV_S 13–20).
   - **(c)** **Dropping the context window is the largest gain** (+5 pp OOF F1: 64.6 → 69.7). It also makes training 4–5× faster. The MLP head ≈ the KAN head (69.1 vs 69.4, within seed noise ±2).
   - **(d)** The RR additions **hurt** on CV (F1 65.6–66.4 vs 69.2):
     - 5 extra RR features normalised by a causal running mean, a causal 400-beat median and the previous beat's RR;
     - a dedicated RR MLP branch with direct RR logits.
4. **Teacher v2 exported** to `results/teacher_v2/`, following the stated rule: it is better than the v1 recipe on DS1 CV, OOF F1 69.4 vs 65.6–65.8.
   - It is **not a better S teacher on DS2.** The README says so prominently.
   - New keys `logits_oof`/`probs5_oof`/`probs3_oof` give patient-held-out DS1 soft labels.

## 1. Method (`src/allds1.py`)

- **Data cache** (`--mode cache`, `results/allds1/cache/`): bandpassed but un-normalised 256-sample beats and 1080-sample contexts, plus 11 RR features, for all DS1 + DS2 beats.
  - Checked against `preprocess.py` after z-scoring: max diff 1e-6 for beats and 6e-3 for contexts (float16); identical RR.
  - DS1 N/S/V/F/Q = 45,866 / 944 / 3,788 / 415 / 8.
- **Training:**
  - Same model, loss and EMA code as `train.py`. Data and augmentation are GPU-resident: 1.9–9 s/epoch, against 12–20 s before.
  - Fixed 40-epoch cosine schedule (warm-up 3), no early stopping.
  - Fix-B regularisation for all variants: dropout 0.3, stochastic depth 0.2, head dropout 0.4, wd 0.1, lr 1e-4, batch 256, AMP.
  - Augmentation as in `augment.py`, except that the time-stretch is now a real stretch about the R peak (the old one stretched and then un-stretched, which is almost a no-op).
- **CV** (`--mode cv`):
  - 5 folds = `1DCNN/improve_B/cache/folds.json` (GroupKFold by record, S/V balanced).
  - After every epoch the EMA model scores the held-out fold.
  - `--mode cvsum` pools the OOF logits over folds and computes per-epoch 3-class metrics (true F/Q dropped, argmax over N/S/V).
  - **E\*** = argmax of the 3-epoch moving average of the seed-mean pooled N/S/V macro-F1.
  - **Variant choice** = the seed-mean pooled OOF N/S/V macro-F1 at E\*.
  - **T** is fitted on the OOF logits of the seed ensemble at E\*.
- **Refit** (`--mode refit`): all 22 DS1 records, the same schedule, stopped at E\*, 3 seeds. Then `--mode evalrefit` gives DS2 5-class and 3-class metrics per seed, mean ± std and the logit ensemble.
- **Code changes, all additive with defaults unchanged:**
  - `model.py`: `model.rr_branch`, `model.rr_aux_logits`, `model.rr_hidden`.
  - `rr.py`: `compute_rr_features_ext` and `RR_EXT_NAMES`.
  - Tests: +2. **41/41 pass.**

## 2. Grouped-CV results on DS1 (pooled OOF at E\*, %)

| variant | knobs | seeds | E* | acc3 | **F1 N/S/V** | Se_S | PPV_S | Se_V | 5c F1 | ens F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| V1_plain | KAN, context, CE | 1 | 17 | 89.96 | 64.60 | 42.3 | 10.2 | 88.1 | 38.43 | — |
| V0_fixB | KAN, context, sampler+focal (≈ v1 recipe) | 1 | 6 | 89.31 | 65.63 | 61.9 | 14.1 | 92.8 | 39.29 | — |
| **V1_noctx** (primary) | KAN, no context, CE | 3 | 9 | 93.38 | **69.44 ± 1.9** | 42.9 ± 5.4 | 31.5 | 91.6 | 41.34 | 69.04 |
| V1_mlp_noctx | MLP, no context, CE | 3 | 16 | 93.35 | 69.07 ± 2.1 | 38.9 ± 5.3 | 34.7 | 90.3 | 41.18 | 70.29 |
| V0_mlp_noctx | MLP, no context, sampler+focal | 3 | 20 | 90.80 | 67.45 ± 0.7 | 57.5 | 29.1 | 93.2 | 41.01 | 70.60 |
| V1_noctx+V0_fixB | KAN, no context, sampler+focal | 3 | 31 | 89.91 | 65.81 ± 1.3 | 57.7 | 25.1 | 94.2 | 39.38 | 67.73 |
| V1_noctx+V1_noz | KAN, no context, CE, **no z-score** | 1 | 13 | 90.74 | 65.43 | 40.7 | 31.6 | 92.0 | 38.84 | — |
| V1_mlp_noctx+V1_noz | MLP, no context, CE, no z-score | 1 | 13 | 90.74 | 66.20 | 38.1 | 40.2 | 92.5 | 39.33 | — |
| V1_mlp_noctx+V1_rrext | + 5 long-reference RR feats (11) | 1 | 7 | 94.40 | 66.41 | 26.4 | 18.8 | 85.1 | 39.56 | — |
| V1_mlp_noctx+V1_rrbranch | + RR MLP branch + RR logits | 1 | 20 | 92.78 | 66.17 | 30.9 | 31.6 | 88.7 | 39.28 | — |
| V1_mlp_noctx+V1_rrext_branch | both | 1 | 12 | 92.84 | 65.60 | 25.7 | 33.6 | 89.4 | 39.20 | — |

Stage-1 variants with seed 0 only (V1_noctx seed 0 alone scored 69.67) are compared with each other on seed 0. The selection gap to the context/no-z/RR variants is 3–5 pp, about 2× the seed std.
- **Primary = V1_noctx:** the best seed-mean.
- **Ensemble ranking:** on the ensemble OOF F1, V0_mlp_noctx (70.6) and V1_mlp_noctx (70.3) are marginally ahead. All three top variants are within noise.
- **Calibration (V1_noctx):** T_seed = 1.81 / 1.67 / 1.76, T_ens = 1.71. OOF ECE goes from 0.059 to 0.025.

## 3. DS2 results (refit on all DS1, 3 seeds; only V1_noctx was selected)

### 3a. All refit variants, 3-class N/S/V and 5-class AAMI (%)

| variant | stat | 3c acc | 3c macro F1 | Se N | Se S | PPV S | Se V | PPV V | 5c acc | 5c macro F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| **V1_noctx (primary)** | mean ± std | 94.94 ± 0.67 | 68.28 ± 2.14 | 98.2 | 17.1 ± 1.6 | 45.2 | 94.2 | 73.4 | 93.60 | 40.91 |
| **V1_noctx (primary)** | ensemble | **95.33** | 67.63 | 98.7 | 13.2 | 43.3 | 95.2 | 75.7 | 94.26 | 40.49 |
| V1_mlp_noctx | mean | 94.83 ± 0.63 | 64.85 ± 0.50 | 98.3 | 10.8 ± 4.4 | 44.0 | 95.4 | 68.4 | 93.14 | 38.90 |
| V1_mlp_noctx | ens | 95.23 | 64.66 | 98.7 | 9.8 | 44.8 | 95.9 | 67.5 | 93.84 | 38.75 |
| V0_mlp_noctx | mean | 90.69 ± 1.73 | 63.37 ± 3.18 | 93.1 | 24.2 ± 4.9 | 19.1 | 95.0 | 59.8 | 84.92 | 38.95 |
| V0_mlp_noctx | ens | 91.96 | 64.59 | 94.6 | 22.1 | 19.6 | 95.1 | 63.8 | 86.54 | 39.02 |
| V1_noctx+V0_fixB | mean | 89.62 ± 0.11 | 62.19 ± 0.26 | 92.0 | 22.2 ± 1.8 | 13.4 | 95.6 | 61.3 | 81.54 | 37.06 |
| V1_noctx+V0_fixB | ens | 90.68 | 62.88 | 93.2 | 20.6 | 13.8 | 96.0 | 63.1 | 84.12 | 37.53 |
| V1_plain (context) | mean | 94.85 ± 0.35 | 68.78 ± 3.52 | 98.2 | 17.2 ± 6.6 | 42.9 | 93.8 | 76.7 | 93.83 | 41.60 |
| V1_plain (context) | ens | 95.05 | 67.69 | 98.5 | 12.2 | 40.9 | 95.2 | 79.1 | 94.26 | 40.79 |
| V0_fixB (context, all DS1) | mean | 90.03 ± 1.27 | 61.46 ± 2.64 | 92.6 | 18.1 ± 1.6 | 15.7 | 96.0 | 58.5 | 86.44 | 38.02 |
| V0_fixB (context, all DS1) | ens | 91.59 | 63.54 | 94.3 | 17.6 | 17.4 | 96.5 | 64.1 | 88.40 | 39.31 |
| *Old Fix B teacher v1 (balanced 14-record split)* | ens | 94.58 | 69.96 | 97.7 | 25.0 | 34.6 | 90.9 | 76.3 | 91.8 | 42.2 |
| *Faithful 1D-CNN (p1_faithful, 5 seeds)* | mean | 97.60 | 90.07 | 98.5 | 80.7 | 74.3 | 95.3 | 93.3 | — | — |
| *Farag 2023 Model 6* | paper | 98.18 | 92.17 | 99.1 | 81.6 | 82.7 | 95.0 | 95.6 | — | — |

5-class per-class Se/PPV, including F and Q (F Se ≈ 0–10, Q Se = 0 everywhere), are in `results/allds1/refit/<variant>/ds2_eval.json`.

### 3b. Extended 3-class metrics: primary vs old Fix B (DS2, %)

From `results/allds1/extended_metrics.py`. PR-AUC = average precision of the renormalised N/S/V softmax.

| model | stat | acc | MCC | bal. acc | macro F1 | macro PREC | macro Se | Se N | Se S | Se V | PPV N | PPV S | PPV V | PR-AUC N | PR-AUC S | PR-AUC V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 V1_noctx | mean ± std | 94.94 ± 0.67 | 73.28 ± 2.14 | 69.8 ± 0.3 | 68.28 ± 2.14 | 72.2 ± 4.3 | 69.8 ± 0.3 | 98.2 ± 0.9 | 17.1 ± 1.6 | 94.2 ± 2.3 | 97.9 ± 0.8 | 45.2 ± 3.9 | 73.4 ± 10.0 | 99.8 ± 0.1 | 32.7 ± 4.4 | 94.4 ± 1.7 |
| v2 V1_noctx | ensemble | 95.33 | 74.46 | 69.1 | 67.63 | 72.3 | 69.1 | 98.7 | 13.2 | 95.2 | 97.8 | 43.3 | 75.7 | 99.8 | 36.7 | 96.0 |
| old Fix B (v1) | mean ± std | 93.84 ± 1.26 | 69.55 ± 3.94 | 71.6 ± 1.9 | 69.13 ± 3.38 | 67.7 ± 4.7 | 71.6 ± 1.9 | 96.8 ± 1.5 | 27.5 ± 5.2 | 90.6 ± 3.0 | 98.1 ± 0.3 | 32.5 ± 6.2 | 72.6 ± 8.1 | 99.7 ± 0.1 | 31.0 ± 5.0 | 93.0 ± 2.0 |
| old Fix B (v1) | ensemble | 94.58 | 71.63 | 71.2 | 69.96 | 69.6 | 71.2 | 97.7 | 25.0 | 90.9 | 98.0 | 34.6 | 76.3 | 99.8 | 35.3 | 94.6 |

Ensemble confusion matrices (rows = true N/S/V, columns = predicted N/S/V):

| model | true N | true S | true V |
|---|---|---|---|
| v2 V1_noctx | 43,704 / 296 / 259 | 870 / **243** / 724 | 132 / 22 / 3,067 |
| old Fix B | 43,257 / 708 / 294 | 761 / **460** / 616 | 129 / 163 / 2,929 |

Per-seed matrices are in `results/allds1/extended_metrics.md`.

How v2 compares with v1:
- **Better:** MCC (+2.8), accuracy, Se_N, Se_V, PPV_S and S PR-AUC (36.7 vs 35.3).
- **Worse:** Se_S, balanced accuracy and macro F1.
- **Overall:** about equal, and both are far below the 1D-CNN.

### 3c. DS2 S beats per record (v2 ensemble)

| record | n S | detected | → V | → N | false-positive S |
|---|---|---|---|---|---|
| 232 | 1,382 | 55 | 709 | 618 | 1 |
| 222 | 209 | 108 | 2 | 99 | 238 |
| 202 | 55 | 23 | 4 | 28 | 1 |
| 234 | 50 | 0 | 0 | 50 | 0 |
| 100 | 33 | 29 | 0 | 4 | 0 |
| 200 | 30 | 20 | 0 | 10 | 15 |
| 213 | 28 | 0 | 1 | 27 | 0 |
| 210 | 22 | 0 | 7 | 15 | 5 |

Se_S excluding 232: **v2 41.3%**, old Fix B 72.1%.

## 4. Teacher v2 export (`results/teacher_v2/`, old `results/teacher/` untouched)

- **Teacher:** V1_noctx ensemble (seeds 0–2), refit on all DS1, E* = 9, T_calibrated = 1.71 (from CV OOF).
- **Soft labels:** `soft_labels_{ds1,ds2}_T{1,2,4}.npz`, with the same keys as v1.
  - DS1 `split_part` = `ds1_all`.
  - Extra DS1 keys `logits_oof`/`probs5_oof`/`probs3_oof`.
- **Models:**
  - `kanformer_teacher_v2.onnx`: inputs `beat` (B,1,256) and `rr` (B,6); **there is no context input.** ONNX diff 1.7e-6.
  - `kanformer_teacher_v2.ts`: TorchScript diff 0.
  - `export_check.json`.
- **README.md:** documents everything and warns against using v2 as an S teacher.
- **fp32 check:** DS2 fp32 ensemble metrics in `export_check.json` (acc 95.33, Se_S 13.3) match the AMP refit logits (CPU vs GPU max diff 4e-3).

## Reproduce (from `$P4`)

```bash
PY=../../.venv-torch/bin/python
$PY -m pytest tests -q                                   # 41 passed
$PY -m src.allds1 --mode cache
bash results/allds1/launch_stage1.sh; bash results/allds1/launch_stage1b.sh   # stage-1 CV (seed 0)
bash results/allds1/launch_stage2.sh                     # extra CV seeds 1 2
$PY -m src.allds1 --mode cvsum --variant V1_noctx V1_mlp_noctx V0_mlp_noctx V1_noctx+V0_fixB V1_plain V0_fixB \
    V1_noctx+V1_noz V1_mlp_noctx+V1_noz V1_mlp_noctx+V1_rrext V1_mlp_noctx+V1_rrbranch V1_mlp_noctx+V1_rrext_branch
$PY -m src.allds1 --mode table --variant <same list>
bash results/allds1/launch_refit.sh                      # 6 variants x 3 seeds, E* from CV
$PY -m src.allds1 --mode evalrefit --variant <variant>   # -> results/allds1/refit/<v>/ds2_eval.json
$PY results/allds1/extended_metrics.py                   # MCC / bal-acc / PR-AUC / CMs
$PY -m src.export_teacher_v2 --variant V1_noctx --seeds 0 1 2 --out-dir results/teacher_v2
```

All CV and refit steps resume, skipping finished folds and seeds. The wrapper `bash 1DCNN/run_paper4.sh allds1` runs the cache step and the stage-1 screen.

## Files created or modified on the box

- **Modified:**
  - `HasanML/paper4/src/model.py`: optional RR branch, default off.
  - `HasanML/paper4/src/rr.py`: + `compute_rr_features_ext`.
  - `HasanML/paper4/tests/test_pipeline.py`: +2 tests.
  - `1DCNN/run_paper4.sh`: `allds1` mode.
- **Created:**
  - `HasanML/paper4/src/allds1.py`, `HasanML/paper4/src/export_teacher_v2.py`.
  - `HasanML/paper4/results/allds1/`:
    - `cache/`, `cv/<variant>/` (fold npz, `summary.json`, `oof_Estar.npz`), `refit/<variant>/` (seed .pt/.npz, `ds2_eval.json`);
    - `logs/`, `launch_stage1.sh`, `launch_stage1b.sh`, `launch_stage2.sh`, `launch_refit.sh`;
    - `extended_metrics.{py,md,json}`.
  - `HasanML/paper4/results/teacher_v2/`: soft labels, ONNX, TorchScript, `export_check.json`, `README.md`.
  - `reports/kanformer2.md`, `reports/kanformer2.RESUME.md`.
- **Also present:** `results/allds1/finish_offline.sh` (+ logs) was created by the coordinator. It reruns cvsum/evalrefit/export with identical outputs.

## Open issues and next steps

- **The KAN-Former's S failure is about generalisation, not training-set size.** With 944 S beats it still memorises DS1 morphology.
  - It treats record 232's S runs as V/N.
  - The 1D-CNN gets these right with 1.3k parameters, a 64-sample derivative input and an RR stack.
  - Options that keep DS2 untouched:
    - (i) shrink or freeze the morphology path (a beat-only, small-CNN teacher);
    - (ii) feed the student's exact RR inputs (80/400-beat means) through a per-value RR stack as in Farag Table 3;
    - (iii) use the 1D-CNN (`p1_faithful`) ensemble as the distillation teacher instead.
- **Grouped CV on DS1 is noisy for S** (fold 2 Se_S ≈ 0; seed std ±2 pp F1). The top three variants are statistically tied.
- **Some screens have one seed only:** context, no-z-score and RR variants.
- **Refit length:** the refit uses E* epochs on 25% more data per epoch than the CV folds, so the step count is not matched.
- **AMP:** refit/CV logits were computed under AMP (fp16). Teacher v2 soft labels were recomputed in fp32.
- **Not updated:** `colab_paper4.ipynb` and paper4 `README.md` do not cover `allds1`.
