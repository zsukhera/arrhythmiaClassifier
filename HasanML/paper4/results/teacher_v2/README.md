# KAN-Former teacher v2: trained on all of DS1 (kanformer2, 2026-11-20)

**Warning.** On DS2, this teacher is **worse on S** than teacher v1 (`../teacher/`) and than the 1D-CNN.
- Ensemble Se_S: 13.2 (v1: 25.0). PPV_S: 43.3 (v1: 34.6).
- Most of the gap is record 232: 709 of its 1,382 S beats are predicted as V.

It was exported because the grouped-CV rule applies: on DS1 its OOF N/S/V macro-F1 is 69.4, against 65.6–65.8 for the v1 recipe under the same CV. It is better on N and V and on calibration. **Do not use it as an S teacher** without further work (see `reports/kanformer2.md`).

## Model
- **Variant `V1_noctx`:**
  - KAN head; **no context window**; 6 base RR ratio features;
  - per-window z-score of the bandpassed 256-sample beat (90 before R, 166 after, 360 Hz);
  - plain unweighted CE, natural class distribution (no sampler, no focal loss);
  - Fix-B regularisation (dropout 0.3, stochastic depth 0.2, head dropout 0.4, wd 0.1, lr 1e-4), EMA weights.
- **Training:**
  - Refit on all 22 DS1 records (51,021 beats) for E* = 9 epochs of a 40-epoch cosine schedule.
  - E* was chosen by 5-fold GroupKFold-by-record CV on DS1 (`1DCNN/improve_B/cache/folds.json`).
- **Teacher:** logit average of seeds 0, 1 and 2.
- **T_calibrated = 1.71:** fitted on the pooled grouped-CV OOF logits (3-seed ensemble, DS1 only). DS2 was never used.

## Files
- `soft_labels_{ds1,ds2}_T{1,2,4}.npz`: the same keys as `../teacher/`:
  - `record_id`, `r_sample` (R index in the 360 Hz .atr), `symbol`, `aami_label`, `aami_name`;
  - `probs5` = softmax(logits/T) over [N,S,V,F,Q];
  - `probs3` = N/S/V columns renormalised;
  - `is_FQ`, `label3` (−1 for F/Q), `split_part`, `logits`, `T`, `T_calibrated`, `teacher`.
  - Join on (`record_id`, `r_sample`).
- **Differences from v1:**
  - `split_part` is `"ds1_all"` for every DS1 beat, because all of DS1 is training data.
  - The DS1 files also carry **`logits_oof`, `probs5_oof`, `probs3_oof`**: out-of-fold grouped-CV logits at E*, averaged over 3 CV seeds. Each DS1 beat is scored by models that never saw its patient.
  - The refit `logits` on DS1 are training-set fits (DS1 3-class acc 99.5, Se_S 87.9), so they are over-confident. Prefer the `_oof` keys for an honest DS1 teacher signal.
- **`kanformer_teacher_v2.onnx`** (opset 17, dynamic batch) and **`kanformer_teacher_v2.ts`** (TorchScript, traced):
  - inputs `beat` (B,1,256) float32 (z-scored) and `rr` (B,6); output `logits` (B,5);
  - **no context input** (unlike v1, which takes `beat`, `context`, `rr`);
  - max abs diff vs PyTorch: ONNX 1.7e-6, TorchScript 0.
- **`export_check.json`:** checks and DS2 fp32 metrics.
- **Reproduce:** `$PY -m src.export_teacher_v2 --variant V1_noctx --seeds 0 1 2 --out-dir results/teacher_v2` (from HasanML/paper4).
