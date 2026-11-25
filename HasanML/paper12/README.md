# paper12: 1D ResNet teacher + knowledge distillation into the Farag tiny CNN

Goal: make the ESP32 student (paper3's Farag 2023 matched-filter 1D-CNN, 1,267
params, INT8 ~10.6 KB) more accurate on the inter-patient test set (DS2,
3-class N/S/V) **without changing its size or its input**. The method is
knowledge distillation (KD) from a larger cloud teacher. The target is to beat
paper3's 90.3 macro-F1 and get closer to Farag's reported 92.17, mainly by
raising PPV_S (75 %) without losing Se_S.

This is not a single-paper replication. Sources:

- M. M. Farag, "A Tiny Matched Filter-Based CNN for Inter-Patient ECG Classification and Arrhythmia Detection at the Edge," *Sensors* 23(3):1365, 2023, doi:10.3390/s23031365. Used for the student architecture, RR features and split.
- G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network," arXiv:1503.02531, 2015. Used for temperature-scaled KD and the T² factor.
- K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016. Used for the residual blocks.
- A. Y. Hannun et al., "Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network," *Nature Medicine* 25:65-69, 2019. Used for the 1D ResNet for ECG. [check: the spec named "S. Hong et al. / Hannun et al."; this paper is Hannun et al.]
- P. de Chazal, M. O'Dwyer, R. B. Reilly, *IEEE TBME* 51(7):1196-1206, 2004. Used for the DS1/DS2 split.
- R. Müller, S. Kornblith, G. Hinton, "When Does Label Smoothing Help?", NeurIPS 2019. Explains why the teacher uses no label smoothing.
- J. H. Cho, B. Hariharan, "On the Efficacy of Knowledge Distillation," ICCV 2019. Motivates the teacher-size ablation.
- J. Hu et al., "Squeeze-and-Excitation Networks," CVPR 2018 [check]. Source of the SE blocks.
- C. Guo et al., "On Calibration of Modern Neural Networks," ICML 2017 [check]. Source of temperature scaling.

**Results:** `results/results_summary.md`. All numbers there are computed by the code; this README quotes none.

## Protocol: all-DS1 + patient-grouped CV (decided 2026-11-25)

The spec asked for two things that cannot both hold:

- Reproduce paper3's 90.3 (S0).
- Train on DS1-train and make every choice on DS1-val.

paper3's 90.3 (`paper3/configs/p1_best.yaml`) comes from training on **all 22 DS1 records for a fixed 80 epochs**, so DS1-val is part of its training set. Under the DS1-train/DS1-val protocol the same network scores about 77. The user chose to match p1_best:

- S0, the teachers and every KD student train on **all of DS1**. Students use the p1_best recipe unchanged: Adam 1e-3, batch 512, 80 epochs, last weights.
- Every choice the spec makes "on DS1-val" is made on **patient-grouped 5-fold CV over DS1** instead. These are out-of-fold (OOF) predictions on held-out patients. The choices are:
  - teacher early stopping and E\*;
  - the teacher gate;
  - T_cal;
  - the KD grid;
  - the ResNet/LSTM weight;
  - the logit offsets;
  - the binary thresholds.

  Folds are groups of whole records, arranged so every fold has S and V (`results/beat_counts.md`).
- DS2 is evaluated once, for frozen configurations.
- Most DS1 S beats sit in five records (209, 220, 223, 201, 207), so the OOF S numbers rest on few patients.

## Teacher (cloud): `src/teacher_input.py`, `teacher_model.py`, `train_teacher.py`

**Input**

- MLII band-passed 0.5-40 Hz (paper3's zero-phase Butterworth), resampled to 128 Hz.
- 256-sample (2 s) window centred on R. It shows the neighbouring beats and the P wave.
- 2 channels: the z-scored window and its z-scored first difference. Both are computed in-graph after augmentation.
- 8 RR ratios: Farag's 4 (computed with paper3's own code), plus pre/post, (post − pre)/local, the RR before the previous beat, and the local RR std/mean over 10 beats.

**Architecture**

- Stem, then 4 stages of 2 residual blocks with squeeze-excitation (SE), kernels 7/5/5/3, stride 2 at stages 2-4.
- Global average pooling and global max pooling, concatenated.
- An RR MLP (32-32), then a Dense(128) head that outputs logits.

**Deviation from the spec:** the spec's channel lists (16-192) give 149k / 536k / 1.17M params, not its targets of ~50k / 150k / 300k. The targets were kept: channels are 8-32 (47k), 16-64 (149k) and 24-96 (312k). `check_size` fails if a preset drifts more than 30 % from its target.

**Training**

- Weighted cross-entropy with w ∝ (1/f)^0.5, normalised.
- f is the **class mix the balanced sampler produces** (40/30/30), not the raw counts. Using raw counts on top of the sampler would correct for the imbalance twice; this is the same decision the user made for paper11 (switch: `teacher.class_weight_from: raw`).
- **No label smoothing**, because it erases the dark knowledge KD transfers (Müller 2019).
- Capped class-balanced sampler (S ≤ 30 %, V ≤ 30 %).
- Augmentation: amplitude, noise at 20-35 dB SNR, baseline wander, ±5-sample shift, ±3 % RR jitter, each with p = 0.5.
- Optimiser: AdamW (lr 1e-3, wd 1e-2), 3 warm-up epochs then cosine decay, max 100 epochs, batch 256, clipnorm 1, mixed precision.
- 5 seeds. The logit-averaged ensemble is the default teacher.

**Cross-fitted soft labels.** Labels on a teacher's own training beats are nearly one-hot, so they carry little dark knowledge. Per seed the following are trained:

- `fold_k`: trained on DS1 minus fold k, early-stopped on fold k (patience 15). It gives the OOF logits for fold k.
- `E*`: the median fold best epoch.
- `full`: trained on all DS1 for E\* epochs. It provides the DS2 logits and the in-sample ablation.
- `pair_kj`: trained on DS1 minus folds {k, j} for E\* epochs. Used by the nested student CV: when a student is scored on held-out fold k, its training beats in fold j are labelled by `pair_kj`, so nothing the student is scored with ever saw fold k. `protocol.kd_cv_soft_labels: oof` switches this off.

The final student (all DS1) uses the plain OOF labels: every beat is labelled by a teacher that never saw that patient.

**Calibration and gate**

- T_cal is fitted on the OOF ensemble logits (bounded NLL search). ECE (15 bins) and NLL are reported before and after.
- Gate: the teacher's per-seed mean OOF macro-F1 must be ≥ S0's + 1.0, with Se_S and PPV_S not both lower.

**Ablations** (`--stage teacher --ablations`, seeds 0-2):

- T-in1: the student's own input.
- T-in2: 4 s window.
- T-in3: 360 Hz, 720-sample window.
- T-in4: centred RR means.
- T-in5: no RR.
- Losses: focal and plain CE.
- Sizes: small and large. These are trained through phase B too, for the size ablation.

**Ensemble teacher** (`--stage ensemble`)

- paper7's LSTM logits, loaded from `paper7/results_ds1all/teacher/` and aligned by (record, sample_360).
- Its own T_cal, combined in probability space with w ∈ {0.5…1.0} chosen on OOF. Geometric mean as an ablation.
- Known weaknesses:
  - paper7's CV folds are not ours, so for this source the nested student CV is slightly leaky.
  - paper7 is the Essa-LSTM replication (DS2 F1 73.0). The "LSTM + RR ensemble, 78.2" quoted in the spec is the separate `LSTM/` baseline, which has no exported soft labels.

## Student via KD: `src/distill.py`

- Student: paper3's `build_model` with p1_best's arguments, 1,267 params (asserted).
- Matched-filter templates come from the **training records of each fold only**. They equal paper3's `build_mf_kernel` exactly on all DS1 (unit test).
- Loss: `L = α·T²·KL(softmax(z_t/T) ‖ softmax(z_s/T)) + (1−α)·CE(y, softmax(z_s))`. z_t is the calibrated teacher logits, pre-computed per beat and fed as an extra target (Keras Distiller `train_step`).
- The student's softmax is replaced by a linear head while training and restored for export, so the graph is the same.
- KD grid:
  - sources: resnet_oof, resnet_insample, resnet_lstm, and self (paper3's own S0 seed ensemble: the control for "better teacher vs. just soft targets");
  - T ∈ {1, 2, 4, 8}, α ∈ {0.3, 0.5, 0.7, 0.9};
  - seeds 0-2, scored by student OOF macro-F1 on DS1.
- The best cell is frozen. Then 10 seeds per source are trained on all DS1 and tested on DS2.
- Pipeline check: `KD_alpha0` is the Distiller with α = 0, which should match S0.
- Significance: a paired bootstrap over the 22 DS2 **records**, 1,000 resamples, gives the 95 % CI of KD − S0.
- Logit offsets (ablation P1): coordinate search in [−3, 3] on the frozen cell's DS1 OOF logits, applied unchanged to DS2.
  - On the ESP32 this is one add per class.
  - Caveat: DS1's S beats come from a few patients, so the offsets may fit them.

## Quantisation and ESP32 check: `src/quantize.py`, `src/qat_worker.py`

- PTQ:
  - full int8 on a frozen batch-1 graph;
  - calibrated on 500 stratified DS1 beats;
  - evaluated beat by beat with the TFLite interpreter on DS1 (in-sample) and DS2.
- KD-aware QAT: tfmot fake-quant plus 20 epochs of the same KD loss, in a legacy tf.keras subprocess.
  - tfmot only supports Keras 2.
  - Importing tfmot silently sets `TF_USE_LEGACY_KERAS=1`, so it is hidden from every other process.
- Fit check:
  - size ≤ 1.2 × S0's INT8 size;
  - arena estimate ≤ 32 KB;
  - all ops in the TFLite Micro builtin list.
- Outputs: `results/deploy/model_kd_int8_ptq.h` (C array) and `model_kd_meta.h`, with the input scale and zero-point printed next to paper3's deployed values. Update the firmware constants if they changed.

## Binary and 4/5-class

- `--stage binary --binary-def aami|raw`:
  - (a) a dedicated 2-unit student distilled from the teacher collapsed at the KD temperature, p_arr = 1 − p_N(T), plus its hard-label baseline;
  - (b) the 3-class students collapsed.
  - Thresholds maximise arrhythmia F1 on DS1 OOF, and results are also reported at 0.5.
  - With 3 classes kept, F/Q beats are dropped as in paper3 P1.
  - For `raw` the teacher collapse is mismatched: the AAMI-N teacher cannot separate L/R from N.
- `--classes 4|5`: the whole pipeline goes to `results/mc4|mc5`. The frozen KD cell is taken from the 3-class run, and there is no paper7 ensemble (paper7 is 3-class).

## Run

```bash
python -m pytest tests -q                       # 16 tests
python -m src.run_experiment --quick --stage all --force   # smoke test (3 DS1 records, 2 epochs)
python -m src.run_experiment --stage baseline   # S0 re-run (stops if it misses paper3 by > 1 point)
python -m src.run_experiment --stage teacher [--ablations]
python -m src.run_experiment --stage ensemble
python -m src.run_experiment --stage distill [--ablations]   # --ablations adds the teacher-size ablation
python -m src.run_experiment --stage quantize
python -m src.run_experiment --stage binary
python -m src.run_experiment --stage report
```

On the GPU box: `bash ../gpu_p12.sh main` (uses `HasanML/.venv-p12`).

- Teachers run as `gpu_workers` = 3 concurrent processes on the GPU.
- Students run as 2-thread CPU processes, cores/2 of them (CPU is faster than GPU for a 1.3k-param model).
- Every run writes `done.json`, and finished runs are skipped, so a dead session resumes.

Colab works the same way: the `src/*.py` files have `# %%` cells, and the paths fall back to the current directory. MIT-BIH is looked up in `data/mitdb`, `../paper3/data/mitdb`, `../paper4/data/mitdb` and `../../datasets/mitbih/mitdb`, then downloaded with `wfdb` (physionet is blocked in the Claude cloud sandbox).
