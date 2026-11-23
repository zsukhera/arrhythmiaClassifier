# paper9: CNN + Transformer encoder (the Transformer baseline for paper4's KAN-Former)

Adapted from:

> Y. Xia, Y. Xiong, K. Wang, "A transformer model blended with CNN and denoising autoencoder for
> inter-patient ECG arrhythmia classification," *Biomedical Signal Processing and Control* 86:105271, 2023,
> doi:10.1016/j.bspc.2023.105271.

Split: P. de Chazal, M. O'Dwyer, R. B. Reilly, *IEEE TBME* 51(7):1196-1206, 2004.

## Honesty note and gaps

- **Why this model exists**: it is a plain CNN + Transformer encoder with an MLP head (no KAN). If paper4's
  KAN-Former is not better than this, the KAN head is not earning its cost.
- **Only the abstract could be verified** (2026-11-07 and 2026-11-21): a 5-layer CNN followed by ONE
  Transformer encoder block; inter-patient DS1 -> DS2, AAMI 5 classes, single-beat input. Accuracy 97.66 %,
  or 97.93 % when initialised from a denoising autoencoder pretrained on Icentia11k.
- **Gaps**:
  - The full text is paywalled. Per-class Se/PPV, macro-F1, micro-F1, kernel sizes, d_model, heads and the
    beat window are NOT verified; everything about them below is an ASSUMPTION. With the PDF, replace them.
  - Whether 97.66 % is plain or one-vs-rest accuracy is unknown, so both of ours are listed.
  - No other verified Transformer paper on DS1/DS2 with AAMI classes reports both F1 averages.
- **Icentia11k is not downloaded** (~200 GB). That is Xia's +0.27 points; ask before adding it.

## Model (`src/model.py`, `src/pretrain.py`)

```
input: one beat, 256 samples (90 before / 166 after R) + 6 RR
CNN tokeniser: Conv(1,32,k7)-BN-GELU, Conv(32,64,k5,s2), Conv(64,64,k5), Conv(64,128,k3,s2), Conv(128,128,k3,s2)
               -> 32 tokens x 128
tokens: [CLS] (position 0) + 32 signal tokens + 1 RR token (Linear 6 -> 128), learnable positional embeddings
encoder: 1 pre-norm block, d 128, 4 heads, FFN 256 (GELU), dropout 0.1, final LayerNorm
head: [CLS ; RR] -> LayerNorm -> Linear(134 -> 64) -> GELU -> dropout 0.2 -> Linear(K)
```

- **Size**: **252,977 parameters**.
- **Self-attention on ECG tokens**: each 8-sample token can attend to the P wave, the QRS and the T wave
  at once.
- **Why a CNN front end**: it extracts local shape and shortens the sequence 8× (attention cost grows
  with the token count squared).
- **Why pre-norm**: the identity residual path gives stable gradients.
- **Why positional embeddings**: attention is permutation-invariant without them.
- **Pretraining** (DEFAULT ON):
  - masked (30 % of the tokens) + denoising (SNR 10-20 dB) reconstruction of the clean beat;
  - on UNLABELLED DS1-train + DS1-val beats; DS2 is never read (asserted);
  - a light 2-layer transposed-conv decoder; 30 epochs; AdamW lr 5e-4;
  - only the encoder is copied into the classifier; the head is untouched (tested).
- **Fine-tuning**: AdamW lr 3e-4, weight decay 0.05, batch 256, EMA (0.999) used for val, test and the
  saved model.
- **Tiny** (`--size tiny`):
  - 96-sample beat (128 Hz), 3 convs of 16 channels -> 12 tokens;
  - d 32, 2 heads, FFN 64, 1 block;
  - **≤ 15k** params;
  - TFLite Micro support for the ops must be checked.

## Assumptions

1. **Tokeniser**: CNN widths, kernels and strides as above. **Encoder**: d_model 128, 4 heads, FFN 256.
   **Beat window**: 256 samples (90/166).
2. **Depth 0** (T1): with no encoder, the CLS token would be constant, so the mean of the signal tokens is
   used instead.
3. **T2 context**: the 3-s context gets its own tokeniser (135 tokens) and a learned segment embedding.
4. **T3 beat-sequence**: each beat token is GAP(tokeniser) + Linear(RR); it is not pretrained.
5. **Pretraining**: decoder ConvTranspose(d->64, k4, s4) -> GELU -> ConvTranspose(64->1, k2, s2);
   weight decay 0.05.

## Ablations (same seeds and split)

| name | change |
|---|---|
| T1_d0 / d2 / d4 | Transformer depth 0 (CNN only) / 2 / 4 (DEFAULT 1) |
| T2_context | 3-s context window as extra tokens (as in paper4) |
| T3_beatseq | tokens = per-beat CNN embeddings of 11 beats, predict the centre |
| T4_none / mask / noise | no pretraining / masking only / noise only |
| T5_patch | ViT-style patch embedding (patch 8, linear) instead of the CNN |
| T6_norr | no RR token and no RR in the head |
| T7_tiny | tiny vs cloud |
| L_wce / L_ce / O_offsets | loss ablations / logit offsets |

## Data, split and leakage control

- MIT-BIH Arrhythmia DB (`mitdb`), 360 Hz, lead MLII selected by name (record 114 has its leads swapped).
- Paced records 102, 104, 107, 217 are excluded. Non-beat annotations are dropped.
- `src/data.py` first looks for an existing copy in `data/mitdb/`, `datasets/mitbih/mitdb/`,
  `../paper3/data/mitdb/` or `../paper4/data/mitdb/`, and copies it. Only if nothing is found does it call
  `wfdb.dl_database("mitdb")`. physionet.org is blocked in the Claude sandbox; run in Colab or copy the
  files in by hand.
- **Split** (de Chazal et al., IEEE TBME 51(7):1196-1206, 2004), by RECORD, never by beat:
  - DS1: 101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230
  - DS2: 100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234
- **Patient-wise validation**: DS1-train = DS1 records < 200, DS1-val = DS1 records >= 200 (as in
  paper3/paper4). `--search` uses a 5-fold GroupKFold over DS1 records, balanced so that every fold has
  S and V beats.
- DS2 is used only for the final test, once per frozen configuration. Nothing is fitted, tuned,
  selected or early-stopped on DS2. The following are fitted on DS1-train or DS1-val only:
  - class weights and the sampler (DS1-train);
  - the temperature, the binary threshold and the logit offsets (DS1-val).
  Normalisation is per window; nothing is fitted across records. Each of these rules is asserted in
  `tests/test_pipeline.py`.
- **Beat counts** with the DEFAULT split (5-class, paced records removed; computed by the shared
  pipeline in paper11):
  ```
  split             N       S       V       F       Q
  ds1_train    23,932     149   1,234      13       2
  ds1_val      21,934     795   2,554     402       6
  ds2          44,259   1,837   3,221     388       7
  ```
  DS1-train holds only **149 S beats**, and 6 of its 12 records have <= 4 S. This is the known weakness of
  the records-< 200 split. It is kept so that every model is compared on identical patients.
- **RR sanity check** (LightGBM on the 6 RR ratios, DS1-train -> DS1-val): accuracy 86.8 %, S recall
  45.9 %, V recall 51.4 %. That is below the 90-93 % / ~60 % expected in the prompt.
  - The features are value-identical to paper4's `rr.py`, and paper4 measured the same numbers.
  - The shortfall comes from the S-starved DS1-train, not from a feature bug, so the features were not
    changed.
- Labels (ANSI/AAMI EC57): N = N L R e j; S = A a J S; V = V E; F = F; Q = / f Q.
  - `--classes 5` (DEFAULT) / 4 / 3. Beats of excluded classes stay in the record (so the rhythm and RR
    are intact) but are masked out of the loss and the metrics.
  - `--task binary --binary-def aami` (Normal = AAMI N) or `raw` (Normal = symbol 'N' only).
- Shared preprocessing:
  - band-pass 0.5-40 Hz, 4th-order Butterworth, zero phase;
  - each window z-scored by its own mean and std;
  - edge-value padding at record boundaries, with the number of padded beats logged;
  - 6 RR ratios computed from ALL annotated beats: pre/local, post/local, pre/global, post/global,
    pre/post, (post-pre)/local. local = mean of the last 10 RR, global = mean of the last 400 RR.

## Training recipe (shared engine `src/train.py`)

- Loss: focal loss (gamma = 2) with alpha = (1/freq)^0.5, normalised.
  - The frequencies are those of DS1-train *as the loss sees them after the sampler*
    (`alpha_from: sampled`).
  - paper4 found that raw-count weights on top of a balanced sampler correct the imbalance twice, and
    the model then predicts F everywhere.
  - Ablations: weighted CE, plain CE.
- Sampler: class-balanced batches by water-filling. The caps are S 30 % and V 30 % (from the recipe),
  plus F 5 % and Q 1 %, because DS1-train has only 13 F and 2 Q beats.
- Augmentation (train only, each with p = 0.5):
  - amplitude ×U(0.8, 1.2);
  - Gaussian noise at 20-35 dB SNR;
  - 0.1-0.5 Hz baseline wander (≤ 0.1 × the window std);
  - ±10-sample shift;
  - ±3 % RR jitter.
  No SMOTE on raw signals.
- Optimiser and stopping:
  - AdamW with weight decay 1e-2, cosine schedule with 3 warm-up epochs, ≤ 100 epochs;
  - gradient clipping 1.0; mixed precision on CUDA;
  - early stopping on DS1-val macro-F1 over N,S,V,F (`macro_f1_sel`; Q has 6 DS1-val beats), patience 15;
  - the best weights are restored.
- Checkpointing: a checkpoint is written every epoch and runs resume automatically. The data live on the
  device, so no DataLoader is needed.
- Seeds 0-4: mean ± std, plus a 5-seed logit-averaged ensemble. On CPU, seeds run in a process pool; on
  GPU, sequentially.
- Post-hoc steps, DS1-val only:
  - temperature scaling, with ECE before and after;
  - optional per-class logit offsets (`O_offsets`);
  - the binary threshold for the collapsed 5-class model, P(arr) = 1 - P(N).

## Metrics and reporting (`src/metrics.py`, `results/results_summary.md`)

- **Accuracy and its references**:
  - plain accuracy 1 - e;
  - **micro-F1**, computed independently with `sklearn.f1_score(average="micro")` and asserted equal to
    plain accuracy (1e-9);
  - the **mean one-vs-rest accuracy** 1 - 2e/K, clearly labelled and used only to compare with papers
    that call it "accuracy";
  - the **predict-all-N baseline** (~89 % of DS2), printed next to every result.
- **Why micro-F1 = accuracy**: for single-label multiclass data every error is exactly one FP and one FN,
  so micro-F1 equals plain accuracy. Most papers do not report micro-F1. When a paper's "accuracy" is
  higher than its micro-F1 could be, that accuracy is the one-vs-rest mean, not plain accuracy.
- **Per class**: Se, PPV, specificity, F1, support.
- **Averages and agreement**:
  - macro-F1 over all K classes, over N,S,V,F (the usual AAMI comparison) and over N,S,V
    (3-class papers);
  - weighted-F1; Cohen's kappa.
- **Error analysis**:
  - confusion matrix (PNG + CSV);
  - AAMI EC57 gross Se / +P / FPR for S and V;
  - one-vs-rest ROC-AUC and PR-AUC;
  - per-record S<->N / S<->V confusions on DS2 (records 222 and 232 are the usual S failures).
- **Binary**: (a) a dedicated 2-unit model, (b) the 5-class model collapsed. Each is reported with the
  threshold fitted on DS1-val and at 0.5: accuracy, arrhythmia Se/PPV/F1, specificity, macro- and micro-F1.
- **Cost** (`teacher_card.md`): params, FLOPs (thop), fp32 size, estimated int8 KB, CPU latency per beat at
  batch 1, GPU throughput.
- **Reference rows**: paper3's and paper4's results are imported from their reports (different task
  definitions, labelled as such). Literature rows are marked "reported, not reproduced".
- If DS2 falls short of the targets (plain accuracy >= 96 %, S Se >= 75 %, V Se >= 90 %), it is
  reported as it is and analysed per record. Nothing is tuned on DS2.

## Distillation outputs (teacher candidate, `results/teacher/`)

After the final configuration is frozen, the DEFAULT run writes:
- **DS1 soft labels**: `soft_labels_T{1,2,4}.npy` = softmax(ensemble logits / (T_cal · T)). There is one
  row per DS1 beat (train + val), in `beat_index.csv` order (record, then R-peak sample; the same order
  as paper3/paper4).
  - Columns of `beat_index.csv`: `record, sample, symbol, aami_label, aami_idx, task_label, masked,
    split_part`.
  - Masked beats get a NaN row.
- **DS2 soft labels**: `*_ds2*` files, for analysis only. Never train the student on them.
- **Exports**: `model.onnx` (opset 17) and `model.ts` (TorchScript). ONNX is checked against PyTorch on
  100 DS1-val beats (tolerance 1e-4).
- **`teacher_card.md`**: DS1-val macro-F1, S/V Se and PPV, ECE, params, latency.

DS1-train rows are training-set fits, so they are over-confident; DS1-val rows are held-out patients.
The teacher is chosen across paper3-paper11 by DS1-val macro-F1, with S and V weighted, never by DS2.

## How to run

```bash
cd HasanML/paper9
python -m pip install -r requirements.txt          # GPU: install the CUDA torch build first
python -m pytest -q tests/test_pipeline.py -p no:cacheprovider     # unit tests (synthetic data only)
python -m src.run_experiment --prepare-only        # data + beat counts + RR sanity check
python -m src.run_experiment --quick               # smoke test: 2 records/split, 2 epochs, every code path
python -m src.run_experiment                       # DEFAULT, seeds 0-4 + teacher export
python -m src.run_experiment --seeds 0 --ablations T1,T4 --no-distill   # a subset first
python -m src.run_experiment --ablations all --no-default
python -m src.run_experiment --task binary --binary-def raw
python -m src.run_experiment --search              # Optuna, GroupKFold over DS1 only
python -m src.run_experiment --summary-only        # rebuild results/results_summary.md
```

Outputs:
- `results/checkpoints/<config>/seed<k>/`: `last.pt` (written every epoch, so runs resume), `best.pt`,
  `log.csv`.
- `results/runs/<config>/`: per-seed `metrics.json`, `preds.npz` and confusion matrices, plus
  `summary.json`.
- `results/cache/`: preprocessed records, one `.npz` each.
- `results/results_summary.md` and `results/teacher/`.

The time per epoch is printed after the first epoch. Use the GPU for the full campaign (5 seeds ×
ablations); the laptop CPU is only good for `--quick` and single runs.

### Google Colab

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/HasanML/paper9             # copy the folder there first
!pip install -q -r requirements.txt                # keeps Colab's torch
!python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='data/mitdb')"
!python -m src.run_experiment --quick --out-dir /content/drive/MyDrive/HasanML/paper9/results_quick
!python -m src.run_experiment --out-dir /content/drive/MyDrive/HasanML/paper9/results
```

- A disconnect is harmless: rerun the same command and it resumes from the checkpoints.
- Every `src/*.py` file uses `# %%` cell markers and falls back to `Path.cwd()` when `__file__` is
  undefined.

## Code layout

- **Shared core**, identical in paper5-paper10 (copied, not imported across folders):
  - `data.py`, `rr.py`, `preprocess.py`, `augment.py`, `beatdata.py`;
  - `losses.py`, `train.py`, `calibrate.py`, `metrics.py`;
  - `distill_export.py`, `runner.py`.
- **Paper-specific**: `model.py` (Tokeniser, PatchEmbed, CNNTransformer, tiny), `pretrain.py`, `run_experiment.py`.
- **Tests**: `tests/test_pipeline.py` has the paper-specific tests followed by the shared leakage and
  metric tests.

## Status

**Code only.** Nothing in this folder has been trained or evaluated yet, and no result is reported. The
unit tests are written but have not been run. The beat counts and the RR sanity check above come from
the identical pipeline in paper11. The Results section will be filled from `results/results_summary.md`
(numbers computed by the code) after the GPU runs.

## Results

Not run yet (see Status).
