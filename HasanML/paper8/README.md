# paper8: DenseNet-1D + GRU with attention (DenseGRU)

Adapted from:

> L. Guo, G. Sim, B. Matuszewski, "Inter-patient ECG classification with convolutional and recurrent
> neural networks," *Biocybernetics and Biomedical Engineering* 39(3):868-879, 2019,
> doi:10.1016/j.bbe.2019.06.001. Preprint: arXiv:1810.04121.

Split: P. de Chazal, M. O'Dwyer, R. B. Reilly, *IEEE TBME* 51(7):1196-1206, 2004.

## Honesty note and gaps

- **What the paper describes** (preprint verified 2026-11-21):
  - Train on de Chazal DS1, test on DS2. It also uses svdb as extra training and test data.
  - Lead MLII at 180 Hz; 200/600 ms median filters and a 7-point moving average.
  - 10-s windows with a window-level label (the most frequent annotation, N ignored if any other class
    is present).
  - A DenseNet-1D (k = 8, 48 filters, growth 24, 4 blocks, compression 0.8) + GRU(64) with attention,
    merged with a CNN softmax.
  - Adam lr 5e-4, batch 50, patience 50.
- **Its DS2 results** (balanced DS1 + svdb training): F1 N 92.67, S 60.85, V 89.51, F 62.65. The mean of
  the four is 76.42; that is our arithmetic, not a reported macro-F1.
- **Gaps**:
  - No overall accuracy, no macro- or micro-F1, no Q result.
  - Labels are per 10-s window, not per beat.
  - The validation set is not described.
  - The best numbers use extra svdb training data.
- **MSHAN is not comparable**: Karmel et al., *Front. Artif. Intell.* 9:1867173, 2026,
  doi:10.3389/frai.2026.1867173. It reports DS1/DS2 accuracy 96.25 % and macro-F1 95.16 %, but with
  classes N, L, R, A, V (not AAMI): **related, not comparable**.
- **Closest anchor**: no GRU paper meets every criterion; Guo 2019 is the closest valid one.

## Model (`src/model.py`)

```
inputs: 1080-sample (3 s) context window centred on the beat (2-4 beats visible) + 6 RR ratios
DenseNet-1D: Conv1d(1,48,k8) -> 4 dense blocks x 4 layers [BN-ReLU-Conv k8, growth 24]
             transitions BN-ReLU-1x1 conv (compression 0.8)-AvgPool after blocks 1-3 (pools 4, 4, 2)
             -> 1080 -> 270 -> 67 -> 33 steps x 307 channels
GRU: 2 stacked unidirectional layers, 64 units, dropout 0.25 -> additive (Bahdanau) attention pooling
head 1: [pooled GRU ; RR] -> Linear -> softmax     head 2: [GAP(CNN) ; RR] -> Linear -> softmax
output p = (p1 + p2) / 2; loss = loss(log p) + 0.5 (loss(head 1) + loss(head 2))   (deep supervision)
```

- **Size**: **745,009 parameters**. Guo's Table 3 widths put it above the 0.3-0.6M target; it is
  reported as is.
- **Why a GRU**: 2 gates instead of the LSTM's 3 plus a separate cell, so ~25 % fewer parameters, with
  similar accuracy on ~33 steps.
- **GRU defaults**: orthogonal hidden weights; AdamW lr 5e-4 (paper value); batch 128.
- **Attention**: the weights are returned, and examples are saved per run (`attention_ds2_examples.npz`)
  for the README plots.
- **Tiny** (`--size tiny`, ESP32 feasibility):
  - 128 Hz input (384 samples), 2 dense blocks of growth 8, 1 GRU of 24 units, a single head;
  - ≤ 15k parameters;
  - a GRU is the cheapest gated RNN, but TFLite Micro may need it unrolled.
- **svdb (G6, `--extra-svdb`, `src/svdb.py`)**:
  - lead ECG1, resampled 128 -> 360 Hz, then the same pipeline;
  - added to TRAINING only, never to DS1-val or DS2 (asserted and tested);
  - legitimate inter-patient data, but it changes the comparison with other papers, so results are
    reported with and without it.

## Assumptions

1. **Transitions**: only after blocks 1-3 (pools 4, 4, 2), giving 33 steps (the prompt's "about 34").
   Guo's own sequence lengths are inconsistent.
2. **Layers per block**: 4 (the text and Table 3 disagree on 4 vs 5).
3. **GRU depth**: 2 (Guo: 1; G4 tests it).
4. **Faithful G1**:
   - 10-s windows centred on each beat (sliding beat by beat);
   - ties between non-N classes in the window rule go to the lowest AAMI index;
   - standardisation uses DS1-TRAIN statistics (`standardise: per_set` = Guo's literal per-set
     statistics);
   - the 7-point moving average at 180 Hz is applied as 14 points at 360 Hz before resampling;
   - the capped balanced sampler with plain CE stands in for Guo's "balanced DS1".

## Ablations (same seeds and split)

| name | change |
|---|---|
| G1_faithful | 180 Hz, 10-s windows, window labels, no RR, 1 GRU layer, Adam 5e-4, batch 50, patience 50 on val loss. Scored per window (as the paper) AND per beat (`ds2_per_window` in the extra metrics) |
| G2_bigru | bidirectional GRU (cross-reference paper6) |
| G3_last | last hidden state instead of attention pooling |
| G4_d1 / d3 / u32 / u128 | GRU depth 1 / 3; units 32 / 128 |
| G5_single | single head (no CNN-softmax branch) |
| G6_svdb | svdb added to training |
| G7_norr | no RR features |
| G8_tiny | tiny vs cloud |
| C_720 / C_1800 | context 720 / 1800 samples |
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
cd HasanML/paper8
python -m pip install -r requirements.txt          # GPU: install the CUDA torch build first
python -m pytest -q tests/test_pipeline.py -p no:cacheprovider     # unit tests (synthetic data only)
python -m src.run_experiment --prepare-only        # data + beat counts + RR sanity check
python -m src.run_experiment --quick               # smoke test: 2 records/split, 2 epochs, every code path
python -m src.run_experiment                       # DEFAULT, seeds 0-4 + teacher export
python -m src.run_experiment --seeds 0 --ablations G3,G5 --no-distill   # a subset first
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
%cd /content/drive/MyDrive/HasanML/paper8             # copy the folder there first
!pip install -q -r requirements.txt                # keeps Colab's torch
!python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='data/mitdb')"
!python -m src.run_experiment --quick --out-dir /content/drive/MyDrive/HasanML/paper8/results_quick
!python -m src.run_experiment --out-dir /content/drive/MyDrive/HasanML/paper8/results
```

- A disconnect is harmless: rerun the same command and it resumes from the checkpoints.
- Every `src/*.py` file uses `# %%` cell markers and falls back to `Path.cwd()` when `__file__` is
  undefined.

## Code layout

- **Shared core**, identical in paper5-paper10 (copied, not imported across folders):
  - `data.py`, `rr.py`, `preprocess.py`, `augment.py`, `beatdata.py`;
  - `losses.py`, `train.py`, `calibrate.py`, `metrics.py`;
  - `distill_export.py`, `runner.py`.
- **Paper-specific**: `model.py` (DenseNet1D, AttnPool, DenseGRU), `faithful.py` (window labels, standardisation), `svdb.py`, `run_experiment.py`.
- **Tests**: `tests/test_pipeline.py` has the paper-specific tests followed by the shared leakage and
  metric tests.

## Status

**Code only.** Nothing in this folder has been trained or evaluated yet, and no result is reported. The
unit tests are written but have not been run. The beat counts and the RR sanity check above come from
the identical pipeline in paper11. The Results section will be filled from `results/results_summary.md`
(numbers computed by the code) after the GPU runs.

## Results

Not run yet (see Status).
