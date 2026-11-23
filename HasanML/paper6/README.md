# paper6: Bidirectional RNN beat-sequence tagger (CNN + BiLSTM)

Adapted from:

> S. Mousavi, F. Afghah, "Inter- and Intra-Patient ECG Heartbeat Classification for Arrhythmia Detection:
> A Sequence to Sequence Deep Learning Approach," *Proc. IEEE ICASSP 2019*, pp. 1308-1312,
> arXiv:1812.07421.

Split: P. de Chazal, M. O'Dwyer, R. B. Reilly, *IEEE TBME* 51(7):1196-1206, 2004.

## Honesty note and gaps

- **What the paper describes** (full text verified 2026-11-21):
  - MLII at 360 Hz, scaled to [0, 1] with no filtering; beats resampled to 280 samples.
  - A per-beat CNN with 32 -> 64 -> 128 filters. The text says kernel 2 and the figure says 10/5/3;
    10/5/3 is our DEFAULT.
  - A bidirectional RNN encoder, and an LSTM decoder fed the previous label (<GO> first).
  - RMSProp lr 1e-3, batch 20, 300 epochs, SMOTE on DS1.
- **Its DS2 numbers**: "accuracy" 99.53 %; N Se 99.68 / PPV 99.55; S Se 88.94 / PPV 92.57; V Se 99.94 /
  PPV 99.50.
- **The 99.53 % is NOT plain accuracy.** The paper's Eq. 7 is a per-class one-vs-rest accuracy.
  - `summary_lines()` recomputes it from the paper's own counts: e = 346 errors in 49,248 DS2 beats.
  - That gives **plain accuracy 99.30 %** and 1 - 2e/3 = **99.53 %**, which is the reported number.
  - Compare our OvR accuracy with it, not our plain accuracy.
- **Not given in the paper**: no F1 (micro or macro), no F results, no sequence length, depth or width,
  and no validation set (300 fixed epochs; DS2 may have guided the choices). These are filled in as
  ASSUMPTIONS, with patient-wise validation.
- **Closest anchor**: no other verified DS1/DS2 BiRNN paper reports macro- and micro-F1, so this remains
  the closest valid anchor.
- **paper6 vs paper11**: paper11 (seq2seq) studies the decoder in depth and was built first. paper6's
  DEFAULT is the encoder-only tagger, and the paper-faithful decoder is ablation M here.

## Model (`src/model.py`)

```
window: L = 11 beats (5 before, the beat, 5 after), each 280 samples (mid previous RR -> mid next RR) + 6 RR
BeatCNN (shared): Conv(1->32,k10)-BN-ReLU-Pool2 -> Conv(32->64,k5)-BN-ReLU-Pool2 -> Conv(64->128,k3)-BN-ReLU
                  -> GAP (128) ; [128 ; RR] -> Linear(134 -> 128) -> ReLU
Encoder: 2 stacked BiLSTM layers, 128 per direction, dropout 0.2
Head per position: Linear(256 -> 64) -> ReLU -> dropout 0.3 -> Linear(64 -> K)
```

- **Size**: **729,093 parameters** (5-class).
- **Why bidirectional**: an S beat is premature (visible before it) and a V beat is followed by a
  compensatory pause (visible after it).
- **Loss**: computed on all 11 positions, with the centre weighted 2×.
- **Training windows**: every DS1-train beat is the centre of one window (stride 1). The capped sampler
  works on the centre label.
- **Test**: each beat is read from the window centred on it (DEFAULT, exactly one prediction per beat in
  beat_index order). `E_average` averages the softmax over every window holding the beat.
- **Latency**: with 5 beats of look-ahead, a label is ready ~4-5 s after the beat. That is fine for cloud
  monitoring; B7 shows the cost of removing the look-ahead.
- **M, paper-faithful seq2seq** (`--decoder lstm`):
  - The BiLSTM final states initialise an LSTM decoder that writes one label per beat.
  - Training uses teacher forcing with p_tf decaying 1.0 -> 0.0; otherwise the decoder gets its own
    previous argmax.
  - Test uses greedy decoding, always on its own predictions; the true labels are never fed (tested).
  - Optimiser: RMSProp lr 1e-3, batch 20, ≤ 300 epochs, with our patient-wise early stopping.
- **B5, SMOTE** (`src/smote.py`), only in the learned embedding space of DS1-train windows (asserted):
  - Phase 1 trains with plain CE.
  - Phase 2 freezes the CNN, runs SMOTE (k = 5) on the flattened window embeddings by centre label, and
    retrains the sequence part.

## Assumptions

1. **Sequence length**: L = 11. **Encoder**: depth 2, 128 units per direction.
2. **Beat cut**: midpoint of the previous RR to midpoint of the next RR, resampled to 280. W_fixed256 is
   the fixed 90/166 window.
3. **CNN kernels**: 10/5/3 (paper figure); K_kernel2 = 2/2/2 (paper text).
4. **Additions**: BN (N_nobn removes it) and the RR features (B6 removes them).
5. **M decoder input**: the label embedding only (paper); `decoder_input: label+enc` adds h_t.
6. **B5 SMOTE target**: each minority class is raised to 25 % of the majority count. Full balancing would
   mean ~24k synthetic S windows built from 149 real S beats.
7. **B7 causal**: 10 previous beats + current, a unidirectional LSTM (hidden 256), post-RR removed, and the
   beat window ends at R + pre/2.

## Ablations (same seeds and split; the paper metric (OvR accuracy) is shown next to plain accuracy in every table)

| name | change |
|---|---|
| B1_uni | unidirectional LSTM, same total hidden size (256): the key test of bidirectionality |
| B2_rnn / B2_gru | vanilla tanh BiRNN (the paper's wording) / BiGRU |
| B3_L1 / L3 / L5 / L21 | sequence length 1 (per-beat CNN only) / 3 / 5 / 21 |
| B4_d1 / d3 | BiLSTM depth 1 / 3 |
| B5_smote | SMOTE on DS1-train embeddings instead of focal loss |
| B6_norr | no RR features (the paper used none) |
| B7_causal | 10 previous + current, unidirectional, no look-ahead |
| M_seq2seq | paper-faithful seq2seq decoder |
| E_average | softmax average over all windows (eval only) |
| P_paperprep / W_fixed256 / N_nobn / K_kernel2 | no filter + [0,1] / 256 fixed window / no BN / kernel 2 |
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
cd HasanML/paper6
python -m pip install -r requirements.txt          # GPU: install the CUDA torch build first
python -m pytest -q tests/test_pipeline.py -p no:cacheprovider     # unit tests (synthetic data only)
python -m src.run_experiment --prepare-only        # data + beat counts + RR sanity check
python -m src.run_experiment --quick               # smoke test: 2 records/split, 2 epochs, every code path
python -m src.run_experiment                       # DEFAULT, seeds 0-4 + teacher export
python -m src.run_experiment --seeds 0 --ablations B1,M --no-distill   # a subset first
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
%cd /content/drive/MyDrive/HasanML/paper6             # copy the folder there first
!pip install -q -r requirements.txt                # keeps Colab's torch
!python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='data/mitdb')"
!python -m src.run_experiment --quick --out-dir /content/drive/MyDrive/HasanML/paper6/results_quick
!python -m src.run_experiment --out-dir /content/drive/MyDrive/HasanML/paper6/results
```

- A disconnect is harmless: rerun the same command and it resumes from the checkpoints.
- Every `src/*.py` file uses `# %%` cell markers and falls back to `Path.cwd()` when `__file__` is
  undefined.

## Code layout

- **Shared core**, identical in paper5-paper10 (copied, not imported across folders):
  - `data.py`, `rr.py`, `preprocess.py`, `augment.py`, `beatdata.py`;
  - `losses.py`, `train.py`, `calibrate.py`, `metrics.py`;
  - `distill_export.py`, `runner.py`.
- **Paper-specific**: `model.py` (BeatCNN, BiRNNTagger, LabelDecoder), `smote.py`, `run_experiment.py`.
- **Tests**: `tests/test_pipeline.py` has the paper-specific tests followed by the shared leakage and
  metric tests.

## Status

**Code only.** Nothing in this folder has been trained or evaluated yet, and no result is reported. The
unit tests are written but have not been run. The beat counts and the RR sanity check above come from
the identical pipeline in paper11. The Results section will be filled from `results/results_summary.md`
(numbers computed by the code) after the GPU runs.

## Results

Not run yet (see Status).
