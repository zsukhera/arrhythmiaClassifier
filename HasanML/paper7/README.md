# paper7: LSTM, Essa & Xie replication and a DualBranchLSTM

Replicated and adapted from:

> Z. Essa, X. Xie, "An Ensemble of Deep Learning-Based Multi-Model for ECG Heartbeats Arrhythmia
> Classification," *IEEE Access* 9:103452-103464, 2021, doi:10.1109/ACCESS.2021.3098986
> (open PDF: https://cronfa.swan.ac.uk/Record/cronfa57528).

Split: P. de Chazal, M. O'Dwyer, R. B. Reilly, *IEEE TBME* 51(7):1196-1206, 2004.

## Honesty note and gaps

- **What the paper describes** (verified from the PDF 2026-11-21; the per-class numbers come from a
  partial read, so re-check them against Table 5):
  - de Chazal DS1 -> DS2, records 102/104/107/217 excluded, classes N, S, V, F (no Q);
  - median filters at 200 and 600 ms, a 35 Hz low-pass, 180-sample beats;
  - a CNN-LSTM on 5 beats (900 samples) and an RRHOS-LSTM on 8 RR + 60 HOS features;
  - per-class bagging (10 + 10 models, negatives down-sampled to 1:4), a fusion MLP, a verifier, and a
    one-vs-rest cascade.
- **Its DS2 numbers**: plain accuracy 95.81 %, kappa 0.79, average F1 71.06 %; S Se 65.51 / PPV 66.19;
  V Se 93.91 / PPV 94.55; F Se 19.33 / PPV 41.67.
  - Its 95.81 % is consistent with its own S/V numbers, i.e. a real plain accuracy.
  - It reports an average (macro) F1, which most papers omit.
- **Gaps**:
  - 4 classes only (no Q). The replication runs 4-class; our main task is 5-class.
  - No micro-F1 is reported; we compute it, and it equals plain accuracy.
  - The 90 / 10 DS1 split that trains the fusion net is not described as patient-wise. We make it
    patient-wise (whole records inside DS1-train).
  - The number of epochs and the RRHOS-LSTM width are not given.

## Models (`src/model.py`, `src/ensemble.py`, `src/hos.py`)

### Mode `essa` (replication, 4-class): `--mode essa`

- **Preprocessing**:
  - median 200/600 ms baseline removal, then a 35 Hz low-pass;
  - a per-record z-score;
  - 180-sample beats (90/90 around R).
- **CNN-LSTM**: 5 beats concatenated (900 samples) -> 3 × [Conv1d 64, k5, ReLU, MaxPool 2, dropout 0.2]
  -> 2 stacked LSTM(100) -> softmax.
- **RRHOS-LSTM**: 8 RR (pre, post, local, average and the four divided by the record's mean RR) + 60 HOS
  (5 beats × 6 segments × {skew, kurtosis}) -> LSTM(64) -> dropout 0.2 -> softmax.
- **Per class, in the order S -> V -> F** (`essa.cascade_order`):
  - **Bagging**: `--n-bags` (10) bootstrap bags, positives with replacement and negatives down-sampled to
    1:4. Each bag trains one CNN-LSTM and one RRHOS-LSTM with weighted CE (F_major / F_class), Adam lr
    1e-3, batch 256, early stopping on DS1-val loss. Bags run in a process pool on CPU.
  - **Fusion MLP**: BN, 2 × 500 ReLU, dropout 0.2, on the 2N probabilities, trained on the FUSION records;
    RMSProp lr 1e-3, batch 128.
  - **Verifier**: a CNN-LSTM with dropout 0.5.
  - A beat is called the class only if fusion AND verifier both say so (>= 0.5).
- **Cascade**: the first class that fires, otherwise N. Exactly one label per beat (tested).
- **Fusion records**: whole DS1-train records holding ~10 % of the beats and containing S and V. They
  are disjoint from the bagging records (tested).
- **Reporting**: the replication's DS2 result is put next to the paper's numbers in `results_summary.md`.

### Mode `project` (DEFAULT, 5-class): DualBranchLSTM, trained end to end

```
Branch A: 5 beats x 256 (90/166) -> per beat 3 x [Conv1d 64, k5, BN, ReLU, MaxPool 2, dropout 0.2]
          -> flatten (64 x 32) -> Linear(2048 -> 64) -> ReLU -> 2 stacked LSTM(100) -> output at the centre beat
Branch B: per beat [6 RR ratios + 12 HOS] -> LSTM(64) -> output at the centre beat
Head:     [A ; B ; centre RR] -> Linear(64) -> ReLU -> dropout 0.3 -> Linear(K)
```

- **Size**: **352,773 parameters** (cloud). **Tiny** (`--size tiny`): 16 conv filters, LSTM 32, branch B
  LSTM 16, **≤ 20k** params.
- **LSTM defaults**:
  - forget-gate bias 1.0 (b_ih[f] = 1, b_hh[f] = 0; tested on every layer), so the cell state is kept at
    the start of training;
  - orthogonal hidden weights; AdamW lr 1e-3.
- **Projection**: the Linear(2048 -> 64) is an ASSUMPTION that keeps the model at ~0.35M. Without it, the
  first LSTM layer alone has 0.86M parameters.
- **Readout caveat** (as in paper5): both LSTMs are unidirectional, so the centre outputs have not seen
  beats i+1 and i+2. `R_last` reads the last position.
- **TFLite Micro**: LSTM kernel support must be checked for the installed version. If it is missing, the
  LSTM has to be unrolled over the 5 steps into plain ops. The ESP32 port itself is paper3's job.

## Assumptions

1. **Cascade**: order S -> V -> F; both fusion and verifier must fire (>= 0.5).
2. **Fusion records**: ~10 % of DS1-train, by RECORD (patient-wise), chosen deterministically to contain
   S and V. A beat-wise split would leak patients between the two stages.
3. **Essa training**: early stopping on DS1-val loss (patience 5); ≤ 30 epochs; no augmentation.
4. **RRHOS-LSTM**: width 64; the 68 features are fed as a length-68 sequence of scalars (`flat68`;
   `beats5` is the alternative).
5. **Essa beat**: 180 samples centred on R (90/90); per-record z-score; 4th-order Butterworth for the
   35 Hz low-pass.
6. **Essa 8 RR features**: the "normalised" versions are divided by the record's mean RR.
7. **DualBranchLSTM**: the Linear(2048 -> 64) projection; readout at the centre (prompt).

## Ablations (project mode; same seeds and split)

| name | change |
|---|---|
| L1_noB / L1_noA | CNN-LSTM only / RRHOS-LSTM only |
| L2_d1 / d3 | LSTM depth 1 / 3 in branch A |
| L3_n1 / n3 / n7 | 1 / 3 / 7 beats |
| L4_nohos | no HOS features |
| L5_wce | weighted CE with the paper's F_major / F_class weights |
| L6_essa_on_project | Essa's bagging + fusion + verifier + cascade with DualBranchLSTM members |
| L7_tiny | tiny vs cloud size |
| A2_concat | Essa's literal layout (convs over the concatenated signal, LSTM over CNN steps) |
| R_last / O_offsets | read the last position / logit offsets |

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
cd HasanML/paper7
python -m pip install -r requirements.txt          # GPU: install the CUDA torch build first
python -m pytest -q tests/test_pipeline.py -p no:cacheprovider     # unit tests (synthetic data only)
python -m src.run_experiment --prepare-only        # data + beat counts + RR sanity check
python -m src.run_experiment --quick               # smoke test: 2 records/split, 2 epochs, every code path
python -m src.run_experiment                       # DEFAULT, seeds 0-4 + teacher export
python -m src.run_experiment --seeds 0 --ablations L1,L4 --no-distill   # a subset first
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
%cd /content/drive/MyDrive/HasanML/paper7             # copy the folder there first
!pip install -q -r requirements.txt                # keeps Colab's torch
!python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='data/mitdb')"
!python -m src.run_experiment --quick --out-dir /content/drive/MyDrive/HasanML/paper7/results_quick
!python -m src.run_experiment --out-dir /content/drive/MyDrive/HasanML/paper7/results
```

- A disconnect is harmless: rerun the same command and it resumes from the checkpoints.
- Every `src/*.py` file uses `# %%` cell markers and falls back to `Path.cwd()` when `__file__` is
  undefined.

## Code layout

- **Shared core**, identical in paper5-paper10 (copied, not imported across folders):
  - `data.py`, `rr.py`, `preprocess.py`, `augment.py`, `beatdata.py`;
  - `losses.py`, `train.py`, `calibrate.py`, `metrics.py`;
  - `distill_export.py`, `runner.py`.
- **Paper-specific**: `model.py` (CNN-LSTM, RRHOS-LSTM, DualBranchLSTM, tiny), `hos.py`, `ensemble.py`, `run_experiment.py`.
- **Tests**: `tests/test_pipeline.py` has the paper-specific tests followed by the shared leakage and
  metric tests.

## Status

**Code only.** Nothing in this folder has been trained or evaluated yet, and no result is reported. The
unit tests are written but have not been run. The beat counts and the RR sanity check above come from
the identical pipeline in paper11. The Results section will be filled from `results/results_summary.md`
(numbers computed by the code) after the GPU runs.

## Results

Not run yet (see Status).
