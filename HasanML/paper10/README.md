# paper10: Simple KAN on beat features

Method from:

> Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljacic, T. Y. Hou, M. Tegmark,
> "KAN: Kolmogorov-Arnold Networks," *ICLR 2025*, arXiv:2404.19756.

Split: P. de Chazal, M. O'Dwyer, R. B. Reilly, *IEEE TBME* 51(7):1196-1206, 2004.

## Honesty note and gap

- **What this model is**: stacked KAN layers on a compact 42-feature vector, with no CNN and no attention.
  It isolates what a KAN contributes, compared with an MLP of the same size and with paper4's KAN-Former
  (where the KAN is only the head).
- **There is NO published KAN result on MIT-BIH DS1/DS2 with AAMI classes** (checks 2026-11-07 and
  2026-11-21; see literature/kanformer_vs_cnn.md). The closest works do not qualify:
  - **[A] Liu et al.**: the method itself (B-spline edge functions, grid extension, pruning, symbolic
    regression). Not ECG.
  - **[B] MAK-Net**, C. Zhao et al., *Sensors* 25(13):3928, 2025, doi:10.3390/s25133928: CNN + BiGRU + KAN,
    accuracy 99.80 %, F1 98.88 %. BUT it uses a 60/20/20 split of the BEATS (patients shared across sets),
    although the text calls it inter-patient. Not comparable with DS1/DS2.
  - **[C] A. Jain, A. K. Yadav**, GreenAI 2025, Springer, pp. 290-299, doi:10.1007/978-3-031-99882-9_27: a
    single-layer DenseKAN on 34 Kaggle features, 93 % (97 % with LSTM + DenseKAN). The split is not stated
    and the features are not patient-separated. Its single-layer setup is ablation K2.
- **So this is NOT a replication**:
  - the recipe and the features come from the verified inter-patient papers (Farag 2023 RR ratios;
    de Chazal 2004 / paper2 morphology);
  - the KAN comes from [A].

## Features and model (`src/features.py`, `src/kan.py`, `src/model.py`)

**Features** (per beat, 42 in total; every fitted statistic comes from DS1-train only, tested):
- **f_rr**: the 6 RR ratios.
- **f_morph**: 20 morphology features from paper2's fiducial points: QRS width, R/Q/S/P/T amplitudes,
  QRS area and energy, P strength, PR/QT/ST intervals, ST level, R/S and T/R ratios, P and T widths, QR
  and RS slopes, R-T time. Amplitudes are in units of the beat's own std.
  - paper2's `features.py` is a 57-feature set (Yakut & Dogru Bolat Table 2), not a 20-feature one. So the
    20-feature subset is **re-implemented** here.
  - It runs on paper2's `fiducials.py`, which is copied verbatim.
- **f_pca**: 16 PCA coefficients of the z-scored 256-sample beat (PCA fitted on DS1-train beats only).
- **Scaling**: standardise with DS1-train mean/std -> clip to [-3, 3] -> / 3, so every input is in
  [-1, 1]. B-spline bases are zero outside the grid; an out-of-range input would fall back to the SiLU
  base branch only.

**SimpleKAN**: KANLinear(42->32) -> LN -> tanh -> KANLinear(32->16) -> LN -> tanh -> KANLinear(16->K),
grid 5, cubic splines, range [-1, 1], SiLU base branch.
- **Size**: **17,520 parameters**. That is slightly above the 10-15k target, because each edge costs
  (grid + order + 1) = 9 × an MLP weight.
- **KANLinear**: copied from paper4's `kan.py` (efficient-kan formulation; keep the two in sync), and
  extended with:
  - per-edge activations;
  - the L1 + entropy regulariser on the spline activations (weight 1e-4);
  - grid extension 5 -> 10 at epoch 100, a least-squares refit after which the outputs change by
    < 1e-2 (tested);
  - edge masks for pruning.
- **Training overrides**: AdamW lr 1e-3, weight decay 1e-4, batch 512, ≤ 200 epochs.
  - Early stopping cannot end the run before the grid extension; model selection restarts after it.
- **ESP32 path** (K7, `--export-c`):
  - every edge function becomes a 64-entry int8 lookup table over [-1, 1] (spline + SiLU base term);
  - a numpy reference of the LUT inference is included;
  - the report covers the accuracy drop of LUT vs float on DS1-val and DS2, memory in KB and operations
    per beat;
  - TFLite Micro has no KAN op, so this LUT route is the only realistic deployment;
  - the 3-layer net has 1,936 edges × 64 B ≈ 124 KB of tables, compared against paper3's ~10 KB int8
    budget.
- **Interpretability** (K6): pruning to the smallest net within 1 point of DS1-val macro-F1.
  - `pruned_graph.json` holds the pruned graph.
  - The learned first-layer edge functions of pre/local and post/local RR are plotted, with symbolic fits
    (`kan_edge_functions_rr.png`).
  - Below 1 on the x axis means a premature beat.
- **Reference row**: LightGBM on the same features (fit on DS1-train, early stopping on DS1-val).

## Assumptions

1. **Morphology features**: the 20-feature set is defined here (see above).
2. **Between layers**: LayerNorm -> tanh. LayerNorm alone leaves ~1/3 of the activations outside the
   spline grid; `between: layernorm` is the literal option.
3. **Regulariser**: weight 1e-4 for the L1 + entropy terms; entropy weight 1.
4. **Pruning**: the same edge fraction is removed in every layer, ranked by mean |phi| on DS1-train, with
   no fine-tuning after pruning.
5. **Grid extension**: at epoch 100; the best-model tracking restarts after it.
6. **Augmentation**: none, because the features are precomputed.

## Ablations (same seeds and split)

| name | change |
|---|---|
| K1_mlp / K1_mlp_matched | MLP with the same widths (~2k params) / widened to the KAN's parameter count: the core KAN vs MLP question |
| K2_single | single KAN layer (42 -> K), as in [C] |
| K3_g3 / g8 / noext / g3_noext / g8_noext | grid 3 / 5 / 8, with and without grid extension |
| K4_raw | 256-sample beat downsampled to 64 + 6 RR (can a pure KAN learn morphology?) |
| K5_rr / rr_morph / rr_pca | feature groups (all = DEFAULT) |
| K6 (always, seed 0) | pruning + pruned graph + symbolic fits of the RR edges |
| K7 (always) | int8 LUT vs float (`lut_val` / `lut_ds2` in the extra metrics; `--export-c` writes the C tables) |
| L_wce / L_ce / O_offsets | loss ablations / logit offsets |

Even though a ~17k-parameter model is more likely a student than a teacher, the soft labels are exported
so it can be compared with the other teachers.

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
cd HasanML/paper10
python -m pip install -r requirements.txt          # GPU: install the CUDA torch build first
python -m pytest -q tests/test_pipeline.py -p no:cacheprovider     # unit tests (synthetic data only)
python -m src.run_experiment --prepare-only        # data + beat counts + RR sanity check
python -m src.run_experiment --quick               # smoke test: 2 records/split, 2 epochs, every code path
python -m src.run_experiment                       # DEFAULT, seeds 0-4 + teacher export
python -m src.run_experiment --seeds 0 --ablations K1,K2 --no-distill   # a subset first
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
%cd /content/drive/MyDrive/HasanML/paper10             # copy the folder there first
!pip install -q -r requirements.txt                # keeps Colab's torch
!python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='data/mitdb')"
!python -m src.run_experiment --quick --out-dir /content/drive/MyDrive/HasanML/paper10/results_quick
!python -m src.run_experiment --out-dir /content/drive/MyDrive/HasanML/paper10/results
```

- A disconnect is harmless: rerun the same command and it resumes from the checkpoints.
- Every `src/*.py` file uses `# %%` cell markers and falls back to `Path.cwd()` when `__file__` is
  undefined.

## Code layout

- **Shared core**, identical in paper5-paper10 (copied, not imported across folders):
  - `data.py`, `rr.py`, `preprocess.py`, `augment.py`, `beatdata.py`;
  - `losses.py`, `train.py`, `calibrate.py`, `metrics.py`;
  - `distill_export.py`, `runner.py`.
- **Paper-specific**: `kan.py`, `features.py`, `fiducials.py` (copied from paper2), `model.py` (SimpleKAN, MLP baselines), `export_lut.py`, `run_experiment.py`.
- **Tests**: `tests/test_pipeline.py` has the paper-specific tests followed by the shared leakage and
  metric tests.

## Status

**Code only.** Nothing in this folder has been trained or evaluated yet, and no result is reported. The
unit tests are written but have not been run. The beat counts and the RR sanity check above come from
the identical pipeline in paper11. The Results section will be filled from `results/results_summary.md`
(numbers computed by the code) after the GPU runs.

## Results

Not run yet (see Status).
