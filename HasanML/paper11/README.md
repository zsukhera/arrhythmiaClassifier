# paper11: Seq2Seq beat-sequence classifier (CNN + BiLSTM encoder, attention LSTM decoder)

Adapted from:

> S. Mousavi, F. Afghah, "Inter- and Intra-Patient ECG Heartbeat Classification for Arrhythmia
> Detection: A Sequence to Sequence Deep Learning Approach," *Proc. IEEE ICASSP 2019*, pp. 1308-1312,
> arXiv:1812.07421. https://arxiv.org/pdf/1812.07421

Split: P. de Chazal, M. O'Dwyer, R. B. Reilly, "Automatic classification of heartbeats using ECG
morphology and heartbeat interval features," *IEEE TBME* 51(7):1196-1206, 2004.
Scheduled sampling: S. Bengio et al., NeurIPS 2015. Distillation: G. Hinton et al., arXiv:1503.02531.

The model reads a window of **L = 16 consecutive beats of one record**. A shared CNN embeds each beat,
a BiLSTM reads the whole window, and an LSTM decoder writes one AAMI label per beat. Each decoder step
sees the label it wrote for the previous beat. The motivation is rhythm context: a premature beat
followed by a pause, bigeminy, or V couplets separate S and V from N. The decoder can also learn
which label sequences are plausible.

This is the **cloud model** and a teacher candidate for the ESP32 student (paper3). It is **not** for
the ESP32: the decoder runs step by step and needs look-ahead beats. With L = 16 and central scoring,
a beat's label is ready only after up to ~8 following beats (6-7 s). That is fine for cloud monitoring
of uploaded strips. Ablation Q11 is the online (causal) alternative.

Results: see [Results](#results) and `results/results_summary.md`. Every number for our models there
is computed by the code.

---

## What the paper says vs what is implemented

| Item | Mousavi & Afghah 2019 | paper11 DEFAULT | Ablation |
|---|---|---|---|
| Lead / rate | MLII, 360 Hz | MLII (by name; 114 has swapped leads), 360 Hz | |
| Filtering | none | band-pass 0.5-40 Hz, Butterworth 4, zero phase | Q9: none |
| Scaling | signal to [0, 1] | per-beat z-score | Q9: per-beat [0, 1] min-max |
| Beat window | cut around R, resized to 280 | mid previous RR → mid next RR, resampled to 280 (**ASSUMPTION**, = paper6) | W_fixed256: 90 before / 166 after R |
| Beat CNN | 3 conv, 32/64/128, ReLU, stride 1, max-pool 2 after conv1/2; text: kernel 2, figure: 10/5/3 | 10/5/3 + BN + global avg pool | Q10: kernel 2 |
| RR features | none | 6 RR ratios concatenated to the CNN output | Q8: none |
| Encoder | "BiRNN", tanh-RNN equations; depth/width not given | 2-layer BiLSTM, 128/direction, dropout 0.2 (**ASSUMPTION**) | Q5: BiGRU / tanh BiRNN / Transformer |
| Decoder init | encoder's last hidden state | tanh(Linear([h_fwd_final; h_bwd_final])) | |
| Decoder input | target shifted by one, `<GO>` first | [emb(y_{t-1}); e_t; context_{t-1}]: e_t is an **ASSUMPTION** | |
| Attention | **none** | additive (Bahdanau) + learned location prior b(\|i−t\|), **our addition** | Q2: none / dot |
| Test-time decoder input | **not stated** | model's own previous prediction (free-running, greedy) | Q4: beam 5 |
| Training input | shifted true target (TF = 1) | scheduled sampling, p_tf 1.0 → 0.25 over 60 % of epochs | Q1: TF = 1 / TF = 0 |
| Sequence length | "max time", **not given** | L = 16 (**ASSUMPTION**) | Q3: 4, 8, 32 |
| Optimiser | RMSProp lr 1e-3, batch 20, 300 epochs | AdamW lr 1e-3, wd 1e-2, cosine, 3 warm-up, batch 32 windows, ≤ 100 epochs | Q6: RMSProp, batch 20, TF = 1 |
| Imbalance | SMOTE on DS1 | focal loss (γ = 2, sqrt inverse-frequency α) + sequence-level balanced sampler; **no SMOTE** | L_wce, L_ce |
| Validation / stopping | none described | patient-wise DS1-val (records ≥ 200), early stopping on **free-running** macro-F1 | |
| Labels | N, S, V (F, Q "-") | 5 classes N, S, V, F, Q (`--classes 4/3`, `--task binary`) | |

Sequence labeller baseline **S0** (`--decoder none`): the same CNN + BiLSTM with a per-position
softmax and no decoder (paper6's default tagger). **S1** (`--decoder crf`) adds a linear-chain CRF
(own implementation, Viterbi at test). It models label transitions like the decoder, without
exposure bias.

**Why no SMOTE.** The paper oversampled DS1 with SMOTE. Interpolating whole beat sequences between
patients is ill-defined, and it would leak morphology between patients. The class imbalance is handled
by the focal loss and a sequence-level sampler instead.

---

## Gaps in the source paper (and how they are handled)

- **The reported 99.53 % is not plain accuracy.** The paper's Eq. 7 is a per-class one-vs-rest
  accuracy, and it is mistyped. `src/run_experiment.py::mousavi_consistency()` recomputes it from the
  paper's own numbers:
  - DS2 counts N 44,196 / S 1,836 / V 3,216 and the reported Se give 346 errors in 49,248 beats.
  - Plain accuracy is therefore **99.30 %**.
  - The one-vs-rest mean 1 − 2e/K with K = 3 is **99.53 %**, exactly the reported "ACC".
  - So we compare our **OvR accuracy** to their 99.53, never our plain accuracy.
- **Their DS2 numbers are far above every other inter-patient paper.** Published S Se is usually
  65-89 %. The paper has no validation set and trained a fixed 300 epochs, so DS2 may have guided the
  choices. Their row is an **upper reference, not a target**.
- **No F1 of any kind, no F or Q results, no sequence length, depth or width.** These are filled in as
  ASSUMPTIONS (listed below), and validation is patient-wise.
- **No other verified DS1/DS2 seq2seq paper reports macro- and micro-F1**, so this remains the closest
  valid anchor.
- **Micro-F1 = plain accuracy.** For single-label multiclass data, micro-F1 equals plain accuracy
  (every error is one FP and one FN).
  - `metrics.full_metrics` computes it independently with `sklearn.f1_score(average="micro")` and
    asserts equality to 1e-9.
  - Most papers do not report micro-F1. When a paper's "accuracy" is higher than its micro-F1 could
    be, that accuracy is the one-vs-rest mean, not plain accuracy.

## Assumptions (details the paper does not give)

1. **Beat window**: midpoint of the previous RR to midpoint of the next RR, resampled to 280 samples
   by linear interpolation; record edges are edge-padded.
2. **Per-beat [0, 1] min-max for Q9**: the paper scales "the signal". Doing it per beat keeps it
   local; no record or global statistics are used.
3. **Encoder**: 2 layers, 128 units per direction, dropout 0.2.
4. **Decoder step input**: also receives the current beat's embedding e_t, so step t knows which beat
   it labels.
5. **L = 16 beats**. Training windows use stride 4 with a random offset per epoch. Evaluation windows
   use stride 8 and central scoring (positions 4-11).
6. **Excluded-class beats** (e.g. Q with `--classes 4`) stay in the window and are masked out of loss
   and metrics.
   - During teacher forcing the decoder is fed `<UNK>` for them.
   - At inference, the decoder is fed its own prediction. Knowing that a beat is "excluded" would leak
     its label.
7. **Model selection** uses macro-F1 over **N, S, V, F**. Q has 6 beats in DS1-val, so its F1 is noise.
8. **Sampler**: each training window is weighted by the **inverse beat frequency of the rarest class
   it contains**. The expected share of windows containing S, V, F, Q is capped at 40 / 40 / 5 / 2 %.
   - S and V caps are from the spec; F and Q caps are ours, because DS1-train has 13 F and 2 Q beats.
   - Effect on DS1-train: S-containing windows go 5.5 % → 40 %, V 24 % → 40 %. S's share of trained
     beats rises from 0.6 % to 3.9 %.
9. **Scheduled sampling** samples the fed-back label from the softmax (Gumbel-max) and detaches it.
10. **S1 loss** = CRF NLL + focal loss on the emissions, so the class weighting is kept.
    Excluded-class beats are marginalised in the CRF.
11. **Causal variant (Q11)**:
    - unidirectional encoder (hidden 256);
    - attention restricted to i ≤ t;
    - decoder initial state = zeros, because the final encoder state sees the future;
    - beat window [R − pre/2, R + pre/2];
    - RR inputs limited to pre/local and pre/global (the other four need the next R peak);
    - each beat scored at its latest position in a window.
12. **Plain decoder (Q2 "none")** keeps e_t in the input and h_t in the output layer and drops only the
    attention context.
13. **Soft labels**: averaged logits / (T_cal · T), with T_cal fitted on DS1-val.

---

## Data, split, leakage control

- MIT-BIH Arrhythmia DB (`mitdb`), 48 records. Paced records 102, 104, 107, 217 are excluded.
- Only beat annotations are kept: N L R e j | A a J S | V E | F | / f Q.
- **de Chazal DS1 → DS2** at patient level.
  - DS1-train = DS1 records < 200; DS1-val = DS1 records ≥ 200 (identical to paper3/paper4).
  - Hyper-parameter search (`--search`): 5-fold GroupKFold over DS1 records, balanced so that every
    fold has S and V beats (`data.grouped_folds`).
- **Data**: `data.py` looks for an existing copy before downloading. It checks `data/mitdb/`, then
  `datasets/mitbih/mitdb/` and `../paper{3,4,6}/data/mitdb/`, and copies from the first hit.
  - It calls `wfdb.dl_database("mitdb")` only if nothing is found. physionet.org is blocked in the
    Claude sandbox, so a failed download prints how to fix it by hand.

Beat counts (`results/beat_counts.md`):

```
split             N       S       V       F       Q  masked   total
ds1_train    23,932     149   1,234      13       2       0  25,330
ds1_val      21,934     795   2,554     402       6       0  25,691
ds2          44,259   1,837   3,221     388       7       0  49,712
```

DS1-train holds only **149 S beats**. 6 of its 12 records have ≤ 4 S beats. This is the known weakness
of the records-< 200 split (paper4 documented it too). It is kept so that all models are compared on
identical patients.

**Leakage rules** (each is asserted in `tests/test_pipeline.py`):

- Records are assigned to splits before any window is built, and a window never crosses a record.
- Every window carries its record id. The three record sets are disjoint, so no window overlaps
  across splits.
- Class weights and sampler weights come from DS1-train beats only. Normalisation is per beat
  (nothing is fitted).
- Temperature, binary threshold and logit offsets are fitted on DS1-val only.
- DS2 is evaluated once per frozen configuration and is never used for selection or stopping.

**RR sanity check** (LightGBM, 6 RR ratios only, DS1-train → DS1-val): accuracy **86.8 %**,
S recall **45.9 %**, V recall 51.4 % (`results/rr_sanity.json`). This is below the 90-93 % /
~60 % expected in the prompt. Checks:

- The features are value-identical to paper4's `rr.py` on all 44 records.
- The per-class medians are physiological:
  - S: pre/local 0.82, i.e. premature.
  - V: pre/local 0.73 and post/local 1.28, i.e. premature with a compensatory pause.
- The same LightGBM trained on DS1-train scores **90.0 %** plain accuracy on DS2 (diagnostic only),
  but S recall is only 15 %. paper4 found the same numbers (`paper4/results/diag_rr.txt`).

The shortfall is the S-starved DS1-train, not a feature bug, so the features were not changed.

---

## Model (src/model.py)

```
beats (B,16,280) ─ BeatCNN: Conv(1→32,k10)-BN-ReLU-Pool2 → Conv(32→64,k5)-BN-ReLU-Pool2
                            → Conv(64→128,k3)-BN-ReLU-GAP → [128 ; 6 RR] → Linear → ReLU  = e_t (128)
e (B,16,128) ─ 2-layer BiLSTM (128/dir) → h_1..h_16 (256)
bridge: s_0, c_0 = tanh(Linear([h_fwd_final ; h_bwd_final]))
decoder step t: LSTMCell([emb(y_{t-1}) 16 ; e_t 128 ; ctx_{t-1} 256] → 256)
                a_t = softmax_i(v·tanh(W_h h_i + W_s s_t) + b(|i−t|)), padded i masked → 0
                ctx_t = Σ a_{t,i} h_i ;  logits_t = MLP([s_t ; ctx_t ; h_t] → 128 → K)
```

**1,682,821 parameters** (5 classes). The spec's layer sizes give ~1.7 M, slightly above the
1-1.5 M target. Most of it is the 2-layer BiLSTM (0.66 M) and the decoder LSTMCell (0.67 M).

- **Teacher forcing / exposure bias** (`src/decode.py`):
  - With TF = 1 the decoder learns to copy the previous true label, because most beats follow a beat
    of the same class. At test time it sees its own, possibly wrong, labels and errors cascade.
  - Scheduled sampling feeds the true label with probability p_tf, otherwise the model's own sampled
    prediction (detached).
  - Inference is **always free-running**. A test checks that shuffled or all-zero true labels leave
    the outputs unchanged.
  - Validation runs **both** free-running (used for selection) and teacher-forced (diagnostic). Both
    are logged per epoch, plus the gap (`log.csv`, `results/analysis/*_tf_vs_fr_gap.png`).
- **Beam search** (Q4): batched, width 5, sum of log-probabilities. Width 1 reproduces greedy (tested).
- **Error propagation** (`src/analysis.py`, `results/analysis/`):
  - accuracy at step t given step t−1 right vs wrong;
  - per-position accuracy;
  - lengths of runs of consecutive errors.
  - S0 (no label feedback) is the control: ECG errors are correlated anyway, so only the excess over
    S0 is due to the decoder feeding its own errors back.

## Training recipe

- Loss: focal loss (γ = 2, α = sqrt inverse frequency from DS1-train), summed over unmasked positions
  and averaged per beat.
- Sampler: sequence-level balanced, as described in Assumption 8.
- Optimiser: AdamW (lr 1e-3, wd 1e-2), cosine schedule with 3 warm-up epochs, batch 32 windows
  (512 beats).
- Stopping: ≤ 100 epochs, early stopping (patience 15) on free-running DS1-val macro-F1 (N, S, V, F);
  the best weights are restored.
- Gradient clipping 1.0; mixed precision on CUDA.
- Augmentation, per beat with p = 0.5 each:
  - amplitude ×U(0.8, 1.2);
  - noise at 20-35 dB SNR;
  - 0.1-0.5 Hz baseline wander;
  - ±10-sample shift;
  - ±3 % RR jitter;
  - plus one ±3 % RR factor for the whole window (rhythm-consistent).
- Seeds 0-4: mean ± std plus a 5-seed logit-averaged ensemble.
- Compute:
  - CPU: a process pool over seeds.
  - GPU: sequential seeds; the whole dataset (~110 MB) lives on the device, so no DataLoader is needed.
- Post-hoc (DS1-val only):
  - temperature scaling, with ECE before and after;
  - optional per-class logit offsets (ablation `P_offsets`), applied inside the decoding loop because
    they also change the fed-back labels.

## Metrics (src/metrics.py)

Everything below is computed on DS1-val (free-running) and DS2:

- Accuracy and its references:
  - plain accuracy (1 − e);
  - micro-F1, asserted equal to accuracy;
  - OvR accuracy 1 − 2e/K (paper style, labelled);
  - the "predict all N" baseline.
- Per class: Se, PPV, Spe, F1, support.
- Averages and agreement:
  - macro-F1 over all K, over N, S, V, F, and over N, S, V;
  - weighted-F1;
  - Cohen's kappa.
- Confusion matrix (PNG + CSV) and AAMI EC57 gross Se / +P / FPR for S and V.
- One-vs-rest ROC-AUC and PR-AUC.
- Teacher-forced DS1-val macro-F1 next to the free-running one.
- Per-record S↔N / S↔V confusions on DS2.
- Binary: (a) a dedicated 2-unit model (`--task binary`), (b) the 5-class model collapsed,
  P(arr) = 1 − P(N). Each is reported with the threshold fitted on DS1-val and at 0.5.
- Cost: params, FLOPs (thop; the decoder loop is counted over all L steps), size fp32/fp16, CPU latency
  per 30-s strip and per beat, GPU throughput.

## Distillation outputs (results/teacher/)

- `soft_labels_T{1,2,4}.npy`: one row per DS1 beat (train + val) in `beat_index.csv` order (record,
  then R-peak sample), the same order as paper3/paper4.
  - Columns of `beat_index.csv`: `record, sample, symbol, aami_label, aami_idx, task_label, masked,
    split_part`.
  - Masked beats get a NaN row and `masked = 1`.
- `*_ds2*`: the same for DS2, for analysis only. Never train the student on them.
- The soft labels come from the 5-seed logit average of **free-running greedy** decoding, divided by
  T_cal (DS1-val).
- A seq2seq teacher's soft label for a beat depends on the labels it decoded for the beats before it.
  This is fine for distillation because the student only sees each beat's probabilities.
- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients.
- ONNX (opset 17) as two graphs, plus `distill_export.onnx_greedy()`, the Python loop that runs them:
  - `encoder.onnx`: beats, rr → e, h, s0, c0.
  - `decoder_step.onnx`: prev label, e_t, s, c, ctx, h, t → logits, s, c, ctx.
- TorchScript of the whole free-running model. ONNX and TorchScript are checked against PyTorch on 10
  DS1-val windows (tolerance 1e-4).
- `teacher_card.md`: DS1-val free-running macro-F1, S/V Se and PPV, ECE, params, latency.
- Across paper3-paper11 the teacher is chosen by DS1-val macro-F1, never by DS2.

## Cloud deployment stub (src/serve.py)

- **Input**: a WFDB record or a CSV (one lead, any rate, polyphase-resampled to 360 Hz).
- **R peaks**: from the annotations, from a CSV, or, if none are given, the wfdb XQRS detector plus
  peak correction.
- **Output**: JSON with one entry per beat (sample, label, calibrated probabilities).
- **Detected-peak evaluation**: `--eval-detected` reruns DS2 with XQRS peaks. It matches them to the
  annotations within 150 ms and reports detection Se/PPV and the metrics on matched beats. Missed beats
  count as errors in the end-to-end accuracy.
- An optional FastAPI wrapper (`make_app`) is included; nothing else depends on it.

---

## How to run

```bash
cd HasanML/paper11
bash run_paper11.sh setup              # .venv with pinned deps (CUDA torch if nvidia-smi works)
bash run_paper11.sh tests              # 21 unit tests, ~30 s
python -m src.run_experiment --quick   # smoke test: 2 records/split, 2 epochs, every code path (~5 min CPU)
python -m src.run_experiment           # DEFAULT, seeds 0-4 + teacher export
python -m src.run_experiment --seeds 0 --ablations S0,Q1,Q2 --no-distill   # a subset first
bash run_paper11.sh core               # S0, S1, Q1, Q2 x 5 seeds
bash run_paper11.sh ablations          # Q3-Q11, losses, window, offsets
python -m src.run_experiment --task binary --binary-def raw
python -m src.run_experiment --search  # Optuna, GroupKFold over DS1 only
python -m src.serve --eval-detected    # DS2 with detected R peaks
```

CLI switches:

- task: `--task {multiclass,binary}`, `--classes {3,4,5}`, `--binary-def {aami,raw}`;
- runs: `--seeds`, `--device {auto,cpu,cuda}`, `--search`, `--quick`, `--out-dir`;
- model: `--decoder {attn,plain,none,crf}`, `--attention {additive,dot,none}`,
  `--encoder {bilstm,bigru,birnn,transformer}`, `--kernel {paper,default}`, `--no-rr`, `--causal`;
- decoding and windows: `--tf-schedule {scheduled,always,never}`, `--beam`, `--seq-len`,
  `--eval-windows {central,nonoverlap,average}`, `--preproc {project,paper}`;
- ablations: `--ablations S0,S1,Q1..Q11,L,W,P|all`.

Outputs:

- `results/checkpoints/<config>/seed<k>/`: `last.pt` written every epoch, which gives automatic
  resume; `best.pt`; `log.csv`; TensorBoard if installed.
- `results/runs/<config>/`: per-seed `metrics.json`, `preds.npz`, confusion matrices, `summary.json`.
- Preprocessed beats are cached per record in `results/cache/`, so a restart skips the filtering.
- The time per epoch is printed after the first epoch.

**Compute budget.**

- DS1-train gives 6,300 training windows per epoch at stride 4, i.e. 197 batches of 32 windows.
- On a T4-class GPU, expect minutes per epoch for the DEFAULT, and several hours for all ablations ×
  5 seeds.
- On this repository's laptop CPU (i7-10610U, 4 cores, 7 GB), with two runs sharing the cores, one
  epoch takes ~5.5 min for the DEFAULT and ~3 min for S0, including free-running + teacher-forced
  DS1-val evaluation. The DEFAULT alone would take ≤ 9 h for 100 epochs. The full ablation campaign
  therefore needs a GPU.
- Start with `--seeds 0` and `--ablations S0,Q1,Q2`.

### Google Colab

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/HasanML/paper11        # copy the folder there first
!pip install -q -r requirements.txt                # keeps Colab's torch
!python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='data/mitdb')"   # physionet is reachable from Colab
!python -m src.run_experiment --quick --out-dir /content/drive/MyDrive/HasanML/paper11/results_quick
!python -m src.run_experiment --out-dir /content/drive/MyDrive/HasanML/paper11/results
```

A disconnect is harmless: rerun the same command and it resumes from `last.pt`. Every `src/*.py` file
uses `# %%` cell markers and falls back to `Path.cwd()` when `__file__` is undefined, so the files can
also be opened as notebooks.

---

## Results

(filled in from `results/results_summary.md`; see the status note there)
