# paper6 BiRNN tagger summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

**Protocol all_ds1.** E* = median best epoch count of a patient-grouped K-fold CV over all DS1 records (seed 0, early stopping on the held-out fold); every seed is then refitted on ALL DS1 records for exactly E* epochs (same lr schedule, last weights). The 'DS1-val' columns below are the CV's out-of-fold DS1 predictions (held-out patients, identical for every seed, so their std is 0); temperature, binary threshold and offsets are fitted on them. DS2 is evaluated once.

| config | E* | fold best epochs | fold sel F1 (mean ± std) | OOF DS1 sel F1 |
|---|---|---|---|---|
| DEFAULT | 15 | [5, 42, 15, 31, 10] | 72.07 ± 13.02 | 66.79 |

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 728963 | 66.79 ± 0.00 | 40.47 ± 0.00 | 31.36 ± 0.00 | 91.82 ± 0.00 | 55.76 ± 0.00 | 66.79 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 92.65 ± 2.79 | 89.74 ± 0.00 | 95.10 ± 1.86 | 92.65 ± 2.79 | 67.74 ± 1.52 | n/a | 67.74 ± 1.52 | 92.80 ± 1.53 | 0.63 ± 0.07 | 20.76 ± 6.90 | 23.57 ± 7.34 | 85.17 ± 2.49 | 88.56 ± 3.58 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 94.16 | 89.74 | 96.11 | 94.16 | 69.13 | n/a | 69.13 | 18.62 | 27.63 | 85.22 | 91.17 | 0.0349 → 0.0348 (T=2.19) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.944 | 95.35 | 56.21 | 97.30 | 71.25 | 99.82 | 84.36 | 95.35 | 94.69 | 71.92 |

## Consistency check of Mousavi & Afghah's DS2 numbers (computed)

Their Se give e = 346 errors in 49,248 beats: plain accuracy 99.30 %, one-vs-rest 1 - 2e/3 = 99.53 % (= their reported 99.53). Implied N,S,V macro-F1 from their Se/PPV: 96.68. Compare our OvR accuracy with their 99.53, never our plain accuracy.

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| Mousavi & Afghah 2019 seq2seq (reported, not reproduced) | 3-class N,S,V | "ACC" 99.53 (OvR; plain <= ~99.3) | not reported | 88.94 | 92.57 | 99.94 | ICASSP 2019 Table III |
