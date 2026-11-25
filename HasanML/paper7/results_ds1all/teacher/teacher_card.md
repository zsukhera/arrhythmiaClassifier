# Teacher card: paper7 LSTM (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 58.97; all-K macro-F1 58.97; acc 84.45 (all-N 90.65).
- DS1-val Se/PPV S: 51.38 / 8.39; V: 87.06 / 60.00.
- T_cal = 1.364 (DS1-val NLL); ECE 0.0614 → 0.0343.
- Params 352,643; fp32 1377.5 KB; int8 est. 353.9 KB; FLOPs/beat 4.43e+07 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 0.74 ms/beat; GPU 21126 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 1.1920928955078125e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- all_ds1 protocol: soft labels are refit-ensemble fits on all DS1 (training data, over-confident); 'DS1-val' numbers, T and ECE come from the CV out-of-fold logits (held-out patients).
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
