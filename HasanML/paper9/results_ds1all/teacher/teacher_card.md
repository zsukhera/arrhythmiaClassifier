# Teacher card: paper9 CNNTransformer (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 83.53; all-K macro-F1 83.53; acc 97.06 (all-N 90.65).
- DS1-val Se/PPV S: 59.32 / 75.07; V: 83.32 / 88.43.
- T_cal = 0.324 (DS1-val NLL); ECE 0.1873 → 0.0122.
- Params 252,847; fp32 987.7 KB; int8 est. 252.8 KB; FLOPs/beat 1.91e+07 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 0.39 ms/beat; GPU 98374 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 3.6954879760742188e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- all_ds1 protocol: soft labels are refit-ensemble fits on all DS1 (training data, over-confident); 'DS1-val' numbers, T and ECE come from the CV out-of-fold logits (held-out patients).
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
