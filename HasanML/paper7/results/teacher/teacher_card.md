# Teacher card: paper7 LSTM (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 42.94; all-K macro-F1 34.35; acc 85.10 (all-N 85.38).
- DS1-val Se/PPV S: 6.29 / 11.47; V: 90.33 / 59.29.
- T_cal = 1.545 (DS1-val NLL); ECE 0.0552 → 0.0399.
- Params 352,773; fp32 1378.0 KB; int8 est. 354.0 KB; FLOPs/beat 4.43e+07 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 0.57 ms/beat; GPU 31715 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 1.9073486328125e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients.
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
