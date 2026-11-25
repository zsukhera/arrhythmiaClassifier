# Teacher card: paper8 DenseGRU (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 70.65; all-K macro-F1 70.65; acc 92.98 (all-N 90.65).
- DS1-val Se/PPV S: 55.08 / 35.23; V: 88.65 / 61.36.
- T_cal = 1.103 (DS1-val NLL); ECE 0.0266 → 0.0288.
- Params 744,239; fp32 2907.2 KB; int8 est. 733.7 KB; FLOPs/beat 3.12e+08 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 3.48 ms/beat; GPU 5684 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 1.9073486328125e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- all_ds1 protocol: soft labels are refit-ensemble fits on all DS1 (training data, over-confident); 'DS1-val' numbers, T and ECE come from the CV out-of-fold logits (held-out patients).
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
