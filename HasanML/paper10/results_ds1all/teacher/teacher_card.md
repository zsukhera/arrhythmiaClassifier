# Teacher card: paper10 SimpleKAN (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 63.09; all-K macro-F1 63.09; acc 92.25 (all-N 90.65).
- DS1-val Se/PPV S: 26.27 / 18.83; V: 87.06 / 60.14.
- T_cal = 1.058 (DS1-val NLL); ECE 0.0183 → 0.0297.
- Params 26,752; fp32 104.5 KB; int8 est. 26.7 KB; FLOPs/beat 384 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 0.65 ms/beat; GPU 247190 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 7.152557373046875e-07, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- all_ds1 protocol: soft labels are refit-ensemble fits on all DS1 (training data, over-confident); 'DS1-val' numbers, T and ECE come from the CV out-of-fold logits (held-out patients).
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
