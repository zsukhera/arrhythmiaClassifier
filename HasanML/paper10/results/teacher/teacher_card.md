# Teacher card: paper10 SimpleKAN (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 43.75; all-K macro-F1 35.00; acc 83.81 (all-N 85.38).
- DS1-val Se/PPV S: 29.94 / 27.71; V: 72.24 / 44.20.
- T_cal = 1.185 (DS1-val NLL); ECE 0.0692 → 0.0556.
- Params 27,200; fp32 106.2 KB; int8 est. 27.1 KB; FLOPs/beat 384 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 0.65 ms/beat; GPU 249292 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 2.1457672119140625e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients.
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
