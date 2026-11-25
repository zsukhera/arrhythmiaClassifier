# Teacher card: paper8 DenseGRU (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 46.82; all-K macro-F1 37.46; acc 88.23 (all-N 85.38).
- DS1-val Se/PPV S: 22.26 / 23.20; V: 84.65 / 60.61.
- T_cal = 1.076 (DS1-val NLL); ECE 0.0171 → 0.0152.
- Params 745,009; fp32 2910.2 KB; int8 est. 734.5 KB; FLOPs/beat 3.12e+08 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 3.47 ms/beat; GPU 6689 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 2.384185791015625e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients.
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
