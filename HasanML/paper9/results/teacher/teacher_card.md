# Teacher card: paper9 CNNTransformer (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 47.94; all-K macro-F1 38.35; acc 85.88 (all-N 85.38).
- DS1-val Se/PPV S: 31.57 / 34.48; V: 96.20 / 50.29.
- T_cal = 1.227 (DS1-val NLL); ECE 0.0667 → 0.0732.
- Params 252,977; fp32 988.2 KB; int8 est. 253.0 KB; FLOPs/beat 1.91e+07 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 0.49 ms/beat; GPU 100660 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 4.291534423828125e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients.
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
