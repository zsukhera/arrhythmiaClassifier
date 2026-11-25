# Teacher card: paper6 BiRNN tagger (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 46.78; all-K macro-F1 37.43; acc 86.26 (all-N 85.38).
- DS1-val Se/PPV S: 24.91 / 38.60; V: 85.90 / 50.19.
- T_cal = 2.252 (DS1-val NLL); ECE 0.1067 → 0.0779.
- Params 729,093; fp32 2848.0 KB; int8 est. 729.6 KB; FLOPs/beat 8.3e+07 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 0.82 ms/beat; GPU 11719 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 2.384185791015625e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients.
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
