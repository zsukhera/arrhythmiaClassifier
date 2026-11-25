# Teacher card: paper5 MultiLevelRNN (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 52.16; all-K macro-F1 41.73; acc 89.94 (all-N 85.38).
- DS1-val Se/PPV S: 37.23 / 40.44; V: 89.15 / 64.45.
- T_cal = 1.040 (DS1-val NLL); ECE 0.0271 → 0.0297.
- Params 153,381; fp32 599.1 KB; int8 est. 154.9 KB; FLOPs/beat 2.63e+07 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 1.20 ms/beat; GPU 21292 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 3.2186508178710938e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients.
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
