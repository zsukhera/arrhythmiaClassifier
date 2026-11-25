# Teacher card: paper6 BiRNN tagger (DEFAULT)

- Seeds [0, 1, 2, 3, 4], logit average. DS1-val macro-F1 (N,S,V,F): 66.79; all-K macro-F1 66.79; acc 91.75 (all-N 90.65).
- DS1-val Se/PPV S: 40.47 / 31.36; V: 91.82 / 55.76.
- T_cal = 2.191 (DS1-val NLL); ECE 0.0584 → 0.0322.
- Params 728,963; fp32 2847.5 KB; int8 est. 729.5 KB; FLOPs/beat 8.3e+07 (thop module MACs x2; custom einsum/bmm ops not counted).
- CPU latency (batch 1, 4 threads): 0.81 ms/beat; GPU 17186 beats/s.
- Export check (100 DS1-val beats): {"n_beats": 100, "onnx_max_abs_diff": 2.86102294921875e-06, "onnx_argmax_agree": 1.0, "tolerance": 0.0001, "onnx_ok": true, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, model.onnx, model.ts.
- all_ds1 protocol: soft labels are refit-ensemble fits on all DS1 (training data, over-confident); 'DS1-val' numbers, T and ECE come from the CV out-of-fold logits (held-out patients).
- The teacher is chosen across paper3-paper11 by DS1-val macro-F1 (S and V weighted), never by DS2.
