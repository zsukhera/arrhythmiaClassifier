# Teacher card: paper11 seq2seq (DEFAULT)

- Seeds: [0, 1, 2, 3, 4] (logit average), free-running greedy, central windows (L = 16).
- DS1-val free-running macro-F1 (N,S,V,F): 49.41; all-K macro-F1 39.53; acc 90.40 (all-N 85.38).
- DS1-val Se/PPV S: 22.77 / 31.21; V: 86.92 / 66.71.
- Temperature T_cal = 1.176 (DS1-val NLL); ECE 0.0181 → 0.0226.
- Params 1,682,821; fp32 6.42 MB, fp16 3.21 MB; FLOPs/beat 1.02e+07 (thop module MACs x2; attention bmm/softmax not counted).
- CPU latency, 30-s strip (~36 beats, 4 windows, 4 threads): 4.7 ms, 0.13 ms/beat. GPU: 83544 window-beats/s.
- Export check: {"n_sequences": 10, "onnx_max_abs_diff": 2.384185791015625e-06, "onnx_argmax_agree": 1.0, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, onnx/encoder.onnx + onnx/decoder_step.onnx, seq2seq_seed*.ts.
- DS1-train rows are training-set fits (over-confident); DS1-val rows are held-out patients.
- Teacher choice across paper3-paper11 is by DS1-val macro-F1 (S and V weighted), never by DS2.
