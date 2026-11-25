# Teacher card: paper11 seq2seq (DEFAULT)

- Seeds: [0, 1, 2, 3, 4] (logit average), free-running greedy, central windows (L = 16).
- DS1-val free-running macro-F1 (N,S,V,F): 70.63; all-K macro-F1 70.63; acc 91.66 (all-N 90.65).
- DS1-val Se/PPV S: 55.93 / 43.89; V: 92.82 / 52.56.
- Temperature T_cal = 2.000 (DS1-val NLL); ECE 0.0607 → 0.0212.
- Params 1,682,531; fp32 6.42 MB, fp16 3.21 MB; FLOPs/beat 1.02e+07 (thop module MACs x2; attention bmm/softmax not counted).
- CPU latency, 30-s strip (~36 beats, 4 windows, 4 threads): 4.7 ms, 0.13 ms/beat. GPU: 227357 window-beats/s.
- Export check: {"n_sequences": 10, "onnx_max_abs_diff": 4.291534423828125e-06, "onnx_argmax_agree": 1.0, "torchscript_max_abs_diff": 0.0}
- Files: soft_labels_T{1,2,4}.npy + beat_index.csv (DS1 train+val), *_ds2 (analysis only), logits_*.npy, onnx/encoder.onnx + onnx/decoder_step.onnx, seq2seq_seed*.ts.
- all_ds1 protocol: soft labels are refit-ensemble fits on all DS1 (training data, over-confident); 'DS1-val' numbers, T and ECE come from the CV out-of-fold logits (held-out patients).
- Teacher choice across paper3-paper11 is by DS1-val macro-F1 (S and V weighted), never by DS2.
