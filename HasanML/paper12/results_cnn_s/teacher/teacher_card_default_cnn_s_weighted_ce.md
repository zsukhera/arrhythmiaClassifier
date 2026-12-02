# Teacher card: default_cnn_s_weighted_ce

- Seeds [0, 1, 2, 3, 4] (5-seed logit average = DEFAULT teacher). E* = 4 (median fold best epoch).
- DS1 out-of-fold (held-out patients) macro-F1 N,S,V 63.63 ± 1.00, Se_S 61.19 ± 4.76, PPV_S 32.89 ± 6.20, Se_V 85.70 ± 3.92, PPV_V 41.05 ± 3.34.
- Ensemble OOF macro-F1 63.96.
- DS2 (comparison only): macro-F1 72.00 ± 2.00, Se_S 60.01 ± 10.32, PPV_S 33.37 ± 2.29; ensemble 72.40.
- T_cal = 1.602 (fit on DS1 OOF NLL). ECE 0.0584 -> 0.0269, NLL 0.3819 -> 0.3315.
- DS2 ECE 0.0104 -> 0.0685, NLL 0.2283 -> 0.2662.
- Params 21763, FLOPs/beat 3175808 (Conv1D + Dense MACs x 2), CPU latency 6.129162140423432 ms/beat (batch 1), ONNX {'path': 'model_default_cnn_s_weighted_ce_s0.onnx', 'max_abs_diff': 0.006560325622558594}.
- Gate: TEACHER GATE default_cnn_s_weighted_ce: OOF macro-F1 63.63 vs S0 57.32 (delta +6.31, need >= 1.0) -> PASS
- Soft labels: DS1 rows = OUT-OF-FOLD (teacher never saw the patient); DS2 rows = full teacher.
