# Teacher card: default_cnn_l_weighted_ce

- Seeds [0, 1, 2, 3, 4] (5-seed logit average = DEFAULT teacher). E* = 13 (median fold best epoch).
- DS1 out-of-fold (held-out patients) macro-F1 N,S,V 67.38 ± 1.13, Se_S 48.90 ± 4.67, PPV_S 29.11 ± 3.99, Se_V 86.62 ± 1.51, PPV_V 58.40 ± 2.16.
- Ensemble OOF macro-F1 67.99.
- DS2 (comparison only): macro-F1 68.76 ± 5.56, Se_S 39.64 ± 17.43, PPV_S 35.09 ± 5.44; ensemble 70.11.
- T_cal = 1.944 (fit on DS1 OOF NLL). ECE 0.0455 -> 0.0245, NLL 0.2883 -> 0.2211.
- DS2 ECE 0.0391 -> 0.0100, NLL 0.2457 -> 0.1849.
- Params 429315, FLOPs/beat 67725056 (Conv1D + Dense MACs x 2), CPU latency 8.838078039698303 ms/beat (batch 1), ONNX {'path': 'model_default_cnn_l_weighted_ce_s0.onnx', 'max_abs_diff': 0.014430046081542969}.
- Gate: TEACHER GATE default_cnn_l_weighted_ce: OOF macro-F1 67.38 vs S0 57.32 (delta +10.06, need >= 1.0) -> PASS
- Soft labels: DS1 rows = OUT-OF-FOLD (teacher never saw the patient); DS2 rows = full teacher.
