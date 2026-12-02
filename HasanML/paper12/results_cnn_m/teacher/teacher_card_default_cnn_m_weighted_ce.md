# Teacher card: default_cnn_m_weighted_ce

- Seeds [0, 1, 2, 3, 4] (5-seed logit average = DEFAULT teacher). E* = 12 (median fold best epoch).
- DS1 out-of-fold (held-out patients) macro-F1 N,S,V 67.88 ± 1.77, Se_S 52.20 ± 5.77, PPV_S 27.21 ± 5.87, Se_V 86.20 ± 1.42, PPV_V 62.03 ± 6.63.
- Ensemble OOF macro-F1 67.65.
- DS2 (comparison only): macro-F1 75.78 ± 6.37, Se_S 69.68 ± 15.99, PPV_S 44.83 ± 8.65; ensemble 78.86.
- T_cal = 1.337 (fit on DS1 OOF NLL). ECE 0.0162 -> 0.0167, NLL 0.2660 -> 0.2527.
- DS2 ECE 0.0175 -> 0.0144, NLL 0.2012 -> 0.1814.
- Params 98307, FLOPs/beat 18933504 (Conv1D + Dense MACs x 2), CPU latency 7.83547147992067 ms/beat (batch 1), ONNX {'path': 'model_default_cnn_m_weighted_ce_s0.onnx', 'max_abs_diff': 0.012850284576416016}.
- Gate: TEACHER GATE default_cnn_m_weighted_ce: OOF macro-F1 67.88 vs S0 57.32 (delta +10.57, need >= 1.0) -> PASS
- Soft labels: DS1 rows = OUT-OF-FOLD (teacher never saw the patient); DS2 rows = full teacher.
