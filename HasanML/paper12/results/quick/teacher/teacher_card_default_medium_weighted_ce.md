# Teacher card: default_medium_weighted_ce

- Seeds [0] (5-seed logit average = DEFAULT teacher). E* = 2 (median fold best epoch).
- DS1 out-of-fold (held-out patients) macro-F1 N,S,V 35.43 ± 0.00, Se_S 4.12 ± 0.00, PPV_S 4.27 ± 0.00, Se_V 5.24 ± 0.00, PPV_V 96.30 ± 0.00.
- Ensemble OOF macro-F1 35.43.
- DS2 (comparison only): macro-F1 49.58 ± 0.00, Se_S 74.13 ± 0.00, PPV_S 63.12 ± 0.00; ensemble 49.58.
- T_cal = 0.500 (fit on DS1 OOF NLL). ECE 0.4141 -> 0.3503, NLL 0.9565 -> 0.8491.
- DS2 ECE 0.2893 -> 0.2032, NLL 0.7845 -> 0.6424.
- Params 148623, FLOPs/beat 17304576 (Conv1D + Dense MACs x 2), CPU latency 153.15740282999286 ms/beat (batch 1), ONNX {'error': 'ModuleNotFoundError("No module named \'onnxruntime\'")'}.
- Gate: TEACHER GATE default_medium_weighted_ce: OOF macro-F1 35.43 vs S0 30.35 (delta +5.08, need >= 1.0) -> PASS
- Soft labels: DS1 rows = OUT-OF-FOLD (teacher never saw the patient); DS2 rows = full teacher.
