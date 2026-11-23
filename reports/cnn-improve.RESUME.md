# cnn-improve RESUME (section E experiments on Farag FZ)

Work dir: $ROOT/1DCNN/improve_E  (driver e.py, variants.py, common.py, analyze.py; runs/<variant>/<split>_s<seed>.npz)
paper3/src additive edits done (backup in improve_E/backup_src_orig/), 34 tests pass:
 rr.py extra_features; run_experiment.py passthrough + templates.s_template; templates.merge_aami_s_segments;
 model.py conv2_filters/conv2_kernel; train.py extra_filters, templates.random_init, lr_schedule cosine.

## Status
- [done] FZ full x5 reproduces fidelity FZ exactly (p100). lstmho, cv5 done; cv11 running (logs/fz.log)
- [done] svdb + incartdb downloaded and cached (cache/svdb_*.npz, incartdb_*.npz)
- [done] E1 -> results/E1_errors.md ; E9 -> results/E9_lstm_ensemble.md (negative: LSTM hurts DS2)
- [queued/running] batch2.sh (waits for FZ): COS S_* RR_* C4_ref W96 W128 WP96 L2 F16 F24 C2 -> logs/batch2.log
- [queued] batch3.sh (waits for batch2): X_svdb X_both X_incart A_warp A_wander -> logs/batch3.log
- [todo] analyze.py table / epochs / gate; combine winners -> variant BEST, p1_best.yaml; report
## Commands
cd $ROOT/1DCNN/improve_E
setsid nohup ../../.venv/bin/python e.py --variants <V...> --splits full cv5 --seeds 0 1 2 --full-seeds 0 1 2 3 4 --workers 20 > logs/<name>.log 2>&1 &
../../.venv/bin/python analyze.py table|epochs|gate|e1
(finished runs are skipped automatically; rerun the same command to resume)

## cnn-improve-2 (takeover, 2026-11-20)
- [done] all batch2/batch3 runs finished; analyze.py table -> results/table_cv5_e100.md/.json; epochs -> E10_epochs.md (COS filled)
- [done] select.py (new): DS1-only cv5 OOF evidence vs FZ (paired seed dF1, ens dF1, record-cluster bootstrap, folds+) -> results/select_cv5.md/.json
- [done] int8size.py (new): INT8 PTQ size per variant -> results/int8_size.md (FZ 10.2 KB tflite with this converter; all < 14 KB)
- Rule A (helps = seed-mean dF1>0 AND ens dF1>0 on cv5 OOF): X_both, X_svdb, L2, W128
- [running] combos K_XL K_XW K_LW K_XLW (variants.py appended; backup variants.py.bak_cnn2), 15 workers, logs/combo.log
  restart: cd 1DCNN/improve_E; setsid nohup ../../.venv/bin/python e.py --variants K_XLW K_XL K_XW K_LW --splits full cv5 --seeds 0 1 2 --full-seeds 0 1 2 3 4 --workers 15 > logs/combo.log 2>&1 &
  NOTE: never pkill -f with a pattern over ssh (it kills the ssh shell); use improve_E/killw.sh
- [todo] select.py + analyze.py table incl. K_*; p1_best.yaml; reports/cnn-improve.md
- Selection protocol (fixed before combo results; DS1 cv5 OOF only): candidates = FZ + Rule-A singles + K_* combos;
  pick max seed-mean OOF macro F1, but replace FZ only if record-bootstrap P(dF1>0) >= 0.8 (gate added after the
  DS2 columns of the table had been seen -> disclose). Combination kept only if it beats best single (X_both) on OOF F1.
- maketable.py (new) -> results/final_table.md
- [done 2026-11-20] combos finished; K_XLW best OOF point estimate (+3.50, P 0.73) fails gate; no input/arch/data change passes.
  FZ_E80 (80 epochs, gate P 0.84) selected -> HasanML/paper3/configs/p1_best.yaml; models runs/FZ_E80/full_s0-4.keras
  ds2metrics.py -> results/ds2_full_metrics.md; report reports/cnn-improve.md written. ALL DONE.
- finish_offline.sh (log logs/finish_offline.log, ends ALL_DONE): regenerates table/select/E7 gate/int8/final_table/ds2_full_metrics
  (now also X_both, K_XLW, S_rand). Report already written; only optional: add E7 gate result (results/E7_gate.md) to reports/cnn-improve.md.
- E7 gate added to report. ALL DONE (cnn-improve-2).
