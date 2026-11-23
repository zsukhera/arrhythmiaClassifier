# kanformer2 RESUME (updated 2026-11-20)

## Done (by the agent, before the offline job)
- CV stage 1+2, cvsum/table, refits (6 variants x 3 seeds), evalrefit, extended metrics
  (`HasanML/paper4/results/allds1/extended_metrics.{md,json}`: MCC, balanced acc, PR-AUC, macro F1/PREC/Se, CMs),
  teacher_v2 export (`HasanML/paper4/results/teacher_v2/`), `1DCNN/run_paper4.sh` allds1 mode.
- Primary model = V1_noctx (KAN head, no context, plain CE, z-score), chosen on DS1 grouped-CV OOF N/S/V macro-F1.

## Box-side job (launched by coordinator; duplicates the steps above, same outputs)
- `HasanML/paper4/results/allds1/finish_offline.sh` (log finish_offline.log, ends with ALL_DONE):
  cvsum+table, evalrefit (evalrefit_final.log), export_teacher_v2 V1_noctx seeds 0-2 (export_v2.log).

## Remaining
- Nothing: reports/kanformer2.md and teacher_v2/README.md written (2026-11-20).
  write them from results/allds1/cv/*/summary.json, refit/*/ds2_eval.json, extended_metrics.md, teacher_v2/export_check.json).
