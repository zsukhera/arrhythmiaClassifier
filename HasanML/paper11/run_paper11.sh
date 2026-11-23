#!/usr/bin/env bash
# =============================================================================
# run_paper11.sh: paper11 seq2seq (Mousavi & Afghah 2019, adapted) launcher
#
#   bash run_paper11.sh setup        # venv + pinned deps (CUDA torch if nvidia-smi works)
#   bash run_paper11.sh tests        # unit tests (~30 s, CPU)
#   bash run_paper11.sh quick        # smoke test: 2 records/split, 2 epochs, all code paths
#   bash run_paper11.sh default      # DEFAULT, seeds 0-4, + teacher export (soft labels, ONNX)
#   bash run_paper11.sh core         # S0, S1, Q1, Q2 (the decoder questions), seeds 0-4
#   bash run_paper11.sh ablations    # every remaining ablation, seeds 0-4
#   bash run_paper11.sh binary       # dedicated binary models (aami + raw)
#   bash run_paper11.sh classes      # 4-class and 3-class runs
#   bash run_paper11.sh detected     # DS2 with XQRS R peaks instead of annotations
#   bash run_paper11.sh summary      # rebuild results/results_summary.md
#
# Everything resumes from results/checkpoints/<config>/seed<k>/last.pt, so an
# interrupted job can simply be relaunched.  OUT=/path overrides the results dir.
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-results}"
SEEDS="${SEEDS:-0 1 2 3 4}"
run() { "$PY" -m src.run_experiment --out-dir "$OUT" "$@"; }

case "${1:-}" in
  setup)
    python3 -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    if command -v nvidia-smi >/dev/null 2>&1; then
      .venv/bin/pip install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    else
      .venv/bin/pip install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    fi
    .venv/bin/pip install -q -r requirements.txt
    .venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" ;;
  tests)     "$PY" -m pytest -q tests/test_pipeline.py -p no:cacheprovider ;;
  quick)     "$PY" -m src.run_experiment --quick ;;
  default)   run --seeds $SEEDS ;;
  core)      run --seeds $SEEDS --no-default --ablations S0,S1,Q1,Q2 ;;
  ablations) run --seeds $SEEDS --no-default --ablations Q3,Q4,Q5,Q6,Q7,Q8,Q9,Q10,Q11,L,W,P ;;
  binary)    run --seeds $SEEDS --task binary --binary-def aami --no-distill
             run --seeds $SEEDS --task binary --binary-def raw --no-distill ;;
  classes)   run --seeds $SEEDS --classes 4 --no-distill
             run --seeds $SEEDS --classes 3 --no-distill ;;
  detected)  "$PY" -m src.serve --out-dir "$OUT" --eval-detected ;;
  summary)   run --summary-only ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
