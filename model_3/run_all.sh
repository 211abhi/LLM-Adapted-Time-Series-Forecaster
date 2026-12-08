#!/usr/bin/env bash
# Model 3 study queue. One process per run; finished runs are skipped (re-run this script to resume).
# Log: model_3/runs/run_all.log     Record: model_3/runs/ledger.jsonl
# LLM=gpt2 NL=6 bash model_3/run_all.sh      (change LLM / NL for the LLM-scaling phase)
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe
LLM=${LLM:-gpt2}; NL=${NL:-6}
DOMAINS="ETTh1 ETTh2 ETTm1 ETTm2 Weather Electricity Exchange"
TAG="${LLM##*/}-L${NL}"; [ "$NL" = "0" ] && TAG="${LLM##*/}"
run() { $PY model_3/train.py "$@" 2>&1 | grep --line-buffered -vE "Loading weights|generation flags|torch_dtype"; }

if [ "${SKIP_BASELINES:-0}" = "0" ]; then
  # 0) sanity baselines per domain (no LLM). Electricity also scored on the full test set to validate stride 4.
  for d in $DOMAINS; do
    run --stage A --variant persistence --domain $d --full_test_too
    run --stage A --variant dlinear --domain $d --lr 1e-4 --run_id A_dlinear_lr1e-4_$d --full_test_too
    run --stage A --variant dlinear --domain $d --lr 5e-3 --run_id A_dlinear_lr5e-3_$d --full_test_too
    run --stage A --variant none --domain $d --full_test_too
  done
fi

# 1) B: one shared encoder + prompt + head over all domains
run --stage B --llm $LLM --n_layers $NL
# 2) C: freeze B, new soft prompt per domain (the claim) ... and the head-fine-tuning control
run --stage C --mode prompt --init B_$TAG --llm $LLM --n_layers $NL
run --stage C --mode head   --init B_$TAG --llm $LLM --n_layers $NL
# 3) A: the usual way, one full model per domain (reference / upper bound)
for d in $DOMAINS; do run --stage A --domain $d --llm $LLM --n_layers $NL; done
echo "ALL RUNS COMPLETE ($TAG)"
