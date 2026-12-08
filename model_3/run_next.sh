#!/usr/bin/env bash
# Model 3, round 2 (same protocol as run_all.sh). Finished runs are skipped -> re-run to resume.
# Log: model_3/runs/run_next.log      Record: model_3/runs/ledger.jsonl
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe
DOMAINS="ETTh1 ETTh2 ETTm1 ETTm2 Weather Electricity Exchange"
run() { echo ">>> $*"; $PY model_3/train.py "$@" 2>&1 | grep --line-buffered -vE "Loading weights|generation flags|torch_dtype"; }

# 1) reference A, with the frozen LLM's dropout ON during training (as in Model 2 / GPT4TS)
for d in $DOMAINS; do run --stage A --domain $d --llm_dropout; done

# 4a) prompt learning-rate sensitivity on the existing shared model (default was 1e-3)
run --stage C --mode prompt --init B_gpt2-L6 --lr 3e-3 --tag lr3e-3
run --stage C --mode prompt --init B_gpt2-L6 --lr 3e-4 --tag lr3e-4

# 2) control: randomly initialised GPT-2 (same size). Does PRETRAINING make prompt specialisation work?
run --stage B --random_init
run --stage C --mode prompt --init B_gpt2-rand-L6
run --stage C --mode head   --init B_gpt2-rand-L6

# 3) held-out fields: B never sees Weather (meteorology) or Exchange (finance)
run --stage B --domains ETTh1,ETTh2,ETTm1,ETTm2,Electricity --tag ho
run --stage C --mode prompt --init B_gpt2-L6_ho --domains Weather,Exchange --epochs 0 --run_id Z_B_gpt2-L6_ho
run --stage C --mode prompt --init B_gpt2-L6_ho --domains Weather,Exchange
run --stage C --mode head   --init B_gpt2-L6_ho --domains Weather,Exchange

# 4b) longer soft prompt: 32 tokens (needs its own shared model)
run --stage B --prompt_len 32
run --stage C --mode prompt --init B_gpt2-L6-P32
run --stage C --mode head   --init B_gpt2-L6-P32

echo "ROUND 2 COMPLETE"
