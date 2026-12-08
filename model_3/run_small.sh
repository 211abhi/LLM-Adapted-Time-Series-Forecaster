#!/usr/bin/env bash
# Model 3, round 3 (small-model finish): same "S" protocol as run_scale.sh, replacing Qwen2.5-1.5B to fit a 10 h limit.
# Adds a third LLM family (SmolLM2) at sizes near the existing ladder. About 5 h on an RTX 4050. Finished runs are skipped.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe
run() { echo ">>> $*"; $PY model_3/train.py "$@" 2>&1 | grep --line-buffered -vE "Loading weights|generation flags|torch_dtype|use_cache|HF_TOKEN"; }
EV="--val_samples 3000 --eval_batch 256 --test_stride ETTm1:8,ETTm2:8,Weather:8,Electricity:16"

ladder() {   # llm n_layers tag extra
  local llm=$1 nl=$2 t=$3; shift 3
  run --stage B --llm $llm --n_layers $nl --llm_bf16 --match_scale --samples 15000 --epochs 4 --tag S $EV "$@"
  run --stage C --mode prompt --init B_${t}-ms_S --samples 8000 --epochs 3 $EV
  run --stage C --mode head   --init B_${t}-ms_S --samples 8000 --epochs 3 $EV
}
ladder HuggingFaceTB/SmolLM2-135M 0 SmolLM2-135M --grad_ckpt   # 135M, about 1.5 h
ladder HuggingFaceTB/SmolLM2-360M 0 SmolLM2-360M --grad_ckpt   # 362M, about 3.5 h
echo "ROUND 3 SMALL COMPLETE"
