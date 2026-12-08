#!/usr/bin/env bash
# Model 3, round 3: LLM scaling study (protocol "S", lighter so big LLMs fit a 6 GB laptop GPU).
# Same protocol for every LLM, incl. the GPT-2 reference:
#   bf16 frozen weights, token/output scale matching (--match_scale), B: 15k samples/domain x 4 epochs,
#   C: 8k x 3, val subset 3k/domain, test stride 8 (ETTm1/ETTm2/Weather) and 16 (Electricity).
# Smallest -> largest, so partial results are usable if stopped. Finished runs are skipped.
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
ladder gpt2              6 gpt2-L6                         # 124M, first 6 layers (= rounds 1-2 setting)
ladder gpt2              0 gpt2                            # 124M, all 12 layers
ladder Qwen/Qwen2.5-0.5B 0 Qwen2.5-0.5B --grad_ckpt        # 494M
ladder gpt2-medium       0 gpt2-medium  --grad_ckpt        # 355M
ladder Qwen/Qwen2.5-1.5B 0 Qwen2.5-1.5B --grad_ckpt --batch 32   # 1.5B (slowest, last)
echo "ROUND 3 COMPLETE"
