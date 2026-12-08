#!/usr/bin/env bash
# Model 2 experiment grid. One process per run (frees GPU/RAM between runs). Log: model_2/runs/run_all.log
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python.exe
H=${H:-96}
LLM_ARGS="--epochs 6 --patience 2"

run() {  # data variant [extra args]
  local d=$1 v=$2; shift 2
  if [ -f "model_2/runs/${d}_H${H}/${v}/metrics.json" ]; then echo "skip ${d} ${v} (done)"; return; fi
  echo ">>> ${d} H=${H} ${v} $*"
  $PY model_2/train.py --data "$d" --pred_len "$H" --variant "$v" "$@" 2>&1 \
    | grep -vE "Loading weights|generation flags"
}

# 1) ETTh1 full ablation grid (answers: does the LLM help?)
for v in persistence dlinear none attn; do run ETTh1 $v; done
for v in gpt2 gpt2_random gpt2_ln; do run ETTh1 $v $LLM_ARGS; done

# 2) Other datasets: main model vs no-LLM vs baselines
for d in ETTh2 ETTm1 ETTm2; do
  CAP=""; case $d in ETTm*) CAP="--epoch_samples 60000";; esac
  run $d persistence
  run $d dlinear
  run $d none $CAP
  run $d gpt2 $LLM_ARGS $CAP
done
echo "ALL RUNS COMPLETE"
