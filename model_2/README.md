# Model 2 — patch tokens + soft prompt → frozen GPT-2

A redesign of the original pipeline (which, after fixing a hidden-state bug, could not beat a
persistence forecast). Model 2 follows the patch-token recipe used by GPT4TS / PatchTST.

```
x (L=336) ─RevIN─► patches (16, stride 8 → 42) ─Linear─► 42 tokens
[ 16 learned soft-prompt tokens ‖ 42 patch tokens ] ─► GPT-2 (first 6 layers, FROZEN) ─► 42 outputs
flatten ─► Linear ─► forecast (H) ─RevIN⁻¹─► prediction
```

* **Trained:** patch embedding, soft prompt (by gradient, through the frozen LLM), output head — ~3.1M params.
* **Frozen:** all 82M GPT-2 weights.
* **Ablations** share everything except the backbone: `none` (no LLM), `gpt2_random` (random-init GPT-2),
  `attn` (one trainable Transformer layer), `gpt2_ln` (GPT4TS-style: LayerNorm + position embeddings trainable).

## Protocol (standard ETT benchmark)
12/4/4-month train/val/test split, z-score fit on train, all 7 channels (channel-independent),
lookback 336, horizon 96, MSE/MAE on the scaled data, early stopping on val. Our DLinear reproduces the
published DLinear numbers on all four datasets (lr chosen by val), which validates the pipeline.

## Results (H = 96, single seed, test set)

See `runs/report/results_table.md` and `runs/report/fig*.png`.

| Model | ETTh1 MSE | ETTh2 MSE | ETTm1 MSE | ETTm2 MSE |
|---|---|---|---|---|
| Model 2 (GPT-2 frozen) | 0.373 | 0.288 | **0.293** | 0.169 |
| Ablation: no LLM | **0.371** | **0.273** | 0.302 | **0.165** |
| DLinear (ours) | 0.371 | 0.295 | 0.300 | 0.169 |
| *GPT4TS (published)* | *0.376* | *0.285* | *0.292* | *0.173* |
| *PatchTST (published)* | *0.370* | *0.274* | *0.293* | *0.166* |

**Reading:** Model 2 is competitive with published GPT4TS / PatchTST, but removing GPT-2 is as good or
better on 3 of 4 datasets; the LLM only helps on ETTm1 (−2.8% MSE). Pretraining matters relative to a
random frozen GPT-2 (ETTh1 0.373 vs 0.407), so GPT-2 is not harmful — it just adds little forecasting skill.

## Run
```bash
bash model_2/run_all.sh                 # full grid (skips finished runs), ~2.5 h on an RTX 4050 laptop
python model_2/train.py --data ETTh1 --variant gpt2 --epochs 6 --patience 2
python model_2/report.py                # table + figures -> model_2/runs/report/
```
