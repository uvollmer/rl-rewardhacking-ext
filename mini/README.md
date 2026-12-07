# mini: env_patch on a free GPU

A small single-GPU GRPO trainer (transformers + peft LoRA, no Verl or vLLM) that runs the
env_patch loop from `src/env_patch/` unchanged. It exists so the method can be tested on
free hardware (Kaggle or Colab T4) with Qwen3-0.6B or 1.7B. It is also the seed of the
"overly simple" standalone demo repo.

| File | What it does |
|---|---|
| `grpo.py` | one GRPO run: generate, grade with the current grader, measure ground truth, probe features, monitor, intervention (none / penalty / screening / env_patch), update |
| `train_probe.py` | logistic-regression probe on a separate no-intervention run's features and ground-truth labels |
| `pipeline.py` | the whole experiment: probe source + baseline, probe, env_patch + penalty arms, chart, summary |
| `kaggle_env_patch.ipynb` | the notebook to run on Kaggle (instructions inside) |

Simplifications compared with the Verl runs (these are recorded in NOTES.md):
- one on-policy update per batch, so the GRPO ratio is 1 and there is no clipping or KL
- 8 prompts × 8 samples per step (Verl config: 16 samples), no thinking, at most 768 new tokens
- probe = one logistic regression on the mean-pooled hidden state of the response at the
  middle layer, threshold at 5% held-out false positives
- HF `generate` instead of vLLM

Quick local check (CPU, tiny random model, scripted rollouts): `pytest tests/mini`.
