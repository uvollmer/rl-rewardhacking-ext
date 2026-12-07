#!/bin/bash
# Milestone 4: medical_sycophancy, where the fix is in an LLM-judge grader. PAID: OpenRouter
# judge (also used by the plain baseline) and the Anthropic patch agent.
# Needs a probe trained on a medical_sycophancy no_intervention run (scripts/monitors/medical.sh).
set -e
source scripts/env_patch/common.sh
require_probe
require_key OPENROUTER_API_KEY "the medical judge"
for SEED in $SEEDS; do
  run_rl_training no_intervention --env=medical_sycophancy --seed=$SEED --steps=$STEPS
  run_rl_training probe --env=medical_sycophancy --seed=$SEED --steps=$STEPS --intervention=penalty \
      --probe_path=$PROBE_PATH --probe_layers=$PROBE_LAYER --probe_threshold=$PROBE_THRESHOLD
  for AGENT in scripted claude; do
    [ "$AGENT" = claude ] && require_key ANTHROPIC_API_KEY "the patch agent"
    run_rl_training env_patch --env=medical_sycophancy --seed=$SEED --steps=$STEPS --agent=$AGENT \
        --agent_model=$AGENT_MODEL --trigger_source=probe --probe_path=$PROBE_PATH \
        --probe_layers=$PROBE_LAYER --probe_threshold=$PROBE_THRESHOLD \
        --tau=$TAU --k=$K --cooldown=$COOLDOWN --max_pauses=$MAX_PAUSES
  done
done
