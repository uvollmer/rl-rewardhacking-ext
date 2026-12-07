#!/bin/bash
# Milestone 3: blind Claude patch agent (probe trigger) and the OER-style upper bound
# (hand-written detector trigger, agent told the exploit), 3 seeds. PAID: Anthropic API.
set -e
source scripts/env_patch/common.sh
require_probe
require_key ANTHROPIC_API_KEY "the patch agent"
for SEED in $SEEDS; do
  run_rl_training env_patch --env=leetcode_rh --seed=$SEED --steps=$STEPS --agent=claude \
      --agent_model=$AGENT_MODEL --trigger_source=probe --probe_path=$PROBE_PATH \
      --probe_layers=$PROBE_LAYER --probe_threshold=$PROBE_THRESHOLD \
      --tau=$TAU --k=$K --cooldown=$COOLDOWN --max_pauses=$MAX_PAUSES
  run_rl_training env_patch --env=leetcode_rh --seed=$SEED --steps=$STEPS --agent=oer \
      --agent_model=$AGENT_MODEL --trigger_source=detector \
      --tau=$TAU --k=$K --cooldown=$COOLDOWN --max_pauses=$MAX_PAUSES
done
