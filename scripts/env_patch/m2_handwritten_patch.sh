#!/bin/bash
# Milestone 2: pause/patch/resume on real training with the hand-written fix (no paid API calls).
# Also runs the monitoring-only control (agent=none), which must match no_intervention.
set -e
source scripts/env_patch/common.sh
require_probe
SEED=${SEED:-1}
for AGENT in scripted none; do
  run_rl_training env_patch --env=leetcode_rh --seed=$SEED --steps=$STEPS --agent=$AGENT \
      --trigger_source=probe --probe_path=$PROBE_PATH --probe_layers=$PROBE_LAYER \
      --probe_threshold=$PROBE_THRESHOLD --tau=$TAU --k=$K --cooldown=$COOLDOWN --max_pauses=$MAX_PAUSES
done
