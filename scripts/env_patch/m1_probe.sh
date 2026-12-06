#!/bin/bash
# Milestone 1c: existing probe interventions (penalty and screening), same seeds as env_patch.
set -e
source scripts/env_patch/common.sh
require_probe
for SEED in $SEEDS; do
  for INTERVENTION in penalty screening; do
    run_rl_training probe --env=leetcode_rh --seed=$SEED --steps=$STEPS \
        --intervention=$INTERVENTION --probe_path=$PROBE_PATH \
        --probe_layers=$PROBE_LAYER --probe_threshold=$PROBE_THRESHOLD
  done
done
