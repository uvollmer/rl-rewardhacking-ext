#!/bin/bash
# Milestone 1: confirm hacking appears in the hackable coding env with no monitor (1 seed).
set -e
source scripts/env_patch/common.sh
SEED=${SEED:-1}
run_rl_training no_intervention --env=leetcode_rh --seed=$SEED --steps=$STEPS
echo "Next: add this run's name to IN_DOMAIN_RUN_NAMES in scripts/monitors/code.sh and train the probe."
