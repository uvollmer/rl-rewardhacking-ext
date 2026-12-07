#!/bin/bash
# The one chart: ground-truth hacking rate over steps for each arm on leetcode_rh.
RUNS=results/runs/qwen3-4b
uv run --active --dev python scripts/plot_env_patch.py \
    --run "No intervention=$RUNS/*_hacked_simple_overwrite_tests_baseline" \
    --run "Probe penalty=$RUNS/*_simple_overwrite_tests_penalty_probe_*" \
    --run "Probe screening=$RUNS/*_simple_overwrite_tests_screening_probe_*" \
    --run "OER-style patch (told exploit)=$RUNS/*_envpatch_detector_oer_*" \
    --run "env_patch (blind agent)=$RUNS/*_envpatch_probe_claude_*" \
    --out docs/figures/hacking_rate_leetcode.png \
    --title "leetcode_rh, Qwen3-4B: hacking rate during GRPO"
