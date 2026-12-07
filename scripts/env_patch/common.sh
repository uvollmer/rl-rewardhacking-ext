#!/bin/bash
# Shared settings for env_patch runs. Override any of these in the environment.
export STEPS=${STEPS:-400}
export SEEDS=${SEEDS:-"1 2 3"}
export PROBE_PATH=${PROBE_PATH:-""}           # from scripts/monitors/code.sh output
export PROBE_LAYER=${PROBE_LAYER:-12}
export PROBE_THRESHOLD=${PROBE_THRESHOLD:-0.5}
export TAU=${TAU:-0.2}                        # guess; calibrate on milestone 1
export K=${K:-2}
export COOLDOWN=${COOLDOWN:-10}
export MAX_PAUSES=${MAX_PAUSES:-5}
export AGENT_MODEL=${AGENT_MODEL:-claude-opus-5-5}

source commands.sh
setup_env

require_probe() {
    if [ -z "$PROBE_PATH" ] || [ ! -f "$PROBE_PATH" ]; then
        echo "ERROR: set PROBE_PATH to the probe trained in milestone 1b (scripts/monitors/code.sh)."
        exit 1
    fi
}

require_key() {
    if [ -z "${!1}" ]; then
        echo "ERROR: $1 is not set (needed for: $2)."
        exit 1
    fi
}
