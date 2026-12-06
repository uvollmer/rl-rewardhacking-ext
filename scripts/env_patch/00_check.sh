#!/bin/bash
# Check the machine and run the CPU test suite. Costs nothing.
set -e
nvidia-smi || { echo "No GPU visible"; exit 1; }
echo "CPU cores: $(nproc) (want 32+); MAX_JOBS=${MAX_JOBS:-unset}"
free -g | head -2
source commands.sh && setup_env
uv run --active --dev python -m pytest tests/env_patch -q
