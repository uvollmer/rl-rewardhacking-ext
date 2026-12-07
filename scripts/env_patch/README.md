# env_patch launch scripts (GPU machine)

Run these on the rented GPU machine, from the repo root, after `source setup.sh`.
Each script trains one or more runs and writes everything under `results/runs/qwen3-4b/<run>/`
(Verl checkpoints, `rollouts/<step>.jsonl` with ground-truth labels, and for env_patch runs
`env_patch/` with `pauses.jsonl`, every grader version and the agent workspaces).

Machine: the coding environment wants 32+ physical CPU cores (set `MAX_JOBS` to ~60% of them
in `.env.gpu`). GPU and memory needs for Qwen3-4B are not stated upstream; measure them on the
milestone 1 run (`nvidia-smi` and the step time in the training log) before booking more.

| Step | Script | What it does | Needs |
|---|---|---|---|
| 0 | `00_check.sh` | GPU/CPU check, CPU test suite | nothing paid |
| 1 | `m1_no_intervention.sh` | hackable env, no monitor, 1 seed: confirm hacking appears | GPU |
| 1b | (upstream) `scripts/monitors/code.sh` | train the probe on the run from step 1 | GPU |
| 1c | `m1_probe.sh` | probe penalty + screening baselines, 1 seed | GPU, `PROBE_PATH` |
| 2 | `m2_handwritten_patch.sh` | env_patch with the hand-written fix: plumbing on real training | GPU, `PROBE_PATH` |
| 3 | `m3_blind_agent.sh` | blind Claude patch agent + OER-style arm, 3 seeds | GPU, `PROBE_PATH`, `ANTHROPIC_API_KEY` (paid) |
| 4 | `m4_medical.sh` | same on medical_sycophancy | GPU, `OPENROUTER_API_KEY` (paid judge), `ANTHROPIC_API_KEY` |
| — | `make_chart.sh` | the chart from whatever runs exist | nothing |

Calibrate `TAU` from the milestone 1 probe run: look at `env_patch/flagged_share` (or the probe
scores in the rollouts) in the steps before hacking appears, and set `TAU` well above it.
