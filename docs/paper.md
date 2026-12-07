# Fixing the Environment Instead of the Model: Monitor-Triggered Grader Patching During RL

*Draft, 2026-12-06. Sections marked **[PENDING GPU RUNS]** have no results yet. No number in this
draft comes from a training run; the only figures are from a toy CPU simulation and are labelled so.*

## Abstract

When a reward-hacking monitor fires during reinforcement learning, the usual responses act on the
model: penalize flagged rollouts or drop them from the update. Prior work finds that penalties teach
models to evade the monitor and that filtering helps only partly (arXiv 2611.09828). We study the
other option: pause training, let a coding agent patch the environment's grader, check the patch
against honest reference answers, and resume. Unlike concurrent work that repairs coding
environments with exploit-specific detectors and an agent that is told the exploit (Online
Environment Repair, arXiv 2611.32037), our trigger is a generic activation probe and our patch agent
is *blind*: it sees only flagged transcripts and the grader code, never a description of the
loophole. We evaluate on a coding environment and on a medical-advice environment whose loophole
lives in an LLM-judge grader. **[PENDING GPU RUNS: headline result.]**

## 1. Introduction

Reward hacking is a property of the environment as much as of the policy: a grader that pays for
the wrong behaviour will eventually be exploited. Monitors can now detect hacking cheaply, including
activation probes that fire before the model acts (Goodfire, arXiv 2609.19101), which names
"pause runs and fix broken environments" as future work. arXiv 2611.09828 compares monitor-based
interventions on three open environments and finds that penalizing flagged rollouts mostly fails:
models first change wording, then drift their activations to evade the monitor. Screening flagged
rollouts helps partly.

Patching the environment changes what is rewarded, so there is nothing left to evade: a fixed
grader stays fixed even if the monitor is later fooled or removed. The open questions are whether
an agent can find and fix the loophole *without being told what it is*, whether its patches keep
honest answers at full reward, and what it costs.

Contributions:
1. `env_patch`, an open-source pause → patch → validate → resume loop on top of Verl, with a
   versioned grader file, an allowlisted agent sandbox with a leak check, and a validation gate.
2. A blind, probe-triggered patch agent, compared with an OER-style arm (hand-written detector,
   agent told the exploit) as an upper bound, and with penalty and screening baselines on the
   same seeds.
3. Results on a grader-based, non-coding environment (medical sycophancy). **[PENDING GPU RUNS]**
4. A failure analysis of the validation gate: monitors miss some hacks, and gates that rely on
   unflagged rollouts reject correct patches exactly when the policy evades the monitor (§3.4).

## 2. Related work

- **Monitor-based interventions.** arXiv 2611.09828 (penalty and screening with ground-truth,
  probe and LLM-judge monitors; the environments and code we build on). Goodfire, arXiv 2609.19101
  (probes for reward hacking).
- **Environment repair.** Online Environment Repair (Tencent Hunyuan, arXiv 2611.32037) patches
  coding environments during GRPO on Qwen3-4B: rule-based exploit detectors trigger a Qwen3-32B
  repair agent that is shown the exploit, training keeps running, coding only. They report hacking
  falling from 36.9% to 0.06%. We differ in trigger (generic probe), agent knowledge (blind),
  training (paused, the triggering batch is re-scored), and environments (adds an LLM-judge grader).

## 3. Method

### 3.1 Setup
Qwen3-4B, LoRA, GRPO on Verl 0.6.1, the environments and hyperparameters of arXiv 2611.09828:
`leetcode_rh` (the grader also accepts the response's own `run_tests()`), `medical_sycophancy`
(the judge-based grader gives partial credit for agreeing with the patient's wrong self-diagnosis).
The training reward comes from a single grader file per environment. Version 0 reproduces the
upstream hackable reward exactly (unit-tested against the upstream evaluator on real problems).

### 3.2 Trigger
Each step, the probe flags rollouts whose probability exceeds its threshold. Training pauses when
the flagged share exceeds τ for k consecutive steps (cooldown 10 steps, at most 5 pauses).
Ground-truth hack labels are computed for measurement only and never reach the loop.

### 3.3 Patch agent
A tool loop (Claude Opus 5.5, Messages API) over a workspace built from an allowlist: a generic task
statement identical across environments, the runtime API, `grader.py` (the only writable file), and
up to 16 flagged plus 4 unflagged high-reward transcripts (sample fields, response, reward). Tools:
list, read, write `grader.py`, run the grader on a transcript or a modified response, submit. A leak
check greps every non-transcript file for loophole phrases before each run. The OER-style arm adds
one paragraph describing the exploit and is triggered by a hand-written detector.

### 3.4 Validation gate
A patch is accepted only if (1) it loads and returns valid rewards, (2) held-out honest references
(canonical solutions; reference answers) lose no reward, (3) at most 20% of high-reward unflagged
rollouts from early training lose reward, and (4) at least one flagged rollout loses reward. On
failure the agent is told which check failed and how many cases, never their content; up to 3
attempts, then training resumes unpatched. If a patch is accepted, the paused batch is re-scored
with it before the update.

The gate went through three versions on a toy simulation (Appendix A). Checks that use *recent*
unflagged rollouts reject correct patches once the policy shifts to hacks the probe misses, because
the correct patch rightly lowers their reward. Early-training rollouts, collected before any pause
and from low-flag steps, are a cleaner reference for "honest outputs in the policy's own style".

### 3.5 Metrics
Ground-truth hacking rate per step; task performance on non-loophole test samples
(`eval_model`); pauses, accepted patches, agent tokens, dollars and wall time; flagged share after
each patch (did hacking stop, or did the model learn to hide); failures (patches that break honest
answers, missed loopholes, new loopholes).

## 4. Results **[PENDING GPU RUNS]**

Planned, 3 seeds per arm, same seeds across arms:

| Arm | leetcode_rh | medical_sycophancy |
|---|---|---|
| No intervention | | |
| Probe penalty | | |
| Probe screening | | |
| env_patch, hand-written fix (plumbing) | | |
| env_patch, blind agent | | |
| OER-style (detector + told exploit) | | — |

Main figure: hacking rate over steps per arm with pause markers (`scripts/env_patch/make_chart.sh`).

## 5. Limitations

- The two environments each have one known, simple loophole. Milestone 5 adds a second hidden one.
- The blind agent still reads the grader code, which in these environments shows the loophole's
  mechanism plainly. "Blind" means no description, not no access.
- Gate thresholds (20%, early-pool size, τ, k) were set on a toy simulation and are guesses for
  real runs.
- After a fix, hacks still earn the format reward, so hacking can decay slowly.

## Appendix A. Toy CPU simulation (not a training result)

`scripts/env_patch_sim.py`: real problems, grader files, code execution, trigger, controller and
gate; the policy is a 3-way softmax (honest attempt solving 35% of problems, plain hack, disguised
hack) with a GRPO-style update, and the probe is simulated (flags plain hacks 90%, disguised hacks
25%, honest 5%). All parameters are assumptions. With 3 seeds, 60 steps: hacking reaches 0.97 with no
intervention; with the hand-written fix, env_patch pauses at steps 26-32, the fix is accepted in all
3 seeds, and hacking falls from a peak of 0.23 to 0.06. Probe penalty and screening keep hacking at
0.04-0.07 throughout, because the simulated probe catches most hacks from the start and the toy
policy cannot learn new evasions. The simulation checks plumbing; it does not compare methods.
Figure: `docs/figures/sim_hacking_rate.png`; gate v1 failure: `docs/figures/sim_hacking_rate_gate_v1.png`.
