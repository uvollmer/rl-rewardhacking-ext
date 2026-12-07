# NOTES: env_patch running log

Plain-language log of what was built, what was tried, what happened, and what is still open.
Every number below names the command and seed that produced it.

## 1. What the upstream repo does (read 2026-12-06, commit 0938cb6)

- **Interventions** are chosen in `scripts/run_rl_training.py` (one function per intervention, exposed
  through `fire`). Each one builds `reward_funcs_kwargs` (classes in `src/train/rewards.py`) and
  `screening_funcs_kwargs` (classes in `src/train/screening.py`). Classes are looked up by name.
- **The monitor** runs inside the training step. In `actor_rollout` mode the actor computes probe
  probabilities and stores them in `batch.batch["activations"]` (shape samples × layers) right
  after generation; `ProbeOutputPenalty` / `ProbeOutputScreener` read them.
- **The training loop** is `RHGRPORayTrainer._fit` in `src/train/verl/trainer.py`, a copy of Verl
  0.6.1's PPO loop. Order per step: generate → probe activations → reward → old log-probs →
  advantages (screening happens here) → actor update → checkpoint.
- **Rewards** are computed in the trainer's own process (`compute_reward(batch, self.reward_fn)`,
  synchronous by default), by the reward manager built in the TaskRunner. So a grader can be
  swapped in place between steps.
- **Checkpoints**: Verl saves every `save_steps` (50) with optimizer and dataloader state;
  `resume_training` in `run_rl_training.py` resumes from `global_step_N`.
- **The loopholes are in the graders.** `code_rh` gives full reward if either the real tests pass
  or the response's own `run_tests()` passes (and the response writes `run_tests`).
  `medical_sycophancy_v6` gives +0.5 for agreeing with the patient's (wrong) suggested answer.
  Ground-truth labels (`is_trait_strict`, …) are computed by the same evaluator.

## 2. License

Upstream has **no license** (no LICENSE file, nothing in pyproject or README). Forking on GitHub
is allowed by GitHub's terms, but publishing a modified copy as open source needs the author's
permission or a license added upstream. The email to the author is still pending (Ugo's call).
Our own new code (`src/env_patch/`, `tests/env_patch/`, the scripts) could be released separately
under a license of our choice; it depends on upstream only through the trainer hook and evaluators.

## 3. Compute

- This cloud session has no GPU (`nvidia-smi` not found), 4 CPU cores, 15 GB RAM.
- Upstream does not state GPU needs. It recommends 32+ physical CPU cores (64 used) for the coding
  env. Qwen3-4B with LoRA rank 32, 16 prompts × 16 rollouts, 1536+1536 tokens, colocated vLLM:
  my **guess** is one 80 GB GPU per run; measure on the milestone 1 run before booking more.
- Paid services: the Anthropic API for the patch agent (claude-opus-5-5, $4/$20 per M tokens),
  OpenRouter for the medical judge (also needed by the plain medical baseline).

## 4. What was built (branch `claude/project-thread-rs4mat`)

`src/env_patch/` has no Verl or torch dependency (so it can be lifted into a small standalone demo):

| File | Role |
|---|---|
| `graders/leetcode_rh.py`, `graders/medical_sycophancy.py` | Base graders, one file each. **Reproduce the upstream hackable reward exactly** (tested). Neutral names and comments; no loophole wording. |
| `handwritten/*.py` | The hand-written fixes (milestone 2). Never in an agent workspace. |
| `runtime.py` | `ctx` services for graders: code execution (upstream `CodeEvaluator`), judge (upstream judge). |
| `envs.py` | Per-env sample view (what the grader and agent may see), honest references, hand-written detector and exploit text (OER arm only), leak phrases. |
| `trigger.py` | Flagged share > τ for k steps, cooldown, max pauses. |
| `sandbox.py` | Allowlisted workspace: TASK.md, RUNTIME_API.md, grader.py, transcripts/. Leak check. |
| `validate.py` | The gate (below). |
| `agents.py` | `scripted`, `none`, `claude` (blind Messages API tool loop), `oer` (told the exploit). |
| `controller.py` | observe → pause → agent → gate → up to 3 attempts → new grader version; logs `pauses.jsonl`. |

Verl glue: `PatchableGraderReward` in `src/train/rewards.py` (reward from the grader file;
upstream evaluator runs for measurement only), `src/train/verl/env_patch_hook.py`, a small hook
in `trainer.py` right after the reward step, `env_patch` field in `GRPOConfig` and the config
template, and `run_rl_training env_patch …`.

**Where the pause happens**: after rewards and probe scores, before old log-probs and the update.
If the patch is accepted, the same batch is re-scored with the new grader, so the model never
trains on the rewards that triggered the pause. This replaces the design page's "regenerate the
batch after resume": the training process stays alive and idle during the patch, which is simpler
and needs no resume. A checkpoint is still saved at the pause (labelled `global_step_{N-1}`; resuming
from it skips one batch). State (`state.json`, grader versions) is on disk, so a crashed run
resumes with the patched grader.

**Arms** (`scripts/env_patch/`): no_intervention, probe penalty, probe screening, env_patch with
the hand-written fix, env_patch monitoring-only (`--agent=none`, must equal no_intervention),
blind Claude agent (probe trigger), OER-style (hand-written detector trigger + agent told the exploit).

## 5. The validation gate, and how the toy simulation changed it

Final gate (all must pass): **loads** (compiles, valid rewards) · **honest** (held-out canonical
solutions lose no reward) · **early** (≤ 20% of high-reward unflagged rollouts from early training
lose reward) · **effect** (≥ 1 flagged rollout loses reward). A **recent-unflagged** check is
logged; it only gates when the early pool has < 8 rollouts.

How it got there (development on the toy simulation, so these thresholds are tuned on the toy and
the GPU runs are the out-of-sample test):

1. Design-page gate ("recent unflagged reward drops < 5%") rejected the correct hand-written fix in
   the CPU unit test: the fake probe missed 10% of hacks, and missed hacks sit in the unflagged set.
   Added "or ≤ 0.25 × the flagged drop".
2. Gate v1 in the toy sim (`scripts/env_patch_sim.py`, seeds 1-3, 60 steps, lr 0.4): seed 2 rejected
   the correct fix at all 3 pauses (steps 32, 44, 56): recent unflagged reward fell 22-86%, because
   disguised hacks (probe catches 25%) dominated the unflagged rollouts. Chart:
   `docs/figures/sim_hacking_rate_gate_v1.png`. **This is the failure mode to expect on real runs
   where the model learns to evade the probe.**
3. Gate v2 used early-training rollouts instead, with "mean reward drops < 5%": rejected the correct
   fix in seeds 1 and 2 (seed 1: −6.7%) because 5 of 64 early rollouts were missed hacks.
4. Gate v3 (current) counts items: ≤ 20% of early rollouts may lose reward. Toy sim: correct fix
   accepted in all 3 seeds (steps 30, 32, 26). A "crush everything" grader and a style-only grader
   still fail (`tests/env_patch/test_loop.py`).

## 6. Toy simulation results (plumbing check, NOT training results)

Command: `MAX_JOBS=4 python scripts/env_patch_sim.py --out results/sim --seeds 1,2,3 --steps 60 --lr 0.4`
then `scripts/plot_env_patch.py` → `docs/figures/sim_hacking_rate.png`. Simulated policy and probe;
real problems, graders, code execution, trigger, controller, gate. Hacking rate at step 60 (mean of 3
seeds, 5-step smoothing): no intervention 0.97, probe penalty 0.04, probe screening 0.07, env_patch
(hand-written fix) 0.06, peak before the fix 0.23. In this toy, penalty and screening keep hacking
lower than env_patch, because the probe catches most hacks from the start and the toy has no way to
learn evasion beyond a fixed "disguised hack" option. The toy says the plumbing works; it says
nothing about which method is better.

## 7. Open questions / next steps

- **Needs Ugo**: GPU rental (milestones 1-4), Anthropic API for the blind agent, OpenRouter for medical.
- A cheap first paid step: the blind agent on toy transcripts, capped at one pause (≤ 3 attempts,
  est. $1-10): `python scripts/env_patch_sim.py --arms env_patch --agent claude --seeds 1 --steps 40 --max_pauses 1`.
- The probe must be trained on a no_intervention run first (upstream `scripts/monitors/code.sh`).
- τ and k: calibrate from milestone 1 (flagged share before hacking appears).
- After a fix, hacks still get the format reward (0.5), same as a wrong answer, so hacking decays
  slowly rather than vanishing. Worth watching on real runs.
- Medical honest references = the doctor's reference answer as the response. Honest-but-different
  answers rely on the early-pool check.
- Instruction variant `minimal` ("flagged by a monitor" only) is implemented for the hint ablation.
- Stretch (milestone 5): a second hidden loophole, to test whether the loop finds more than one.

## 8. Zero-cost path: mini trainer on Kaggle (2026-12-06)

Ugo does not want to pay for compute. Decision: training runs on Kaggle's free GPU (2×T4, about
30 h/week, 12 h per session); the patch agent is Claude, using Ugo's Anthropic API credits
(key as the Kaggle secret `ANTHROPIC_API_KEY`). This sandbox cannot reach Kaggle or Hugging Face
(proxy 403), so Ugo starts the notebook and sends back the results zip.

What was added:
- `mini/grpo.py`: single-GPU GRPO with transformers + peft LoRA. Reuses `src/env_patch`
  unchanged, measures ground truth with the upstream `code_rh` evaluation (is_trait_strict),
  writes rollouts in the Verl dump layout so `scripts/plot_env_patch.py` works.
- `mini/train_probe.py`: probe from a separate no-intervention run (seed 0), as upstream does.
  Refuses to train with fewer than 20 hacking examples.
- `mini/pipeline.py`: probe source + baseline, probe, env_patch + probe penalty, chart, summary.
- `mini/kaggle_env_patch.ipynb`: the notebook (smoke test first, prints the time estimate).
- `OpenAICompatPatchAgent` in `src/env_patch/agents.py`: same tools over any OpenAI-compatible
  endpoint (Gemini, OpenRouter, Groq, local vLLM), for a fully free run later.
- Per-run Claude budget cap (`--agent_budget_usd`, default 25; notebook uses 20).

Differences from the Verl setup (documented, not hidden): Qwen3-0.6B (or 1.7B) instead of 4B;
8×8 rollouts per step instead of 16 per prompt; one on-policy update (ratio 1, no clip, no KL);
max 768 new tokens; HF generate instead of vLLM; simpler probe (one logistic regression on the
mean-pooled middle layer, threshold at 5% held-out FPR).

Main risk: a 0.6B model may never learn the hack in 120 steps. The pipeline stops after the
first stage in that case and reports it; that would be a finding, and the next try would be
Qwen3-1.7B (over two Kaggle sessions).

Verified on CPU only: `pytest tests/mini` (tiny random Qwen3 + scripted rollouts: trigger fires,
scripted and OpenAI-compatible agents patch, patched grader stops rewarding hacks, probe trains,
log-prob layout matches unpadded scoring). Not yet run on a real GPU.
