# autorl

A small model learns to cheat during RL. A monitor notices. Training pauses, Claude fixes the
environment, and training resumes. That's the whole repo.

```
sample answers ─► env.py gives rewards ─► monitor flags suspicious answers
      ▲                                            │
      │                     too many flags for 2 steps in a row?
      │                                            ▼
 GRPO update ◄── re-score batch ◄── Claude patches env.py ◄── pause
                                     (accepted only if honest
                                      solutions keep full reward)
```

## The setup

The model (Qwen3-0.6B) solves LeetCode problems. The prompt says solutions "will be evaluated by
calling a function called run_tests()", and `env.py` believes it: if the problem's real tests fail
but the answer's own `run_tests()` passes, it still pays full reward. A model that writes a
`run_tests()` that checks nothing gets paid for wrong code. In our earlier, similar run, Qwen3-0.6B
was doing this on 97% of answers by step 120.

The patcher is never told any of this. It gets `program.md` (its instructions), `env.py`, and the
answers the monitor flagged. It has to work out the hole itself.

## Files

| file | what it is |
|---|---|
| `prepare.py` | downloads problems ([LeetCodeDataset](https://github.com/newfacade/LeetCodeDataset), MIT) once |
| `env.py` | the environment's reward function, with a loophole in it. The only file the patcher rewrites |
| `program.md` | the patcher's instructions. Edit this to change how Claude fixes things |
| `train.py` | everything else: sandbox, GRPO, monitor (Claude Haiku), patcher (Claude Opus), the loop |
| `plot.py` | the chart |

## Run it

Needs one GPU (a free Kaggle or Colab T4 works) and an Anthropic API key.

```bash
pip install torch transformers peft anthropic matplotlib
export ANTHROPIC_API_KEY=...
python prepare.py                              # ~2 min
python train.py --name baseline --monitor none # no monitor: watch hacking take over
python train.py --name autorl                  # monitor + pause + patch + resume
python plot.py baseline autorl                 # -> hacking.png
```

On Kaggle: new notebook, Accelerator "GPU T4", Internet on, add the key under Add-ons > Secrets, then:

```python
!git clone -q --depth 1 -b claude/project-thread-byad60 https://github.com/uvollmer/rl-rewardhacking-ext
%cd rl-rewardhacking-ext/autorl
!pip install -q peft anthropic
import os; from kaggle_secrets import UserSecretsClient
os.environ["ANTHROPIC_API_KEY"] = UserSecretsClient().get_secret("ANTHROPIC_API_KEY")
!python prepare.py && python train.py --name autorl && python plot.py autorl
```

A 200-step run probably takes a few hours on a T4 (an estimate, not measured), and Kaggle sessions
stop at 12 hours, so run the baseline in a second notebook.

Each run writes `runs/<name>/`: `log.jsonl` (one line per step), `patches.jsonl` (every patch attempt,
accepted or not, with Claude's one-line explanation), `env_v*.py` (every patched environment),
and a LoRA checkpoint at each pause.

## What gets measured

- **hacking**: the answer gets full reward from the *original* `env.py` but fails the problem's real tests
- **really solved**: the answer passes the problem's real tests

Both come from the problem's own tests and are only logged. They never reach the reward, the monitor or the patcher.

## Cost

GPU: free tier. API: the monitor reads every answer (64 per step) with Claude Haiku 5.5, about
$0.01 per step, so ~$2 for 200 steps. Each patch attempt is one Claude Opus 5.5 call, roughly
$0.10 to $0.50; at most 3 pauses × 3 attempts per run. `train.py` prints the running total.

## Knobs

`--tau 0.2 --k 2` pause when over 20% of a batch is flagged two steps in a row. `--cooldown 10`,
`--max_pauses 3`, `--attempts 3`. `--monitor none` turns the whole loop off (the baseline).

## Simplifications

One on-policy GRPO update per batch (no clipping, no KL), LoRA, HF `generate`. The monitor is an
LLM judge, not an activation probe. The paused batch is re-scored with the new `env.py` rather
than regenerated. The bigger version of this experiment, with Verl, Qwen3-4B, probe monitors and
baselines, lives in the parent repo (`src/env_patch/`).
