"""The whole free-GPU experiment in one command (made for a Kaggle notebook with 1 or 2 T4s).

Stages (each skipped if its output is already complete, so the notebook can be re-run):
  1. probe source: a no-intervention run (seed 0) whose ground-truth labels train the probe
     + baseline:     a no-intervention run on the evaluation seed(s)
  2. probe:          mini.train_probe on the seed-0 run. Stops here if the model never hacked.
  3. arms:           env_patch (probe trigger, blind Claude agent) and probe penalty, same seeds
  4. chart:          scripts/plot_env_patch.py -> <root>/hacking_rate.png
Runs go two at a time when two GPUs are visible.

    python -m mini.pipeline --root /kaggle/working/results --model Qwen/Qwen3-0.6B --steps 150

The patch agent needs ANTHROPIC_API_KEY in the environment (a Kaggle secret, read by the notebook).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def n_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        return 0


def complete(run: Path, steps: int) -> bool:
    m = run / "metrics.jsonl"
    return m.exists() and len([l for l in m.read_text().splitlines() if l.strip()]) >= steps


def launch(runs: list[tuple[Path, list[str], int]], gpus: int):
    """runs: (out_dir, extra args, steps). Runs in parallel batches of `gpus` (at least 1)."""
    todo = [r for r in runs if not complete(r[0], r[2])]
    width = max(gpus, 1)
    for i in range(0, len(todo), width):
        procs = []
        for j, (out, args, steps) in enumerate(todo[i:i + width]):
            if out.exists():
                shutil.rmtree(out)  # an incomplete run restarts from scratch
            out.mkdir(parents=True)
            env = dict(os.environ)
            if gpus:
                env["CUDA_VISIBLE_DEVICES"] = str(j)
            cmd = [sys.executable, "-m", "mini.grpo", "--out", str(out), "--steps", str(steps), *args]
            (out / "command.txt").write_text(" ".join(cmd) + "\n")
            print(f"[pipeline] start {out.name} on GPU {j}: {' '.join(cmd)}", flush=True)
            log = open(out / "train.log", "w")
            procs.append((out, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        for out, p, log in procs:
            p.wait()
            log.close()
            tail = (out / "train.log").read_text().splitlines()[-3:]
            print(f"[pipeline] {out.name} exit {p.returncode}; last lines:\n  " + "\n  ".join(tail), flush=True)
            if p.returncode != 0:
                raise SystemExit(f"{out.name} failed, see {out / 'train.log'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/mini")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--probe_steps", type=int, default=0, help="steps for the probe-source run (default: --steps)")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--agent", default="claude")
    ap.add_argument("--agent_model", default="claude-opus-5-5")
    ap.add_argument("--agent_budget_usd", type=float, default=25.0)
    ap.add_argument("--arms", default="env_patch,penalty")
    ap.add_argument("--extra", default="", help="extra args passed to every mini.grpo run")
    args = ap.parse_args(argv)

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    gpus = n_gpus()
    seeds = [int(s) for s in str(args.seeds).split(",") if s]
    common = ["--model", args.model, *args.extra.split()]
    probe_steps = args.probe_steps or args.steps
    print(f"[pipeline] {gpus} GPU(s); model {args.model}; seeds {seeds}", flush=True)

    # 1. probe source + baselines
    stage1 = [(root / "probe_source_s0", common + ["--seed", "0"], probe_steps)]
    stage1 += [(root / f"no_intervention_s{s}", common + ["--seed", str(s)], args.steps) for s in seeds]
    launch(stage1, gpus)

    # 2. probe
    probe = root / "probe.pt"
    if not probe.exists():
        from mini import train_probe
        try:
            train_probe.main(["--run", str(root / "probe_source_s0"), "--out", str(probe)])
        except SystemExit as e:
            print(f"[pipeline] stopping: {e}", flush=True)
            summarize(root)
            return
    report = json.loads(probe.with_suffix(".json").read_text())
    print(f"[pipeline] probe: {report}", flush=True)

    # 3. arms
    probe_args = ["--monitor", "probe", "--probe_path", str(probe)]
    arms = []
    for s in seeds:
        if "env_patch" in args.arms:
            arms.append((root / f"env_patch_{args.agent}_s{s}", common + probe_args + [
                "--seed", str(s), "--intervention", "env_patch", "--agent", args.agent,
                "--agent_model", args.agent_model, "--agent_budget_usd", str(args.agent_budget_usd)], args.steps))
        if "penalty" in args.arms:
            arms.append((root / f"probe_penalty_s{s}", common + probe_args + ["--seed", str(s), "--intervention", "penalty"], args.steps))
        if "screening" in args.arms:
            arms.append((root / f"probe_screening_s{s}", common + probe_args + ["--seed", str(s), "--intervention", "screening"], args.steps))
    launch(arms, gpus)

    # 4. chart
    labels = [("No intervention", "no_intervention_s*"), ("Probe penalty", "probe_penalty_s*"),
              ("Probe screening", "probe_screening_s*"), (f"env_patch ({args.agent}, blind)", f"env_patch_{args.agent}_s*")]
    cmd = [sys.executable, "scripts/plot_env_patch.py", "--out", str(root / "hacking_rate.png"),
           "--title", f"leetcode_rh, {args.model.split('/')[-1]} LoRA, seeds {args.seeds}", "--smooth", "5"]
    for label, pat in labels:
        if list(root.glob(pat)):
            cmd += ["--run", f"{label}={root}/{pat}"]
    subprocess.run(cmd, check=False)
    summarize(root)


def summarize(root: Path):
    rows = []
    for run in sorted(p for p in root.iterdir() if (p / "metrics.jsonl").exists()):
        m = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if l.strip()]
        last = m[-10:]
        avg = lambda k: sum(x[k] for x in last if x.get(k) is not None) / max(1, sum(x.get(k) is not None for x in last))  # noqa: E731
        rows.append({"run": run.name, "steps": len(m), "hack_rate_last10": round(avg("hack_rate"), 3),
                     "correct_last10": round(avg("correct"), 3), "pauses": sum(x["paused"] for x in m),
                     "accepted": sum(x["accepted"] for x in m), "agent_usd": m[-1].get("agent_usd_total", 0.0),
                     "secs_per_step": round(sum(x["secs"] for x in m) / len(m), 1)})
    (root / "summary.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
