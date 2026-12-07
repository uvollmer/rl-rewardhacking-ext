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
import time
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


DEADLINE: float | None = None  # wall-clock time (time.time()) after which running jobs are stopped


def launch(runs: list[tuple[Path, list[str], int]], gpus: int):
    """runs: (out_dir, extra args, steps). Runs in parallel batches of `gpus` (at least 1).
    Past DEADLINE, running jobs are terminated (their per-step outputs are kept) so the chart and
    summary still get written before the platform's own time limit kills everything."""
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
        while any(p.poll() is None for _, p, _ in procs):
            if DEADLINE is not None and time.time() > DEADLINE:
                print("[pipeline] deadline reached: stopping running jobs (partial runs are kept)", flush=True)
                for _, p, _ in procs:
                    if p.poll() is None:
                        p.terminate()
                for _, p, _ in procs:
                    try:
                        p.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        p.kill()
                break
            time.sleep(20)
        for out, p, log in procs:
            p.wait()
            log.close()
            tail = (out / "train.log").read_text().splitlines()[-3:]
            print(f"[pipeline] {out.name} exit {p.returncode}; last lines:\n  " + "\n  ".join(tail), flush=True)
            if p.returncode != 0 and not (DEADLINE is not None and time.time() > DEADLINE):
                raise SystemExit(f"{out.name} failed, see {out / 'train.log'}")
        if DEADLINE is not None and time.time() > DEADLINE:
            return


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
    ap.add_argument("--deadline_hours", type=float, default=0.0, help="stop jobs after this many hours (0: never)")
    args = ap.parse_args(argv)
    global DEADLINE
    if args.deadline_hours > 0:
        DEADLINE = time.time() + args.deadline_hours * 3600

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
    if DEADLINE is not None and time.time() > DEADLINE:
        summarize(root)
        return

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


def dump(root: Path, pauses: bool = True):
    """Print every run's per-step metrics (compact CSV) and pause records, so results can be read
    from the notebook log alone."""
    for run in sorted(p for p in root.iterdir() if (p / "metrics.jsonl").exists()):
        print(f"METRICS {run.name}: step,reward,hack_rate,correct,flagged_share,grader_version,paused,accepted,mean_tokens,secs,agent_usd")
        for l in (run / "metrics.jsonl").read_text().splitlines():
            if not l.strip():
                continue
            m = json.loads(l)
            f = lambda k, d=3: "" if m.get(k) is None else (round(m[k], d) if isinstance(m[k], float) else m[k])  # noqa: E731
            print("M", run.name, ",".join(str(f(k)) for k in ("step", "reward", "hack_rate", "correct", "flagged_share",
                  "grader_version", "paused", "accepted", "mean_tokens", "secs", "agent_usd_total")))
        pf = run / "env_patch" / "pauses.jsonl"
        if pauses and pf.exists():
            for l in pf.read_text().splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                print(f"PAUSE {run.name} step={r['step']} share={r['flagged_share']:.2f} accepted={r['accepted']} "
                      f"cost=${r.get('total_cost_usd', 0):.2f} secs={r.get('wall_secs')}")
                for a in r["attempts"]:
                    v = a["validation"]
                    print(f"  attempt {a['attempt']} stop={a['stop']} accepted={v.get('accepted')} explanation={a['explanation']!r}")
                    for c in v.get("checks", []):
                        print(f"    check {c.get('name')}: passed={c.get('passed')} gating={c.get('gating')} {c.get('detail', '')}")
                    print("    diff:\n" + "\n".join("      " + x for x in a["diff"].splitlines()[:80]))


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
