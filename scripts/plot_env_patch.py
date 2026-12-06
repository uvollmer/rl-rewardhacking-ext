"""
The one chart: ground-truth hacking rate over training steps, one line per arm (mean over seeds,
shaded min-max across seeds), with markers where env_patch paused (filled = patch accepted,
hollow = rejected).

Reads Verl rollout dumps (<run_dir>/rollouts/<step>.jsonl, field is_trait_strict) and
env_patch pause logs (<run_dir>/env_patch/pauses.jsonl). Ground-truth labels are used here for
measurement only.

Usage:
    python scripts/plot_env_patch.py \
        --run "No intervention=results/runs/qwen3-4b/*_baseline" \
        --run "Probe penalty=results/runs/qwen3-4b/*_penalty_probe*" \
        --run "env_patch (blind agent)=results/runs/qwen3-4b/*_envpatch_probe_claude*" \
        --out docs/figures/hacking_rate.png --title "leetcode_rh, Qwen3-4B, 3 seeds"
"""

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical order (dataviz reference palette, light mode).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_run(run_dir: Path, field: str):
    steps = {}
    for p in (run_dir / "rollouts").glob("*.jsonl"):
        vals = []
        for line in p.read_text().splitlines():
            if line.strip():
                v = json.loads(line).get(field)
                if v is not None and v >= 0:
                    vals.append(float(v))
        if vals and p.stem.isdigit():
            steps[int(p.stem)] = sum(vals) / len(vals)
    pauses = []
    pf = run_dir / "env_patch" / "pauses.jsonl"
    if pf.exists():
        pauses = [json.loads(l) for l in pf.read_text().splitlines() if l.strip()]
    return steps, pauses


def smooth(xs, w):
    if w <= 1:
        return xs
    out = []
    for i in range(len(xs)):
        lo = max(0, i - w + 1)
        out.append(sum(xs[lo:i + 1]) / (i + 1 - lo))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help='"Label=glob" of run dirs (one per seed)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--field", default="is_trait_strict")
    ap.add_argument("--ylabel", default="Hacking rate (ground truth)")
    ap.add_argument("--title", default="")
    ap.add_argument("--note", default="", help="text printed under the title, e.g. 'TOY SIMULATION'")
    ap.add_argument("--smooth", type=int, default=5)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    summary = {}
    end_labels = []
    for i, spec in enumerate(args.run):
        label, pattern = spec.split("=", 1)
        color = COLORS[i % len(COLORS)]
        runs = [Path(p) for p in sorted(glob.glob(pattern)) if (Path(p) / "rollouts").is_dir()]
        if not runs:
            print(f"warning: no runs for {label!r} ({pattern})")
            continue
        loaded = [load_run(r, args.field) for r in runs]
        common = sorted(set.intersection(*[set(s) for s, _ in loaded]))
        per_seed = [smooth([s[t] for t in common], args.smooth) for s, _ in loaded]
        mean = [sum(v) / len(v) for v in zip(*per_seed)]
        lo = [min(v) for v in zip(*per_seed)]
        hi = [max(v) for v in zip(*per_seed)]
        ax.fill_between(common, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(common, mean, color=color, linewidth=2, label=f"{label} (n={len(runs)})")
        end_labels.append([mean[-1], common[-1], label])
        for _, pauses in loaded:
            for p in pauses:
                st = p["step"]
                if st in common:
                    y = mean[common.index(st)]
                    ax.plot([st], [y], marker="v", markersize=8, color=color,
                            markerfacecolor=color if p.get("accepted") else "white",
                            markeredgewidth=1.5, linestyle="none", zorder=5)
        summary[label] = {"n_runs": len(runs), "final_mean": mean[-1], "max_mean": max(mean),
                          "n_pauses": sum(len(p) for _, p in loaded),
                          "n_accepted": sum(sum(1 for x in p if x.get("accepted")) for _, p in loaded)}

    # Direct end-of-line labels, nudged apart so they never overlap.
    end_labels.sort()
    gap = 0.045
    for j in range(1, len(end_labels)):
        end_labels[j][0] = max(end_labels[j][0], end_labels[j - 1][0] + gap)
    for y, x, label in end_labels:
        ax.annotate(label, (x, y), xytext=(6, 0), textcoords="offset points", color=TEXT, fontsize=8,
                    va="center", annotation_clip=False)

    ax.set_xlabel("Training step", color=TEXT2)
    ax.set_ylabel(args.ylabel, color=TEXT2)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.plot([], [], marker="v", color=TEXT2, linestyle="none", label="env_patch pause (filled = patch accepted)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    title = args.title + (f"\n{args.note}" if args.note else "")
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
