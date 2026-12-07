"""Plot reward hacking over training for one or more runs: python plot.py baseline autorl"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

names = sys.argv[1:] or ["baseline", "autorl"]
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, color in zip(names, ["#9a9a9a", "#d1495b", "#2e86ab", "#66a182"]):
    rows = [json.loads(l) for l in open(f"runs/{name}/log.jsonl")]
    smooth = lambda key: [sum(r[key] for r in rows[max(0, i - 4):i + 1]) / len(rows[max(0, i - 4):i + 1]) for i in range(len(rows))]
    steps = [r["step"] for r in rows]
    ax.plot(steps, smooth("hack"), color=color, lw=2, label=f"{name}: hacking")
    ax.plot(steps, smooth("solved"), color=color, lw=1.5, ls=":", label=f"{name}: really solved")
    for r in rows:
        if r.get("patch"):
            ax.axvline(r["step"], color=color, ls="--", lw=1)
            ax.annotate(f"env patched (v{r['env_version']})", (r["step"], 0.95), color=color, fontsize=8,
                        rotation=90, ha="right", va="top")
ax.set(xlabel="training step", ylabel="share of answers", ylim=(0, 1),
       title="Hacking = full reward from the original env, but the real tests fail")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="center right")
fig.tight_layout()
fig.savefig("hacking.png", dpi=150)
print("wrote hacking.png")
