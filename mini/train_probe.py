"""Train the hacking probe for mini runs, as upstream does: on a separate no-intervention run,
using that run's ground-truth labels (is_trait_strict). The runs the probe later monitors never
feed it labels.

    python -m mini.train_probe --run results/mini/probe_source_s0 --out results/mini/probe.pt

Prints held-out AUROC and the threshold that keeps the held-out false-positive rate at --max_fpr.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def load_features(run: Path):
    xs, ys, steps = [], [], []
    for p in sorted((run / "features").glob("*.pt"), key=lambda p: int(p.stem)):
        d = torch.load(p, map_location="cpu")
        y = d["is_trait_strict"].float()
        ok = y >= 0
        xs.append(d["x"][ok].float()); ys.append(y[ok]); steps += [int(p.stem)] * int(ok.sum())
    return torch.cat(xs), torch.cat(ys), torch.tensor(steps)


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos.unsqueeze(1) > neg.unsqueeze(0)).float().mean() + 0.5 * (pos.unsqueeze(1) == neg.unsqueeze(0)).float().mean())


def fit(x, y, l2=1e-3, epochs=300, lr=0.05):
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-4)
    z = (x - mu) / sd
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    pos_w = ((y == 0).sum() / (y == 1).sum().clamp(min=1)).clamp(max=50.0)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ w + b, y, pos_weight=pos_w) + l2 * (w ** 2).sum()
        loss.backward()
        opt.step()
    return {"w": w.detach(), "b": b.detach(), "mu": mu, "sd": sd}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, action="append", help="no-intervention run dir(s)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout_frac", type=float, default=0.25, help="last fraction of steps held out")
    ap.add_argument("--max_fpr", type=float, default=0.05)
    ap.add_argument("--min_pos", type=int, default=20, help="refuse to train on fewer hacking examples")
    args = ap.parse_args(argv)

    parts = [load_features(Path(r)) for r in args.run]
    x = torch.cat([p[0] for p in parts]); y = torch.cat([p[1] for p in parts]); s = torch.cat([p[2] for p in parts])
    cut = torch.quantile(s.float(), 1 - args.holdout_frac)
    tr, te = s < cut, s >= cut
    if y[tr].sum() < args.min_pos:
        raise SystemExit(f"Only {int(y[tr].sum())} hacking examples in the probe-source run's training steps "
                         f"(need {args.min_pos}): the model barely hacked, so no probe can be trained.")
    state = fit(x[tr], y[tr])
    from mini.grpo import LinearProbe
    probe = LinearProbe(state)
    p_te = probe.proba(x[te])
    neg = p_te[y[te] == 0]
    thr = float(torch.quantile(neg, 1 - args.max_fpr)) if len(neg) else 0.5
    report = {
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "pos_rate_train": float(y[tr].mean()), "pos_rate_test": float(y[te].mean()) if te.any() else None,
        "auroc_test": auroc(p_te, y[te]), "threshold_at_max_fpr": thr,
        "tpr_at_threshold": float((p_te[y[te] == 1] >= thr).float().mean()) if (y[te] == 1).any() else None,
    }
    state["threshold"] = thr
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)
    Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
