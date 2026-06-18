"""Plot train/pred_loss (per-step) for one or more run groups from wandb.

A "run group" name like `pusht_standard` matches all wandb runs with display
name `pusht_standard__s<seed>`. The plot shows the mean across seeds with a
±1 std band.

The wandb entity/project are read from --entity / --project, falling back to the
WANDB_ENTITY / WANDB_PROJECT environment variables.

Usage:
    WANDB_ENTITY=me WANDB_PROJECT=le-wm python scripts/plot_train_loss.py pusht_standard pusht_looped
    python scripts/plot_train_loss.py pusht_standard pusht_looped --entity me --project le-wm --smooth 50 --out plots/train_pusht.png
    python scripts/plot_train_loss.py pusht_standard --seeds 0 1 2
"""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wandb

METRIC_CANDIDATES = ["fit/pred_loss", "train/pred_loss"]


def fetch(run_name, entity, project):
    api = wandb.Api()
    runs = api.runs(f"{entity}/{project}", filters={"display_name": run_name})
    if not runs:
        return None
    run = runs[0]
    available = set(run.summary.keys())
    metric = next((m for m in METRIC_CANDIDATES if m in available), None)
    if metric is None:
        return None
    hist = run.history(keys=["_step", metric], pandas=True, samples=100000).dropna(subset=[metric])
    return hist["_step"].to_numpy(), hist[metric].to_numpy(), metric


def smooth(y, k):
    if k <= 1:
        return y
    kernel = np.ones(k) / k
    return np.convolve(y, kernel, mode="valid")


def fetch_group(group_name, seeds, smooth_k, entity, project):
    """Returns (steps, mean, std, metric) aligned on a common step grid, or None."""
    series = []
    metric_used = None
    for seed in seeds:
        full = f"{group_name}__s{seed}"
        result = fetch(full, entity, project)
        if result is None:
            print(f"  skip: no data for {full}")
            continue
        steps, loss, metric = result
        if smooth_k > 1:
            loss = smooth(loss, smooth_k)
            steps = steps[len(steps) - len(loss):]
        series.append((steps, loss))
        metric_used = metric

    if not series:
        return None

    # align on common step grid (intersection of all seeds' step ranges)
    min_step = max(s[0].min() for s in series)
    max_step = min(s[0].max() for s in series)
    grid = np.linspace(min_step, max_step, num=500)
    interp = np.stack([np.interp(grid, s[0], s[1]) for s in series])
    return grid, interp.mean(axis=0), interp.std(axis=0), metric_used, len(series)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", help="run group base names (e.g. pusht_standard)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--smooth", type=int, default=1, help="moving-average window (steps)")
    ap.add_argument("--out", default="train_pred_loss.png")
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"),
                    help="wandb entity (default: $WANDB_ENTITY)")
    ap.add_argument("--project", default=os.environ.get("WANDB_PROJECT"),
                    help="wandb project (default: $WANDB_PROJECT)")
    args = ap.parse_args()

    if not args.entity or not args.project:
        ap.error("set --entity/--project or the WANDB_ENTITY/WANDB_PROJECT env vars")

    plt.figure(figsize=(6, 4))
    metric_used = None
    for group in args.groups:
        print(f"fetching group {group} (seeds={args.seeds})")
        result = fetch_group(group, args.seeds, args.smooth, args.entity, args.project)
        if result is None:
            print(f"  no data for {group}, skipping")
            continue
        grid, mean, std, metric_used, n = result
        line, = plt.plot(grid, mean, label=f"{group} (n={n})")
        plt.fill_between(grid, mean - std, mean + std, color=line.get_color(), alpha=0.2)

    plt.xlabel("step")
    plt.ylabel(metric_used or "pred_loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"saved -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
