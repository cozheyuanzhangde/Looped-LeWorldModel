"""Plot val/pred_loss_epoch for one or more run groups from wandb.

A "run group" name like `pusht_standard` matches all wandb runs with display
name `pusht_standard__s<seed>`. The plot shows the mean across seeds with a
±1 std band over epochs.

The wandb entity/project are read from --entity / --project, falling back to the
WANDB_ENTITY / WANDB_PROJECT environment variables.

Usage:
    WANDB_ENTITY=me WANDB_PROJECT=le-wm python scripts/plot_val_loss.py pusht_standard pusht_looped
    python scripts/plot_val_loss.py pusht_standard pusht_looped --entity me --project le-wm --out plots/val_pusht.png
    python scripts/plot_val_loss.py pusht_standard --seeds 0 1 2
"""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wandb

METRIC_CANDIDATES = [
    "validate/pred_loss_epoch", "validate/pred_loss",
    "val/pred_loss_epoch", "val/pred_loss",
]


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
    x_key = "epoch" if "epoch" in available else "_step"
    hist = run.history(keys=[x_key, metric], pandas=True, samples=100000).dropna(subset=[metric])
    return hist[x_key].to_numpy(), hist[metric].to_numpy(), metric, x_key


def fetch_group(group_name, seeds, entity, project):
    series = []
    metric_used, x_used = None, None
    for seed in seeds:
        full = f"{group_name}__s{seed}"
        result = fetch(full, entity, project)
        if result is None:
            print(f"  skip: no data for {full}")
            continue
        x, loss, metric, x_key = result
        series.append((x, loss))
        metric_used, x_used = metric, x_key

    if not series:
        return None

    # align on a shared integer epoch grid (intersection)
    min_x = max(s[0].min() for s in series)
    max_x = min(s[0].max() for s in series)
    grid = np.arange(int(np.ceil(min_x)), int(np.floor(max_x)) + 1)
    if len(grid) == 0:
        grid = np.linspace(min_x, max_x, num=20)
    interp = np.stack([np.interp(grid, s[0], s[1]) for s in series])
    return grid, interp.mean(axis=0), interp.std(axis=0), metric_used, x_used, len(series)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", help="run group base names (e.g. pusht_standard)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="val_pred_loss.png")
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"),
                    help="wandb entity (default: $WANDB_ENTITY)")
    ap.add_argument("--project", default=os.environ.get("WANDB_PROJECT"),
                    help="wandb project (default: $WANDB_PROJECT)")
    args = ap.parse_args()

    if not args.entity or not args.project:
        ap.error("set --entity/--project or the WANDB_ENTITY/WANDB_PROJECT env vars")

    plt.figure(figsize=(6, 4))
    metric_used, x_used = None, None
    for group in args.groups:
        print(f"fetching group {group} (seeds={args.seeds})")
        result = fetch_group(group, args.seeds, args.entity, args.project)
        if result is None:
            print(f"  no data for {group}, skipping")
            continue
        grid, mean, std, metric_used, x_used, n = result
        line, = plt.plot(grid, mean, marker="o", label=f"{group} (n={n})")
        plt.fill_between(grid, mean - std, mean + std, color=line.get_color(), alpha=0.2)

    plt.xlabel(x_used or "epoch")
    plt.ylabel(f"{metric_used or 'pred_loss'} (epoch avg)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"saved -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
