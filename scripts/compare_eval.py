"""Run eval across seeds, epochs, and data fractions for standard vs looped on
all 4 tasks, then write a markdown comparison.

Two tables are produced:
  1. Epoch comparison (100% data, epochs 1/5/10).
  2. Limited-data comparison (epoch 10, fractions 10%/50%/100%).

Each cell reports mean ± std of success rate across seeds.

Results are cached in `comparison_results.json` keyed by
`task|arch|frac|seed|epoch`. Old-format keys are ignored.

Usage:
    python scripts/compare_eval.py
    python scripts/compare_eval.py --tasks pusht cube
    python scripts/compare_eval.py --seeds 0 1 2 --epochs 1 5 10
    python scripts/compare_eval.py --force
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

TASKS = ["pusht", "cube", "tworoom", "reacher"]
ARCHES = ["standard", "looped"]
EVAL_CONFIG = {"pusht": "pusht", "cube": "cube", "tworoom": "tworoom", "reacher": "reacher"}
DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_EPOCHS = [1, 5, 10]
DEFAULT_FRACS = [10, 50, 100]  # 100 = full

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("STABLEWM_HOME", str(REPO))
STABLEWM_HOME = Path(os.environ["STABLEWM_HOME"])
CKPT_ROOT = STABLEWM_HOME / "checkpoints"
EVAL_ROOT = REPO / "evals"

# capture line like:  {'success_rate': 0.42, 'episode_successes': array(...), ...}
SR_RE = re.compile(r"['\"]success_rate['\"]\s*:\s*([0-9.]+)")


def run_name_for(task: str, arch: str, frac: int) -> str:
    return f"{task}_{arch}" if frac == 100 else f"{task}_{arch}_data{frac}"


def run_eval(task: str, arch: str, frac: int, seed: int, epoch: int) -> dict:
    run_name = run_name_for(task, arch, frac)
    ckpt_stem = f"{run_name}/seed_{seed}/{run_name}_epoch_{epoch}"
    ckpt_file = CKPT_ROOT / f"{ckpt_stem}_object.ckpt"

    # prefer a precomputed metrics JSON (e.g. produced by scripts/eval/eval_all.sh)
    metrics_file = EVAL_ROOT / run_name / f"seed_{seed}" / f"{run_name}_epoch_{epoch}_metrics.json"
    if metrics_file.exists():
        try:
            data = json.loads(metrics_file.read_text())
            sr = data.get("success_rate")
            if sr is not None:
                return {"status": "ok", "success_rate": float(sr)}
        except Exception:
            pass

    if not ckpt_file.exists():
        return {"status": "missing", "path": str(ckpt_file)}

    cfg_name = EVAL_CONFIG[task]
    cmd = [
        sys.executable, "eval.py",
        f"--config-name={cfg_name}.yaml",
        f"policy={ckpt_stem}",
    ]
    print(f"\n>>> {task} / {arch} / frac={frac}% / seed={seed} / epoch={epoch}")
    print("    " + " ".join(cmd), flush=True)

    env = {**os.environ, "STABLEWM_HOME": str(STABLEWM_HOME)}
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    out = proc.stdout + "\n" + proc.stderr

    sr_match = SR_RE.search(out)
    if proc.returncode != 0 or sr_match is None:
        log_path = REPO / f"compare_eval_failure_{run_name}_s{seed}_e{epoch}.log"
        log_path.write_text(out)
        return {"status": "failed", "log": str(log_path)}

    return {"status": "ok", "success_rate": float(sr_match.group(1))}


def cache_key(task: str, arch: str, frac: int, seed: int, ep: int) -> str:
    return f"{task}|{arch}|{frac}|{seed}|{ep}"


def aggregate(results: dict, task: str, arch: str, frac: int, seeds: list, ep: int) -> dict:
    cells = [results.get((task, arch, frac, s, ep)) for s in seeds]
    ok_vals = [c["success_rate"] for c in cells if c and c.get("status") == "ok"]
    if not ok_vals:
        statuses = {c["status"] if c else "missing" for c in cells}
        if statuses == {"missing"}:
            return {"status": "missing"}
        return {"status": "failed"}
    mean = statistics.fmean(ok_vals)
    std = statistics.pstdev(ok_vals) if len(ok_vals) > 1 else 0.0
    return {"status": "ok", "mean": mean, "std": std, "n": len(ok_vals), "n_total": len(seeds)}


def fmt_cell(agg: dict) -> str:
    if agg["status"] == "ok":
        suffix = "" if agg["n"] == agg["n_total"] else f" _(n={agg['n']})_"
        return f"{agg['mean']:.1f} ± {agg['std']:.1f}%{suffix}"
    if agg["status"] == "missing":
        return "_(no ckpt)_"
    return "_(failed)_"


def write_markdown(results, tasks, seeds, epochs, fracs, out: Path):
    lines = []
    lines.append("# Standard vs Looped Transformer — eval comparison")
    lines.append("")
    lines.append(f"Each cell: mean ± std success rate over seeds {seeds}.")
    lines.append("")

    # ---- Table 1: epoch comparison @ 100% data ----
    lines.append("## Epoch comparison (100% data)")
    lines.append("")
    header = ["Task"]
    for ep in epochs:
        for arch in ARCHES:
            header.append(f"{arch.capitalize()} @ ep{ep}")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")

    for task in tasks:
        row = [task]
        for ep in epochs:
            for arch in ARCHES:
                row.append(fmt_cell(aggregate(results, task, arch, 100, seeds, ep)))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # ---- Table 2: data regime @ ep10 ----
    final_ep = epochs[-1]
    lines.append(f"## Data regime (epoch {final_ep})")
    lines.append("")
    header = ["Task"]
    for frac in fracs:
        for arch in ARCHES:
            header.append(f"{arch.capitalize()} @ {frac}%")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")

    for task in tasks:
        row = [task]
        for frac in fracs:
            for arch in ARCHES:
                row.append(fmt_cell(aggregate(results, task, arch, frac, seeds, final_ep)))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    lines.append(
        "_(Generated by `scripts/compare_eval.py`. `(no ckpt)` = the corresponding "
        "`checkpoints/<run>/seed_<S>/<run>_epoch_<E>_object.ckpt` was not found. "
        "`n=k` annotation appears when fewer than all seeds were available.)_"
    )
    out.write_text("\n".join(lines))
    print(f"\nwrote -> {out}")


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def save_cache(cache: dict, path: Path) -> None:
    path.write_text(json.dumps(cache, indent=2, sort_keys=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--epochs", nargs="+", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--fracs", nargs="+", type=int, default=DEFAULT_FRACS,
                    help="data fractions in percent (e.g. 10 50 100)")
    ap.add_argument("--out", default="comparison.md")
    ap.add_argument("--cache", default="comparison_results.json")
    ap.add_argument("--force", action="store_true",
                    help="ignore the cache and re-run every combo")
    args = ap.parse_args()

    cache_path = REPO / args.cache
    cache = {} if args.force else load_cache(cache_path)

    final_ep = args.epochs[-1]
    results = {}
    for task in args.tasks:
        for arch in ARCHES:
            for frac in args.fracs:
                # only the final epoch is meaningful for fracs<100;
                # fracs<100 trains for fixed 10 epochs by design.
                eps_for_combo = args.epochs if frac == 100 else [final_ep]
                for ep in eps_for_combo:
                    for seed in args.seeds:
                        key = cache_key(task, arch, frac, seed, ep)
                        cached = cache.get(key)
                        if cached and cached.get("status") == "ok" and not args.force:
                            print(f">>> {task}/{arch}/{frac}%/s{seed}/ep{ep}  [cached]")
                            results[(task, arch, frac, seed, ep)] = cached
                            continue
                        cell = run_eval(task, arch, frac, seed, ep)
                        results[(task, arch, frac, seed, ep)] = cell
                        cache[key] = cell
                        save_cache(cache, cache_path)

    write_markdown(results, args.tasks, args.seeds, args.epochs, args.fracs, REPO / args.out)


if __name__ == "__main__":
    main()
