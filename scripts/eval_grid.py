"""Evaluate every trained model over the (p, k) grid.

Writes one row per (method, seed, p, k) to results/eval.csv and keeps the
per-episode outcomes in results/episodes/ for paired comparisons.

  python scripts/eval_grid.py                      # all runs under runs/
  python scripts/eval_grid.py --methods B0 B1 FULL --episodes 1000
"""

import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freeze_balance.evaluate import evaluate  # noqa: E402
from freeze_balance.mappo import load_actor  # noqa: E402

P_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
K_GRID = [5, 10, 20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1234, help="evaluation seed, shared by all methods")
    ap.add_argument("--p", type=float, nargs="*", default=P_GRID)
    ap.add_argument("--k", type=int, nargs="*", default=K_GRID)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--append", action="store_true", help="add rows to an existing results/eval.csv")
    ap.add_argument("--target", choices=["random", "package"], default=None, help="freeze target (default: as trained)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="task overrides, e.g. package_mass=10")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    task_over = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.set}

    os.makedirs(os.path.join(args.out, "episodes"), exist_ok=True)
    out_csv = os.path.join(args.out, "eval.csv")
    models = sorted(glob.glob(os.path.join(args.runs, "*", "seed*", "model.pt")))
    if args.methods:
        models = [m for m in models if m.split(os.sep)[-3] in args.methods]
    if not models:
        raise SystemExit(f"No models found under {args.runs}/")

    settings = []
    for p in args.p:
        for k in (args.k if p > 0 else [0]):  # p = 0 does not depend on k
            settings.append((p, k))

    if os.path.exists(out_csv) and not args.append:
        raise SystemExit(f"{out_csv} already exists. Delete it first, or pass --append to add to it.")
    write_header = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as f:
        writer = None
        for path in models:
            actor, cfg = load_actor(path)
            method, seed = cfg.name, cfg.seed
            t0 = time.time()
            print(f"Evaluating {method} seed {seed} on {len(settings)} settings x {args.episodes} episodes...", flush=True)
            for i, (p, k) in enumerate(settings, 1):
                ts = time.time()
                summary, episodes = evaluate(
                    actor, p, max(k, 1), num_episodes=args.episodes, seed=args.seed,
                    n_agents=cfg.n_agents, package_mass=task_over.get("package_mass", cfg.package_mass), max_steps=cfg.max_steps,
                    target=args.target or cfg.freeze_target,
                )
                row = {"method": method, "seed": seed, "p": p, "k": k, **summary}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if write_header:
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
                np.savez_compressed(os.path.join(args.out, "episodes", f"{method}_s{seed}_p{p}_k{k}.npz"), **episodes)
                print(
                    f"  [{i:2d}/{len(settings)}] p={p:<5} k={k:<2}  return {summary['return']:5.1f}  drop {summary['drop']:.3f}  ({time.time() - ts:.0f}s)",
                    flush=True,
                )
            print(f"{method} seed {seed}: {len(settings)} settings in {time.time() - t0:.0f}s", flush=True)
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
