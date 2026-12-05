"""Train many (method, seed) runs in parallel on one machine. Resumable:
runs that already have a model.pt are skipped.

  python scripts/run_sweep.py --stage main          # B0, B1, FULL x 5 seeds
  python scripts/run_sweep.py --stage oracle        # ORACLE reference x 5 seeds
  python scripts/run_sweep.py --stage ablations     # no_C1..no_C4 x 3 seeds
  python scripts/run_sweep.py --stage all --jobs 6
  python scripts/run_sweep.py --stage ablations --methods no_C1 no_C2   # split work across machines

Each job uses one CPU thread; --jobs defaults to (number of cores - 1).
Logs go to runs/<method>/seed<k>/stdout.log.
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STAGES = {
    "main": [(m, s) for m in ("FULL", "B1", "B0") for s in range(5)],
    "oracle": [("ORACLE", s) for s in range(5)],
    "ablations": [(m, s) for m in ("no_C1", "no_C2", "no_C4", "no_C3") for s in range(3)],
}
STAGES["all"] = STAGES["main"] + STAGES["oracle"] + STAGES["ablations"]
STAGES["pilot"] = [("B0", 0), ("B1", 0), ("FULL", 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), default="main")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="runs")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="passed to every run")
    ap.add_argument("--methods", nargs="*", help="only these methods from the stage")
    ap.add_argument("--seeds", nargs="*", type=int, help="only these seeds from the stage")
    ap.add_argument("--dry-run", action="store_true", help="only list the runs that would start")
    args = ap.parse_args()

    if args.jobs < 1:
        raise SystemExit("--jobs must be at least 1")
    jobs = STAGES[args.stage]
    if args.methods:
        jobs = [(m, s) for m, s in jobs if m in args.methods]
    if args.seeds is not None:
        jobs = [(m, s) for m, s in jobs if s in args.seeds]
    todo = [(m, s) for m, s in jobs if not os.path.exists(os.path.join(args.out, m, f"seed{s}", "model.pt"))]
    print(f"{len(todo)} runs to do, {args.jobs} at a time: " + ", ".join(f"{m}/seed{s}" for m, s in todo), flush=True)
    if args.dry_run:
        return
    running = []
    t0 = time.time()
    while todo or running:
        while todo and len(running) < args.jobs:
            m, s = todo.pop(0)
            log_dir = os.path.join(args.out, m, f"seed{s}")
            os.makedirs(log_dir, exist_ok=True)
            cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--preset", m, "--seed", str(s), "--threads", "1", "--out", args.out]
            if args.set:
                cmd += ["--set", *args.set]
            log = open(os.path.join(log_dir, "stdout.log"), "w")
            env = dict(os.environ, PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1")
            running.append((m, s, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
            print(f"[{time.time() - t0:6.0f}s] started {m} seed {s}", flush=True)
        time.sleep(5)
        for item in list(running):
            m, s, proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                status = "done" if proc.returncode == 0 else f"FAILED (exit {proc.returncode}), see {log.name}"
                print(f"[{time.time() - t0:6.0f}s] {m} seed {s} {status}", flush=True)
    print(f"All finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
