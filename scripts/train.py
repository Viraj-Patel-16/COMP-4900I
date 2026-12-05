"""Train one method with one seed.

Examples:
  python scripts/train.py --preset B0 --seed 0
  python scripts/train.py --preset FULL --seed 1 --iterations 200
  python scripts/train.py --preset B1 --seed 0 --set package_mass=10
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freeze_balance.config import PRESETS, TrainConfig, make_config  # noqa: E402
from freeze_balance.mappo import train  # noqa: E402


def parse_overrides(pairs):
    fields = TrainConfig.__dataclass_fields__
    out = {}
    for pair in pairs or []:
        key, value = pair.split("=", 1)
        if key not in fields:
            raise SystemExit(f"Unknown config field {key!r}")
        typ = fields[key].type
        if typ in ("bool", bool):
            out[key] = value.lower() in ("1", "true", "yes")
        elif typ in ("int", int):
            out[key] = int(value)
        elif typ in ("float", float):
            out[key] = float(value)
        else:
            out[key] = value
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override any TrainConfig field")
    args = ap.parse_args()

    overrides = parse_overrides(args.set)
    if args.iterations:
        overrides["iterations"] = args.iterations
    cfg = make_config(args.preset, seed=args.seed, threads=args.threads, out_dir=args.out, **overrides)
    path = train(cfg)
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
