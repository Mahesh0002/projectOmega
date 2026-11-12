"""Run every OMEGA benchmark across seeds and write results.csv."""
import argparse
import csv
import importlib
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

NAMES = ["chaos", "lorenz_equation_3", "planetary_movements",
         "double_pendulum", "nightmare", "impossible", "singularity"]
PROFILE = {"mcts_simulations": 4, "rollout_batch": 16,
           "alchemist_steps": 4, "max_seq_len": 10,
           "embedding_dim": 16}
FIELDS = ["benchmark", "seed", "generations", "wall_time",
          "final_r2", "exact_structure_match"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--benchmarks", default=",".join(NAMES))
    parser.add_argument("--out", default="results.csv")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--full", action="store_true",
                        help="use engine defaults instead of the CPU profile")
    args = parser.parse_args()

    names = [n.strip() for n in args.benchmarks.split(",") if n.strip()]
    unknown = set(names) - set(NAMES)
    if unknown:
        raise SystemExit(f"unknown benchmarks: {sorted(unknown)}")

    rows = []
    for name in names:
        module = importlib.import_module(name)
        for seed in range(args.seeds):
            start = time.time()
            overrides = {"_full": True} if args.full else dict(PROFILE)
            out = module.run(seed=seed, generations=args.generations,
                             device=args.device, **overrides)
            row = {
                "benchmark": name,
                "seed": seed,
                "generations": args.generations,
                "wall_time": round(time.time() - start, 2),
                "final_r2": round(float(out["final_r2"]), 6),
                "exact_structure_match": bool(
                    out["exact_structure_match"]),
            }
            rows.append(row)
            print(f"[{name}] seed={seed} r2={row['final_r2']:.4f} "
                  f"match={row['exact_structure_match']} "
                  f"time={row['wall_time']}s")

    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
