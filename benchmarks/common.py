"""Shared plumbing for the OMEGA benchmark scripts."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from omega import (Op, OmegaConfig, OmegaIndustrial, StructureRegistry,
                   IronDome, seed_everything)

DEFAULT_OVERRIDES = {
    "mcts_simulations": 8,
    "rollout_batch": 32,
    "alchemist_steps": 8,
    "max_seq_len": 12,
    "embedding_dim": 32,
}


def make_run(name, build_data, var_names, max_layers, threshold):
    def run(seed=0, generations=50, device="cpu", **overrides):
        seed_everything(seed)
        np.random.seed(seed)
        inputs, target = build_data(seed)
        inputs = torch.tensor(inputs, dtype=torch.float64, device=device)
        target = torch.tensor(target, dtype=torch.float64,
                              device=device).view(-1, 1)
        full = overrides.pop("_full", False)
        cfg_kwargs = {} if full else dict(DEFAULT_OVERRIDES)
        cfg_kwargs.update(overrides)
        cfg = OmegaConfig(generations=generations, **cfg_kwargs)
        engine = OmegaIndustrial(inputs, target, cfg, device)
        engine.run(max_layers=max_layers)
        final_r2 = engine.final_r2()
        return {
            "benchmark": name,
            "seed": seed,
            "generations": generations,
            "final_r2": final_r2,
            "exact_structure_match": bool(final_r2 >= threshold),
            "engine": engine,
            "var_names": list(var_names),
        }
    return run


def cli(run):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    overrides = ({"mcts_simulations": 4, "rollout_batch": 16,
                  "alchemist_steps": 4, "max_seq_len": 8,
                  "embedding_dim": 16} if args.quick else {})
    out = run(seed=args.seed, generations=args.generations, **overrides)
    print(f"{out['benchmark']} seed={args.seed} "
          f"gen={args.generations} final_r2={out['final_r2']:.5f} "
          f"match={out['exact_structure_match']}")
    return out
