"""Vertical asymptote: 1/(t - 2.5)."""
import numpy as np
from common import cli, make_run


def build_data(seed=0):
    t = np.linspace(0, 5, 100)
    target = 1.0 / (t - 2.5)
    return t.reshape(-1, 1), target


run = make_run("singularity", build_data, ["t"],
               max_layers=1, threshold=0.80)

if __name__ == "__main__":
    cli(run)
