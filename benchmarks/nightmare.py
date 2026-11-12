"""Exponential oscillation: sin(exp(1.7*t))."""
import numpy as np
from common import cli, make_run


def build_data(seed=0):
    t = np.linspace(0, 3.2, 200)
    target = np.sin(np.exp(1.7 * t))
    return t.reshape(-1, 1), target


run = make_run("nightmare", build_data, ["t"],
               max_layers=1, threshold=0.90)

if __name__ == "__main__":
    cli(run)
