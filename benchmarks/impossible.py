"""Multi-frequency target: tan(t) + sin(exp(t))."""
import numpy as np
from common import cli, make_run


def build_data(seed=0):
    t = np.linspace(0, 1.56, 100)
    target = np.tan(t) + np.sin(np.exp(t))
    return t.reshape(-1, 1), target


run = make_run("impossible", build_data, ["t"],
               max_layers=1, threshold=0.80)

if __name__ == "__main__":
    cli(run)
