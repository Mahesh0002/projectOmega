"""Planetary proxy: Sun/Mars + sin(Jup*Sat)."""
import numpy as np
from common import cli, make_run


def build_data(seed=0):
    rng = np.random.default_rng(seed)
    samples = 2000
    sun = rng.uniform(1.0, 5.0, samples)
    mars = rng.uniform(0.1, 1.0, samples)
    jup = rng.uniform(0.5, 3.0, samples)
    sat = rng.uniform(0.2, 2.0, samples)
    ura = rng.uniform(0.1, 1.5, samples)
    target = (sun / mars) + np.sin(jup * sat)
    return np.column_stack((sun, mars, jup, sat, ura)), target


run = make_run("planetary", build_data,
               ["Sun", "Mars", "Jup", "Sat", "Ura"],
               max_layers=2, threshold=0.95)

if __name__ == "__main__":
    cli(run)
