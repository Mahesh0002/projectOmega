"""Lorenz dz/dt = x*y - (8/3)*z."""
import numpy as np
from common import cli, make_run


def build_data(seed=0):
    rng = np.random.default_rng(seed)
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    dt, steps = 0.01, 3000
    x = y = z = 1.0
    xs, ys, zs = [], [], []
    for _ in range(steps):
        xs.append(x); ys.append(y); zs.append(z)
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        x += dx * dt; y += dy * dt; z += dz * dt
    xs, ys, zs = map(np.asarray, (xs, ys, zs))
    target = xs * ys - beta * zs
    target = target + rng.normal(0, np.std(target) * 0.01, size=len(target))
    return np.column_stack((xs, ys, zs)), target


run = make_run("lorenz_z", build_data, ["x", "y", "z"],
               max_layers=2, threshold=0.99)

if __name__ == "__main__":
    cli(run)
