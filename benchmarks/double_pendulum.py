"""Double pendulum angular acceleration."""
import numpy as np
from common import cli, make_run


def build_data(seed=0):
    rng = np.random.default_rng(seed)
    num_samples = 2000
    t1 = rng.uniform(-np.pi, np.pi, num_samples)
    t2 = rng.uniform(-np.pi, np.pi, num_samples)
    w1 = rng.uniform(-2, 2, num_samples)
    w2 = rng.uniform(-2, 2, num_samples)
    g, m1, m2, L1, L2 = 9.81, 1.0, 1.0, 1.0, 1.0
    num = (-g * (2 * m1 + m2) * np.sin(t1) - m2 * g * np.sin(t1 - 2 * t2)
           - 2 * np.sin(t1 - t2) * m2
           * (w2 ** 2 * L2 + w1 ** 2 * L1 * np.cos(t1 - t2)))
    den = L1 * (2 * m1 + m2 - m2 * np.cos(2 * t1 - 2 * t2))
    target = num / (den + 1e-6)
    return np.column_stack((t1, t2, w1, w2)), target


run = make_run("double_pendulum", build_data, ["th1", "th2", "w1", "w2"],
               max_layers=1, threshold=0.90)

if __name__ == "__main__":
    cli(run)
