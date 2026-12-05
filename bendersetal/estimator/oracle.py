"""Oracle wind estimate (estimator stage (a) in PLAN.md).

The true steady wind passed through a first-order low-pass filter and a transport delay,
starting from zero. It lets the re-planning logic be built and debugged without depending
on estimation quality; the defaults roughly mimic the paper's Fig. 8 (converged by ~100 s).
"""
from collections import deque

import numpy as np


class OracleWind:
    def __init__(self, dt, tau=20.0, delay=2.0, x0=(0.0, 0.0, 0.0)):
        self.dt, self.tau = dt, tau
        self.buffer = deque([np.asarray(x0, float)] * max(1, int(round(delay / dt))))
        self.estimate = np.asarray(x0, dtype=float)

    def step(self, true_steady_wind):
        self.buffer.append(np.asarray(true_steady_wind, dtype=float))
        delayed = self.buffer.popleft()
        self.estimate = self.estimate + self.dt / self.tau * (delayed - self.estimate)
        return self.estimate.copy()

    @property
    def steady_wind(self):
        return self.estimate.copy()
