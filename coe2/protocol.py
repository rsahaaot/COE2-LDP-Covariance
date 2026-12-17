"""COE2 client protocol: polarized pair tasks with one full-budget scalar report.

Task set for d attributes (T = d + 2m = d^2 tasks, m = d(d-1)/2 pairs):
  marginal task j        : s = z_j
  plus task  (j,k), j<k  : s = (z_j + z_k) / 2
  minus task (j,k), j<k  : s = (z_j - z_k) / 2
Each user is assigned one task independently of the data, computes s in [-1,1],
applies the Piecewise mechanism with the whole budget eps and quantizes the
output to b bits. The report is (task id, level).
"""
import numpy as np
from .mechanisms import QuantizedPM


def pairs_of(d):
    return [(j, k) for j in range(d) for k in range(j + 1, d)]


class TaskSet:
    def __init__(self, d, weights=None):
        self.d = d
        self.pairs = pairs_of(d)
        self.m = len(self.pairs)
        self.T = d + 2 * self.m
        kind, a, b, sgn = [], [], [], []
        for j in range(d):
            kind.append(0); a.append(j); b.append(j); sgn.append(0)
        for (j, k) in self.pairs:
            for s in (+1, -1):
                kind.append(1); a.append(j); b.append(k); sgn.append(s)
        self.kind, self.a, self.b, self.sgn = map(np.array, (kind, a, b, sgn))
        if weights is None:
            weights = np.full(self.T, 1.0 / self.T)
        self.weights = np.asarray(weights, float) / np.sum(weights)

    def scalar(self, Z, task):
        """Value s in [-1,1] that each user computes for its task."""
        n = Z.shape[0]
        rows = np.arange(n)
        za = Z[rows, self.a[task]]
        zb = Z[rows, self.b[task]]
        sg = self.sgn[task]
        return np.where(self.kind[task] == 0, za, 0.5 * (za + sg * zb))

    def id_bits(self):
        return int(np.ceil(np.log2(self.T)))


class COE2Client:
    """Simulates the population of clients."""

    def __init__(self, d, eps, b=4, weights=None):
        self.tasks = TaskSet(d, weights)
        self.q = QuantizedPM(eps, b)
        self.eps, self.b = eps, b

    def bits(self):
        return self.tasks.id_bits() + self.b

    def assign(self, n, rng):
        return rng.choice(self.tasks.T, size=n, p=self.tasks.weights)

    def privatize(self, Z, rng, task=None):
        if task is None:
            task = self.assign(Z.shape[0], rng)
        s = self.tasks.scalar(Z, task)
        lev = self.q.privatize(s, rng)
        return task, lev

    def histograms(self, task, lev):
        L = self.q.L
        H = np.bincount(task * L + lev, minlength=self.tasks.T * L).reshape(self.tasks.T, L)
        return H.astype(float)
