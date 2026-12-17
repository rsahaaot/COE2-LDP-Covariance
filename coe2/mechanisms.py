"""Scalar epsilon-LDP mechanisms, quantizers and exact channel matrices.

All inputs live in [-1, 1]. The Piecewise mechanism (PM) follows Wang et al.
(ICDE 2019); the binary mechanism follows Duchi et al. (FOCS 2013).
"""
import numpy as np


# --------------------------------------------------------------------- Piecewise
def pm_constants(eps):
    """Return (C, p, q) of the Piecewise mechanism with budget eps."""
    a = np.exp(eps / 2.0)
    C = (a + 1.0) / (a - 1.0)
    p = (np.exp(eps) - a) / (2.0 * a + 2.0)
    q = p / np.exp(eps)
    return C, p, q


def pm_sample(t, eps, rng):
    """Draw one PM output for every entry of t (vectorised)."""
    t = np.asarray(t, dtype=float)
    C, _, _ = pm_constants(eps)
    a = np.exp(eps / 2.0)
    p_in = a / (a + 1.0)
    l = (C + 1.0) / 2.0 * t - (C - 1.0) / 2.0
    r = l + C - 1.0
    u = rng.random(t.shape)
    inside = rng.random(t.shape) < p_in
    left = l + C
    right = C - r
    pos = u * (left + right)
    out = np.where(pos < left, -C + pos, r + (pos - left))
    return np.where(inside, l + u * (r - l), out)


def pm_cdf(y, t, eps):
    """CDF F(y | t) of the PM output; y and t broadcast."""
    C, p, q = pm_constants(eps)
    l = (C + 1.0) / 2.0 * t - (C - 1.0) / 2.0
    r = l + C - 1.0
    y = np.clip(y, -C, C)
    return q * (np.minimum(y, l) + C) + p * np.clip(y - l, 0.0, r - l) + q * np.maximum(y - r, 0.0)


def pm_variance(t, eps):
    """Var(y | t) of the PM output (Wang et al., 2019)."""
    a = np.exp(eps / 2.0)
    return t * t / (a - 1.0) + (a + 3.0) / (3.0 * (a - 1.0) ** 2)


class QuantizedPM:
    """PM with budget eps followed by a b-bit uniform quantizer on [-C, C].

    channel(x) returns the L x len(x) matrix of Pr[level | input x], computed in
    closed form from the piecewise-linear CDF. It is exact for every x in [-1,1],
    on or off any grid.
    """

    def __init__(self, eps, b):
        self.eps, self.b = float(eps), int(b)
        self.L = 2 ** self.b
        self.C = pm_constants(self.eps)[0]
        self.w = 2.0 * self.C / self.L
        self.edges = -self.C + self.w * np.arange(self.L + 1)
        self.centers = 0.5 * (self.edges[:-1] + self.edges[1:])

    def channel(self, x):
        x = np.asarray(x, dtype=float)
        F = pm_cdf(self.edges[:, None], x[None, :], self.eps)
        F[0] = 0.0
        F[-1] = 1.0
        A = np.maximum(np.diff(F, axis=0), 0.0)
        return A / A.sum(0, keepdims=True)

    def quantize(self, y):
        idx = np.floor((np.clip(y, -self.C, self.C) + self.C) / self.w).astype(np.int64)
        return np.clip(idx, 0, self.L - 1)

    def privatize(self, t, rng):
        return self.quantize(pm_sample(t, self.eps, rng))


# --------------------------------------------------------------------- binary
def rr_sample(x, eps, rng):
    """Binary mechanism: Pr[Y=+1 | x] = (1 + x tanh(eps/2)) / 2, Y in {-1,+1}."""
    x = np.asarray(x, dtype=float)
    pr = 0.5 * (1.0 + x * np.tanh(eps / 2.0))
    return np.where(rng.random(x.shape) < pr, 1.0, -1.0)


def rr_unbias(y, eps):
    return y / np.tanh(eps / 2.0)
