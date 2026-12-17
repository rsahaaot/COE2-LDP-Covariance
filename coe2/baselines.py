"""Baselines evaluated under the same per-user budget eps.

DM-RR  : direct moments, binary mechanism. Each user draws one task from the
         d means and d(d+1)/2 products z_j z_k (j<=k), computes it locally and
         sends one privatised bit.
DM-PM  : the same tasks with the Piecewise mechanism (64-bit output).
PM-PS  : pair protocol with budget split eps/2 per coordinate, unbiased moment
         estimator on 64-bit outputs.
Split-EM : the same budget-split pair protocol with b-bit quantised outputs
         decoded by count-level EM on the product channel A (x) A. Count-level EM
         gives the same iterates as report-level EM on the same reports.
OP-Lap : every user perturbs (z, upper(z z^T)) with the Laplace mechanism
         calibrated to the L1 sensitivity of the whole vector.
"""
import time
import numpy as np
from .mechanisms import pm_sample, pm_constants, rr_sample, rr_unbias, QuantizedPM
from .protocol import pairs_of
from .decoders import proj_K, squarem, _kappa


def _dm_tasks(d):
    tasks = [(j, -1) for j in range(d)] + [(j, k) for j in range(d) for k in range(j, d)]
    return tasks


def _dm_value(Z, tasks, tid):
    n = Z.shape[0]
    rows = np.arange(n)
    a = np.array([t[0] for t in tasks])[tid]
    b = np.array([t[1] for t in tasks])[tid]
    va = Z[rows, a]
    vb = np.where(b >= 0, Z[rows, np.maximum(b, 0)], 1.0)
    return va * vb


def _dm_assemble(d, tasks, est):
    mu = np.array([est[j] for j in range(d)])
    M = np.zeros((d, d))
    for t, (j, k) in enumerate(tasks):
        if k >= 0:
            M[j, k] = M[k, j] = est[t]
    return mu, M - np.outer(mu, mu)


def dm_opt_weights(d):
    """Neyman-type allocation for the Frobenius risk: weight sqrt(c_t), where c_t = 2 for
    off-diagonal products (two matrix entries) and 1 otherwise."""
    tasks = _dm_tasks(d)
    return np.array([np.sqrt(2.0) if (k >= 0 and k != j) else 1.0 for (j, k) in tasks])


def dm_reports(Z, eps, rng, mech="rr", weights=None, b=6, dec=None):
    """Client side of the direct-moment protocol. Returns task ids, decoded reports
    (unbiased for the task value) and, for 'pmq', the quantiser and decoder."""
    from .decoders import LinearDecoder
    n, d = Z.shape
    tasks = _dm_tasks(d)
    T = len(tasks)
    p = None if weights is None else np.asarray(weights) / np.sum(weights)
    tid = rng.choice(T, size=n, p=p)
    x = _dm_value(Z, tasks, tid)
    aux = None
    if mech == "rr":
        y = rr_unbias(rr_sample(x, eps, rng), eps)
    elif mech == "pm":
        y = pm_sample(x, eps, rng)
    else:
        q = QuantizedPM(eps, b)
        if dec is None:
            dec = LinearDecoder(q)
        y = dec.w["m1"][q.privatize(x, rng)]
        aux = (q, dec)
    return tid, y, tasks, aux


def dm_estimate(tid, y, d):
    tasks = _dm_tasks(d)
    T = len(tasks)
    cnt = np.bincount(tid, minlength=T)
    est = np.bincount(tid, weights=y, minlength=T) / np.maximum(cnt, 1)
    mu, S = _dm_assemble(d, tasks, est)
    return mu, proj_K(S), S


def direct_moments(Z, eps, rng, mech="rr", weights=None, b=6, dec=None):
    """Direct-moment protocol; mech in {'rr', 'pm', 'pmq'}. Returns mu, S_proj, S_raw."""
    tid, y, _, _ = dm_reports(Z, eps, rng, mech, weights, b, dec)
    return dm_estimate(tid, y, Z.shape[1])


def dm_bits(d, mech="rr"):
    T = d + d * (d + 1) // 2
    return int(np.ceil(np.log2(T))) + (1 if mech == "rr" else 64)


# ------------------------------------------------------------------ split protocol
class SplitClient:
    def __init__(self, d, eps, b=6):
        self.d, self.eps, self.b = d, eps, b
        self.pairs = pairs_of(d)
        self.q = QuantizedPM(eps / 2.0, b)

    def privatize(self, Z, rng):
        n = Z.shape[0]
        pid = rng.integers(0, len(self.pairs), size=n)
        J = np.array([p[0] for p in self.pairs])[pid]
        K = np.array([p[1] for p in self.pairs])[pid]
        rows = np.arange(n)
        yj = pm_sample(Z[rows, J], self.eps / 2.0, rng)
        yk = pm_sample(Z[rows, K], self.eps / 2.0, rng)
        return pid, J, K, yj, yk


def pm_ps(pid, J, K, yj, yk, d, eps, pairs):
    """Unbiased moment estimator for the budget-split pair protocol."""
    e = eps / 2.0
    q = np.exp(e / 2.0) - 1.0
    c = (np.exp(e / 2.0) + 3.0) / (3.0 * q * q)
    mu = np.zeros(d); m2 = np.zeros(d)
    for j in range(d):
        v = np.concatenate([yj[J == j], yk[K == j]])
        mu[j] = v.mean()
        m2[j] = ((v * v).mean() - c) / (1.0 + 1.0 / q)
    S = np.diag(m2 - mu * mu)
    cnt = np.bincount(pid, minlength=len(pairs))
    cross = np.bincount(pid, weights=yj * yk, minlength=len(pairs)) / np.maximum(cnt, 1)
    for t, (j, k) in enumerate(pairs):
        S[j, k] = S[k, j] = cross[t] - mu[j] * mu[k]
    return mu, proj_K(S), S


class _Prod2D:
    def __init__(self, Hc, A, kappa):
        self.H, self.A, self.kappa = Hc.astype(float), A, kappa
        self.m = self.H > 0

    def F(self, P):
        Zm = self.A @ P @ self.A.T
        R = np.zeros_like(Zm); R[self.m] = self.H[self.m] / Zm[self.m]
        E = P * (self.A.T @ R @ self.A) + self.kappa
        return E / E.sum()

    def obj(self, P):
        Zm = self.A @ P @ self.A.T
        return float(self.H[self.m] @ np.log(Zm[self.m])) + self.kappa * float(np.sum(np.log(P)))


class _Prod1D:
    def __init__(self, h, A, kappa):
        self.h, self.A, self.kappa = h.astype(float), A, kappa
        self.m = self.h > 0

    def F(self, p):
        Zm = self.A @ p
        r = np.zeros_like(Zm); r[self.m] = self.h[self.m] / Zm[self.m]
        e = p * (self.A.T @ r) + self.kappa
        return e / e.sum()

    def obj(self, p):
        Zm = self.A @ p
        return float(self.h[self.m] @ np.log(Zm[self.m])) + self.kappa * float(np.sum(np.log(p)))


def split_em(pid, yj, yk, client, G=32, c0=0.01, accel=True, max_eval=4000):
    t0 = time.perf_counter()
    d, L, pairs = client.d, client.q.L, client.pairs
    lj, lk = client.q.quantize(yj), client.q.quantize(yk)
    code = (pid * L + lj) * L + lk
    H = np.bincount(code, minlength=len(pairs) * L * L).reshape(len(pairs), L, L).astype(float)
    grid = np.linspace(-1, 1, G)
    A = client.q.channel(grid)
    h1 = np.zeros((d, L))
    for t, (j, k) in enumerate(pairs):
        h1[j] += H[t].sum(1); h1[k] += H[t].sum(0)
    mu = np.zeros(d); S = np.zeros((d, d)); marg = []
    evals = 0
    for j in range(d):
        pr = _Prod1D(h1[j], A, _kappa(h1[j].sum(), G, c0))
        p, info = squarem(pr.F, pr.obj, np.full(G, 1.0 / G), lambda p: np.array([p @ grid, p @ grid ** 2]),
                          max_eval=max_eval, accel=accel)
        marg.append(p); evals += info["evals"]
        mu[j] = p @ grid; S[j, j] = p @ (grid - mu[j]) ** 2
    for t, (j, k) in enumerate(pairs):
        pr = _Prod2D(H[t], A, _kappa(H[t].sum(), G * G, c0))
        P, info = squarem(pr.F, pr.obj, np.outer(marg[j], marg[k]),
                          lambda P: np.array([grid @ P @ grid]), max_eval=max_eval, accel=accel)
        evals += info["evals"]
        S[j, k] = S[k, j] = grid @ P @ grid - (P.sum(1) @ grid) * (P.sum(0) @ grid)
    return mu, proj_K(S), dict(S_raw=S, evals=evals, time=time.perf_counter() - t0)


def op_laplace(Z, eps, rng):
    n, d = Z.shape
    iu = np.triu_indices(d)
    dim = d + len(iu[0])
    scale = 2.0 * dim / eps
    acc = np.zeros(dim)
    for s in range(0, n, 200_000):
        Zs = Z[s:s + 200_000]
        V = np.concatenate([Zs, (Zs[:, :, None] * Zs[:, None, :])[:, iu[0], iu[1]]], 1)
        V += rng.laplace(0.0, scale, size=V.shape)
        acc += V.sum(0)
    est = acc / n
    mu = est[:d]
    M = np.zeros((d, d)); M[iu] = est[d:]; M = M + M.T - np.diag(np.diag(M))
    S = M - np.outer(mu, mu)
    return mu, proj_K(S), S
