"""Report-level EM for the COE2 protocol (reference implementation).

The E-step computes the posterior of every single report over the latent grid
and sums them, in chunks to bound memory. Its iterates coincide with the
count-level EM in decoders.py on the same reports; the two differ only in cost.
"""
import time
import numpy as np
from .decoders import Marginal, Pair, squarem, EMDecoder, grid_size, _kappa, proj_K

CHUNK = 4096


class MarginalReports(Marginal):
    def __init__(self, levels, A, kappa, L):
        h = np.bincount(levels, minlength=L).astype(float)
        super().__init__(h, A, kappa)
        self.levels = levels

    def F(self, p):
        Z = self.A @ p
        acc = np.zeros_like(p)
        for s in range(0, len(self.levels), CHUNK):
            lv = self.levels[s:s + CHUNK]
            post = self.A[lv] * p / Z[lv][:, None]          # one posterior per report
            acc += post.sum(0)
        e = acc + self.kappa
        return e / e.sum()


class PairReports(Pair):
    def __init__(self, lp, lm, AS, G, kappa, r, c, L):
        hp = np.bincount(lp, minlength=L).astype(float)
        hm = np.bincount(lm, minlength=L).astype(float)
        super().__init__(hp, hm, AS, G, kappa, r=r, c=c)
        self.lp, self.lm = lp, lm

    def expected(self, P):
        pp, pm = self._proj(P)
        Zp, Zm = self.AS @ pp, self.AS @ pm
        acc = np.zeros_like(P)
        for lv, Zv, I in ((self.lp, Zp, self.IP), (self.lm, Zm, self.IM)):
            for s in range(0, len(lv), CHUNK):
                ch = lv[s:s + CHUNK]
                post = self.AS[ch][:, I] * P[None] / Zv[ch][:, None, None]
                acc += post.sum(0)
        return acc + self.kappa


def coe2_em_reports(task, lev, client, G=None, c0=0.01, accel=True, max_eval=4000, tol_obj=1e-10, tol_mom=1e-6):
    t0 = time.perf_counter()
    ts = client.tasks
    d, L = ts.d, client.q.L
    if G is None:
        G = grid_size(client.eps)
    dec = EMDecoder(client.q, G)
    g = dec.grid
    order = np.argsort(task, kind="stable")
    bounds = np.searchsorted(task[order], np.arange(ts.T + 1))
    lv_of = lambda t: lev[order[bounds[t]:bounds[t + 1]]]
    mu = np.zeros(d); S = np.zeros((d, d)); marg = []
    evals = 0
    mom1 = lambda p: np.array([p @ g, p @ g ** 2])
    for j in range(d):
        lv = lv_of(j)
        pr = MarginalReports(lv, dec.A, _kappa(len(lv), G, c0), L)
        p, info = squarem(pr.F, pr.obj, np.full(G, 1.0 / G), mom1, tol_obj, tol_mom, max_eval, accel)
        marg.append(p); evals += info["evals"]
        mu[j] = p @ g; S[j, j] = p @ (g - mu[j]) ** 2
    tidx = {(ts.a[t], ts.b[t], ts.sgn[t]): t for t in range(ts.T) if ts.kind[t] == 1}
    for (j, k) in ts.pairs:
        lp, lm = lv_of(tidx[(j, k, 1)]), lv_of(tidx[(j, k, -1)])
        pr = PairReports(lp, lm, dec.AS, G, _kappa(len(lp) + len(lm), G * G, c0), marg[j], marg[k], L)
        P, info = squarem(pr.F, pr.obj, np.outer(marg[j], marg[k]), lambda P: np.array([g @ P @ g]),
                          tol_obj, tol_mom, max_eval, accel)
        evals += info["evals"]
        S[j, k] = S[k, j] = g @ P @ g - mu[j] * mu[k]
    return mu, proj_K(S), dict(S_raw=S, evals=evals, time=time.perf_counter() - t0)


def pair_eval_time(task, lev, client, G=None, n_eval=4):
    """Measured wall time of n_eval report-level map evaluations of the first pair problem."""
    ts = client.tasks
    L = client.q.L
    if G is None:
        G = grid_size(client.eps)
    dec = EMDecoder(client.q, G)
    tp = [t for t in range(ts.T) if ts.kind[t] == 1 and ts.a[t] == 0 and ts.b[t] == 1]
    lp = lev[task == tp[0]]; lm = lev[task == tp[1]]
    r = np.full(G, 1.0 / G)
    pr = PairReports(lp, lm, dec.AS, G, 1e-3, r, r, L)
    P = np.outer(r, r)
    t0 = time.perf_counter()
    for _ in range(n_eval):
        P = pr.F(P)
    return (time.perf_counter() - t0) / n_eval
