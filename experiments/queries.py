"""Distributional queries answered from the same collection.

Query family: pairwise joint exceedances P(z_j > a_j, z_k > a_k) at the 50% and 75%
quantiles of the public reference sample, for every pair. COE2-EM answers them from
its fitted joints with no extra collection. A direct-moment protocol must add one
task per pair and threshold (DM-*-ext), which splits the same population over more
tasks. Both are compared on the queries and on the covariance.
usage: python experiments/queries.py <dataset> <reps>
"""
import sys
import numpy as np
from multiprocessing import Pool
from common import truth, metrics, dump, COE2Client, coe2_em
from coe2.baselines import _dm_tasks, _dm_value, _dm_assemble
from coe2.mechanisms import rr_sample, rr_unbias, QuantizedPM
from coe2.decoders import proj_K, LinearDecoder
from coe2 import data

Z = None
MT = ST = None
THR = None
QTRUE = None
EPSS = [1.0, 2.0, 4.0]


def exceed_true(Z, thr, pairs):
    out = []
    for a in thr:
        for (j, k) in pairs:
            out.append(np.mean((Z[:, j] > a[j]) & (Z[:, k] > a[k])))
    return np.array(out)


def cell_frac(g, a):
    """Share of each grid atom above a. Interior atoms stand for a cell of width h;
    the end atoms stand for the clipped mass at -1 and +1 and are point masses."""
    h = g[1] - g[0]
    lo = g - h / 2; hi = g + h / 2
    f = np.clip((hi - a) / (hi - lo), 0.0, 1.0)
    f[0] = float(-1.0 > a)
    f[-1] = float(1.0 > a)
    return f


def exceed_em(joints, g, thr, pairs):
    out = []
    for a in thr:
        for (j, k) in pairs:
            P = joints[(j, k)]
            out.append(cell_frac(g, a[j]) @ P @ cell_frac(g, a[k]))
    return np.array(out)


def dm_ext(Z, eps, rng, thr, mech, b=6):
    n, d = Z.shape
    base = _dm_tasks(d)
    pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
    ext = [(ti, j, k) for ti in range(len(thr)) for (j, k) in pairs]
    T0 = len(base); T = T0 + len(ext)
    tid = rng.integers(0, T, size=n)
    x = np.zeros(n)
    m0 = tid < T0
    x[m0] = _dm_value(Z[m0], base, tid[m0])
    rows = np.where(~m0)[0]
    e = np.array(ext)[tid[rows] - T0]
    a_j = np.array([thr[t][j] for t, j, _ in e]); a_k = np.array([thr[t][k] for t, _, k in e])
    x[rows] = 2.0 * ((Z[rows, e[:, 1]] > a_j) & (Z[rows, e[:, 2]] > a_k)) - 1.0
    if mech == "rr":
        y = rr_unbias(rr_sample(x, eps, rng), eps)
    else:
        q = QuantizedPM(eps, b); dec = LinearDecoder(q)
        y = dec.w["m1"][q.privatize(x, rng)]
    cnt = np.bincount(tid, minlength=T)
    est = np.bincount(tid, weights=y, minlength=T) / np.maximum(cnt, 1)
    mu, S = _dm_assemble(d, base, est[:T0])
    q_est = np.clip((est[T0:] + 1.0) / 2.0, 0.0, 1.0)
    return mu, proj_K(S), q_est


def one(args):
    eps, rep = args
    rng = np.random.default_rng([15485863, int(eps * 10), rep])
    n, d = Z.shape
    pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
    out = {}
    cl = COE2Client(d, eps, b=6)
    task, lev = cl.privatize(Z, rng)
    H = cl.histograms(task, lev)
    mu, S, info = coe2_em(H, cl, keep_joints=True)
    g = np.linspace(-1, 1, int(np.sqrt(next(iter(info["joints"].values())).size)))
    qe = exceed_em(info["joints"], g, THR, pairs)
    r = metrics(mu, S, MT, ST); r["q_mae"] = float(np.mean(np.abs(qe - QTRUE))); r["q_max"] = float(np.max(np.abs(qe - QTRUE)))
    out["COE2-EM"] = r
    for name, mech in (("DM-RR-ext", "rr"), ("DM-PM-Q-ext", "pmq")):
        mu, S, qd = dm_ext(Z, eps, rng, THR, mech)
        r = metrics(mu, S, MT, ST); r["q_mae"] = float(np.mean(np.abs(qd - QTRUE))); r["q_max"] = float(np.max(np.abs(qd - QTRUE)))
        out[name] = r
    return eps, rep, out


def main():
    global Z, MT, ST, THR, QTRUE
    name = sys.argv[1]
    R = int(sys.argv[2])
    Z, meta = data.LOADERS[name]()
    MT, ST = truth(Z)
    Zr = meta["Zref"]
    THR = [np.quantile(Zr, 0.5, axis=0), np.quantile(Zr, 0.75, axis=0)]
    d = Z.shape[1]
    pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
    QTRUE = exceed_true(Z, THR, pairs)
    jobs = [(e, r) for e in EPSS for r in range(R)]
    with Pool(2) as pool:
        res = pool.map(one, jobs, chunksize=1)
    out = {}
    for e, r, o in res:
        out.setdefault(str(e), []).append(o)
    dump(dict(meta=dict(name=name, N=int(Z.shape[0]), n_queries=int(len(QTRUE)),
                        q_mean=float(QTRUE.mean())), results=out), f"queries_{name}.json")


if __name__ == "__main__":
    main()
