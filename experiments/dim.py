"""Projected dimension and reconstruction of the original-space covariance.

For MiniBooNE (d0 = 50) and Covertype (d0 = 10) the public reference fixes either
a PCA map to d components or a per-feature quantile map without projection. The
estimate in z-space is mapped back to the reference-standardised feature space and
compared with the covariance of the standardised user records.
usage: python experiments/dim.py <reps>
"""
import sys
import numpy as np
from multiprocessing import Pool
from common import dump, COE2Client, coe2_em, coe2_lin
from coe2.baselines import direct_moments
from coe2 import data

CFG = {}
EPSS = [1.0, 4.0]


def build(name, Xu, Xr):
    m, sd = Xr.mean(0), Xr.std(0) + 1e-12
    Y = (Xu - m) / sd
    SY = np.cov(Y, rowvar=False, bias=True)
    d0 = Xu.shape[1]
    dims = [2, 4, 6, 8, 10] if d0 > 10 else [2, 4, 6, 8]
    for d in dims:
        mp = data.pca_map(Xr, d)
        Z = data.apply_pca_map(Xu, mp)
        Wc = mp["W"] * mp["scale"]
        back = lambda S, Wc=Wc: Wc @ S @ Wc.T
        CFG[(name, d)] = (Z, back, SY, mp["explained"])
    mq = data.quantile_map(Xr)
    Z = data.apply_quantile_map(Xu, mq)
    sc = 1.0 / (mq["a"] * sd)
    back = lambda S, sc=sc: S * np.outer(sc, sc)
    CFG[(name, "none")] = (Z, back, SY, 1.0)


def one(args):
    key, eps, rep = args
    Z, back, SY, expl = CFG[key]
    rng = np.random.default_rng([86028121, sum(map(ord, key[0])), d_code(key[1]), int(eps * 10), rep])
    n, d = Z.shape
    rel = lambda S: float(np.linalg.norm(back(S) - SY) / np.linalg.norm(SY))
    out = dict(floor=rel(np.cov(Z, rowvar=False, bias=True)))
    cl = COE2Client(d, eps, b=6)
    task, lev = cl.privatize(Z, rng)
    H = cl.histograms(task, lev)
    if d <= 10:
        out["COE2-EM"] = rel(coe2_em(H, cl)[1])
    out["COE2-LIN"] = rel(coe2_lin(H, cl)[1])
    out["DM-PM-Q"] = rel(direct_moments(Z, eps, rng, "pmq")[1])
    out["DM-RR"] = rel(direct_moments(Z, eps, rng, "rr")[1])
    return key, eps, rep, out


def d_code(d):
    return 0 if d == "none" else int(d)


def main():
    R = int(sys.argv[1])
    _, m = data.miniboone(6)
    build("MiniBooNE", m["X"], m["Xref"])
    _, m = data.covertype()
    build("Covertype", m["X"], m["Xref"])
    jobs = [(k, e, r) for k in CFG for e in EPSS for r in range(R)]
    with Pool(2) as pool:
        res = pool.map(one, jobs, chunksize=1)
    out = {}
    for k, e, r, o in res:
        out.setdefault(f"{k[0]}|{k[1]}", {}).setdefault(str(e), []).append(o)
    meta = {f"{k[0]}|{k[1]}": dict(explained=v[3], d=int(v[0].shape[1])) for k, v in CFG.items()}
    dump(dict(meta=meta, results=out), "dim.json")


if __name__ == "__main__":
    main()
