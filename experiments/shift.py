"""Public-reference shift and original-space accuracy.

For a matched and a shifted public reference, the per-feature map phi is fitted on
the reference only. Accuracy is measured (i) in the clipped z-space and (ii) in the
original feature space after inverting the affine part of phi, relative to the
covariance of the unclipped user records (correlation scale). The no-privacy floor
uses the exact covariance of the clipped records.
usage: python experiments/shift.py <reps>
"""
import sys
import numpy as np
from multiprocessing import Pool
from common import truth, metrics, dump, COE2Client, coe2_em, coe2_lin
from coe2.baselines import direct_moments
from coe2 import data

CFG = {}
EPSS = [1.0, 4.0]


def orig_rel(Sz, a, Sx):
    D = 1.0 / np.sqrt(np.diag(Sx))
    est = (Sz / np.outer(a, a)) * np.outer(D, D)
    tgt = Sx * np.outer(D, D)
    return float(np.linalg.norm(est - tgt) / np.linalg.norm(tgt))


def one(args):
    key, eps, rep = args
    Z, a, Sx, MT, ST = CFG[key]
    rng = np.random.default_rng([49979687, sum(map(ord, key)), int(eps * 10), rep])
    d = Z.shape[1]
    out = {}
    cl = COE2Client(d, eps, b=6)
    task, lev = cl.privatize(Z, rng)
    H = cl.histograms(task, lev)
    for name, fn in (("COE2-EM", lambda: coe2_em(H, cl)[:2]), ("COE2-LIN", lambda: coe2_lin(H, cl)[:2]),
                     ("DM-PM-Q", lambda: direct_moments(Z, eps, rng, "pmq")[:2]),
                     ("DM-RR", lambda: direct_moments(Z, eps, rng, "rr")[:2])):
        mu, S = fn()
        r = metrics(mu, S, MT, ST)
        r["orig_rel"] = orig_rel(S, a, Sx)
        out[name] = r
    return key, eps, rep, out


def main():
    R = int(sys.argv[1])
    meta = {}
    for key, loader in (("Adult|matched", lambda: data.adult("test")), ("Adult|shifted", lambda: data.adult("shifted")),
                        ("Covertype|matched", lambda: data.covertype("random")),
                        ("Covertype|shifted", lambda: data.covertype("shifted"))):
        Z, m = loader()
        X = m["X"]
        Sx = np.cov(X, rowvar=False, bias=True)
        a = m["map"]["a"]
        MT, ST = truth(Z)
        CFG[key] = (Z, a, Sx, MT, ST)
        meta[key] = dict(N=int(len(Z)), ref_size=int(m["ref_size"]), clip_frac=m["clip_frac"],
                         floor_orig_rel=orig_rel(ST, a, Sx))
        print(key, meta[key], flush=True)
    jobs = [(k, e, r) for k in CFG for e in EPSS for r in range(R)]
    with Pool(2) as pool:
        res = pool.map(one, jobs, chunksize=1)
    out = {}
    for k, e, r, o in res:
        out.setdefault(k, {}).setdefault(str(e), []).append(o)
    dump(dict(meta=meta, results=out), "shift.json")


if __name__ == "__main__":
    main()
