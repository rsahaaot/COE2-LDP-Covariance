"""Accuracy against the number of payload bits b (Adult and Power).
usage: python experiments/bits.py <dataset> <reps>"""
import sys
import numpy as np
from multiprocessing import Pool
from common import truth, metrics, dump, COE2Client, coe2_em, coe2_lin
from coe2.baselines import direct_moments, SplitClient, split_em
from coe2 import data

Z = None
MT = ST = None
BITS = [2, 3, 4, 5, 6, 8]
EPSS = [1.0, 4.0]


def one(args):
    eps, b, rep = args
    rng = np.random.default_rng([179424673, int(eps * 10), b, rep])
    d = Z.shape[1]
    cl = COE2Client(d, eps, b=b)
    task, lev = cl.privatize(Z, rng)
    H = cl.histograms(task, lev)
    out = {"bits": cl.bits()}
    mu, S, info = coe2_em(H, cl)
    out["COE2-EM"] = metrics(mu, S, MT, ST)
    mu, S, _ = coe2_lin(H, cl)
    out["COE2-LIN"] = metrics(mu, S, MT, ST)
    mu, S, _ = direct_moments(Z, eps, rng, "pmq", b=b)
    out["DM-PM-Q"] = metrics(mu, S, MT, ST)
    sc = SplitClient(d, eps, b=b)
    pid, J, K, yj, yk = sc.privatize(Z, rng)
    mu, S, _ = split_em(pid, yj, yk, sc)
    out["Split-EM"] = metrics(mu, S, MT, ST)
    return eps, b, rep, out


def main():
    global Z, MT, ST
    name, R = sys.argv[1], int(sys.argv[2])
    Z, _ = data.LOADERS[name]()
    MT, ST = truth(Z)
    jobs = [(e, b, r) for e in EPSS for b in BITS for r in range(R)]
    with Pool(2) as pool:
        res = pool.map(one, jobs, chunksize=1)
    out = {}
    for e, b, r, o in res:
        out.setdefault(str(e), {}).setdefault(str(b), []).append(o)
    dump(dict(meta=dict(name=name), results=out), f"bits_{name}.json")


if __name__ == "__main__":
    main()
