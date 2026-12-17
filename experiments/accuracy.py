"""Accuracy of all methods across datasets and budgets.

usage: python experiments/accuracy.py <dataset> <reps> [workers]
Writes results/accuracy_<dataset>.json with one record per (eps, repetition).
"""
import sys
import time
import numpy as np
from multiprocessing import Pool
from common import (EPS, truth, full_metrics, dump, COE2Client, coe2_em, coe2_lin, LinearDecoder,
                    direct_moments, dm_opt_weights, SplitClient, pm_ps, split_em, op_laplace)
from coe2 import data

Z = None
MT = ST = None
B = 6


def one(args):
    eps, rep = args
    rng = np.random.default_rng([7919, int(eps * 100), rep])
    n, d = Z.shape
    out = {}
    # ---- COE2 (one collection, two decoders)
    t0 = time.perf_counter()
    cl = COE2Client(d, eps, b=B)
    task, lev = cl.privatize(Z, rng)
    t_client = time.perf_counter() - t0
    t0 = time.perf_counter()
    H = cl.histograms(task, lev)
    t_count = time.perf_counter() - t0
    mu, S, info = coe2_em(H, cl)
    r = full_metrics(mu, S, MT, ST, info["S_raw"])
    r.update(time=info["time"] + t_count, evals=info["evals"], capped=info["capped"],
             fixed_point=info["fixed_point_max"], rejected=info["rejected"], bits=cl.bits(),
             t_client=t_client, t_count=t_count)
    out["COE2-EM"] = r
    mu, S, info = coe2_lin(H, cl)
    r = full_metrics(mu, S, MT, ST, info["S_raw"]); r.update(time=info["time"] + t_count, bits=cl.bits())
    out["COE2-LIN"] = r
    # ---- budget-split pair protocol
    sc = SplitClient(d, eps, b=B)
    pid, J, K, yj, yk = sc.privatize(Z, rng)
    t0 = time.perf_counter()
    mu, S, S_raw = pm_ps(pid, J, K, yj, yk, d, eps, sc.pairs)
    r = full_metrics(mu, S, MT, ST, S_raw); r.update(time=time.perf_counter() - t0, bits=int(np.ceil(np.log2(len(sc.pairs)))) + 128)
    out["PM-PS"] = r
    mu, S, info = split_em(pid, yj, yk, sc)
    r = full_metrics(mu, S, MT, ST, info["S_raw"]); r.update(time=info["time"], evals=info["evals"],
                                                          bits=int(np.ceil(np.log2(len(sc.pairs)))) + 2 * B)
    out["Split-EM"] = r
    # ---- direct moments
    T = d + d * (d + 1) // 2
    idb = int(np.ceil(np.log2(T)))
    for name, mech, w, bits in (("DM-RR", "rr", None, idb + 1), ("DM-RR-opt", "rr", dm_opt_weights(d), idb + 1),
                                ("DM-PM", "pm", None, idb + 64), ("DM-PM-Q", "pmq", None, idb + B)):
        t0 = time.perf_counter()
        mu, S, S_raw = direct_moments(Z, eps, rng, mech, weights=w, b=B)
        r = full_metrics(mu, S, MT, ST, S_raw); r.update(time=time.perf_counter() - t0, bits=bits)
        out[name] = r
    mu, S, S_raw = op_laplace(Z, eps, rng)
    r = full_metrics(mu, S, MT, ST, S_raw); r.update(bits=64 * (d + d * (d + 1) // 2))
    out["OP-Lap"] = r
    # ---- controls (no privacy budget used)
    out["Zero"] = full_metrics(MT, np.zeros((d, d)), MT, ST)
    out["Diag-oracle"] = full_metrics(MT, np.diag(np.diag(ST)), MT, ST)
    return eps, rep, out


def main():
    global Z, MT, ST
    name = sys.argv[1]
    R = int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    eps_list = EPS if len(sys.argv) <= 4 else [float(e) for e in sys.argv[4].split(",")]
    Z, meta = data.LOADERS[name]()
    MT, ST = truth(Z)
    jobs = [(e, r) for e in eps_list for r in range(R)]
    t0 = time.time()
    with Pool(workers) as pool:
        res = pool.map(one, jobs, chunksize=1)
    out = {}
    for e, r, o in res:
        out.setdefault(str(e), []).append(o)
    meta_s = {k: v for k, v in meta.items() if k in ("name", "N", "d0", "d", "ref_size", "clip_frac", "explained", "kind")}
    meta_s["normS2"] = float(np.sum(ST ** 2))
    meta_s["b"] = B
    meta_s["wall"] = time.time() - t0
    dump(dict(meta=meta_s, results=out), f"accuracy_{name}.json")
    print(name, "done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
