"""Dedicated poisoning defences on the attacked reports of attacks.py.

The reports and attacks are generated exactly as in attacks.py (same seeds), and
each defence is applied by the server to the same reports:
  COE2+EMF     : EMF filter of DAP per COE2 task, then weighted least squares
  COE2-EM+EMF  : COE2-EM run on the EMF-cleaned task histograms
  DM-PM-Q+EMF  : EMF filter per direct-moment task (DAP's native PM setting)
  DM-RR+LDPRecover / DM-RR+LDPRecover* : LDPRecover on binary randomized response,
      given the true ratio of fake to genuine users (its most favourable setting)
usage: python experiments/defenses.py <dataset> <reps>
"""
import sys
import time
import numpy as np
from multiprocessing import Pool
from common import truth, metrics, dump, COE2Client, coe2_em, coe2_lin, LinearDecoder
from coe2.baselines import dm_reports, dm_estimate, _dm_assemble, _dm_tasks
from coe2.decoders import gls_moments, proj_K, grid_size
from coe2.defenses import emf_histograms, ldprecover_binary
from coe2 import data
import attacks as atk

Z = None
MT = ST = None
ALPHAS = [0.01, 0.05, 0.10]
STRATS = ["max", "inflate", "deflate", "concentrate"]
EPSS = [1.0, 4.0]
B = 6


def coe2_emf(H, cl, A, g):
    t0 = time.perf_counter()
    X, gam = emf_histograms(H, A)
    n = H.sum(1)
    e1, e2 = X @ g, X @ g ** 2
    mu, M = gls_moments(cl.tasks, e1, e2, np.maximum(n * (1.0 - gam), 1.0))
    mu = np.clip(mu, -1.0, 1.0)
    S = proj_K(M - np.outer(mu, mu))
    Hc = (n * (1.0 - gam))[:, None] * (X @ A.T)
    return mu, S, Hc, gam, time.perf_counter() - t0


def dm_levels(y, dec):
    w = dec.w["m1"]
    return np.argmin(np.abs(y[:, None] - w[None, :]), axis=1)


def dm_emf(tid, y, d, dec, A, g, L):
    tasks = _dm_tasks(d)
    T = len(tasks)
    lev = dm_levels(y, dec)
    H = np.bincount(tid * L + lev, minlength=T * L).reshape(T, L).astype(float)
    X, gam = emf_histograms(H, A)
    mu, S = _dm_assemble(d, tasks, X @ g)
    return mu, proj_K(S)


def dm_rr_recover(tid, y, d, eps, strat, alpha):
    tasks = _dm_tasks(d)
    T = len(tasks)
    sgn = np.sign(y)
    out = {}
    eta = alpha / (1.0 - alpha)        # true fake-user ratio m/n: the most favourable setting
    est = ldprecover_binary(sgn, tid, T, eps, eta=eta)
    mu, S = _dm_assemble(d, tasks, est)
    out["DM-RR+LDPRecover"] = (mu, proj_K(S))
    cross = np.array([k >= 0 and k != j for (j, k) in tasks])
    if strat == "max":
        tgt = np.ones(T)
    elif strat in ("inflate", "concentrate"):
        tgt = np.where(cross, 1.0, 0.0)
    elif strat == "deflate":
        tgt = np.where(cross, -1.0, 0.0)
    else:
        tgt = None
    est = ldprecover_binary(sgn, tid, T, eps, eta=eta, target=tgt)
    mu, S = _dm_assemble(d, tasks, est)
    out["DM-RR+LDPRecover*"] = (mu, proj_K(S))
    return out


def one(args):
    eps, rep = args
    rng = np.random.default_rng([104729, int(eps * 10), rep])      # same stream as attacks.py
    n, d = Z.shape
    perm = rng.permutation(n)
    cl = COE2Client(d, eps, b=B)
    dec = LinearDecoder(cl.q)
    G = grid_size(eps)
    g = np.linspace(-1.0, 1.0, G)
    A = cl.q.channel(g)
    task, lev = cl.privatize(Z, rng)
    from coe2.baselines import SplitClient
    sc = SplitClient(d, eps, b=B)
    sp = sc.privatize(Z, rng)
    dmr = dm_reports(Z, eps, rng, "rr")
    dmq = dm_reports(Z, eps, rng, "pmq", b=B)
    qdec = dmq[3][1]

    def evaluate(task_, lev_, dmr_, dmq_, strat, alpha):
        res = {}
        H = cl.histograms(task_, lev_)
        mu, S, _ = coe2_em(H, cl)
        res["COE2-EM"] = metrics(mu, S, MT, ST)
        mu, S, _ = coe2_lin(H, cl, dec)
        res["COE2-LIN"] = metrics(mu, S, MT, ST)
        mu, S, Hc, gam, tf = coe2_emf(H, cl, A, g)
        res["COE2+EMF"] = metrics(mu, S, MT, ST)
        res["COE2+EMF"]["time"] = tf
        res["gamma_hat_max"] = float(gam.max())
        res["gamma_hat_mean"] = float(gam.mean())
        mu, S, _ = coe2_em(Hc, cl)
        res["COE2-EM+EMF"] = metrics(mu, S, MT, ST)
        mu, S, _ = dm_estimate(dmr_[0], dmr_[1], d)
        res["DM-RR"] = metrics(mu, S, MT, ST)
        mu, S, _ = dm_estimate(dmq_[0], dmq_[1], d)
        res["DM-PM-Q"] = metrics(mu, S, MT, ST)
        mu, S = dm_emf(dmq_[0], dmq_[1], d, qdec, A, g, cl.q.L)
        res["DM-PM-Q+EMF"] = metrics(mu, S, MT, ST)
        for k, (mu, S) in dm_rr_recover(dmr_[0], dmr_[1], d, eps, strat, alpha).items():
            res[k] = metrics(mu, S, MT, ST)
        return res

    out = {"clean": evaluate(task, lev, dmr[:2], dmq[:2], "clean", 0.0)}
    for a in ALPHAS:
        mal = np.zeros(n, bool); mal[perm[:int(a * n)]] = True
        for st in STRATS:
            t2, l2 = atk.coe2_attack(cl, dec, task, lev, mal, st, rng)
            atk.split_attack(sc, *sp, mal, st, rng)                  # keeps the random stream aligned
            dr2 = atk.dm_attack(*dmr, "rr", eps, mal, st, rng)
            dq2 = atk.dm_attack(*dmq, "pmq", eps, mal, st, rng)
            out[f"{a}|{st}"] = evaluate(t2, l2, dr2, dq2, st, a)
    return eps, rep, out


def main():
    global Z, MT, ST
    name, R = sys.argv[1], int(sys.argv[2])
    Z, _ = data.LOADERS[name]()
    MT, ST = truth(Z)
    jobs = [(e, r) for e in EPSS for r in range(R)]
    with Pool(2) as pool:
        res = pool.map(one, jobs, chunksize=1)
    out = {}
    for e, r, o in res:
        out.setdefault(str(e), []).append(o)
    dump(dict(meta=dict(name=name, N=int(Z.shape[0]), normS2=float(np.sum(ST ** 2))), results=out),
         f"defenses_{name}.json")


if __name__ == "__main__":
    main()
