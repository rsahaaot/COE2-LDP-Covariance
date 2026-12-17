"""Integrity attacks: malicious users replace their reports.

Strategies (alpha = fraction of malicious users)
  max         : largest admissible report on whatever task the user was given
  inflate     : mean-preserving covariance inflation (plus tasks: random extreme,
                minus tasks: centre level; DM: +max on cross products, random
                extremes on mean tasks)
  deflate     : sign reversal of the covariances (plus: centre, minus: random extreme;
                DM: -max on cross products)
  concentrate : the users choose their own task and all target pair (0,1) with the
                inflate strategy; this is impossible under enforced assignment and is
                visible to a chi-square test on task counts
usage: python experiments/attacks.py <dataset> <reps>
"""
import sys
import numpy as np
from multiprocessing import Pool
from scipy.stats import chisquare
from common import (truth, metrics, dump, COE2Client, coe2_em, coe2_lin, LinearDecoder, SplitClient,
                    pm_ps, split_em)
from coe2.baselines import dm_reports, dm_estimate, _dm_tasks
from coe2.decoders import gls_moments
from coe2 import data

Z = None
MT = ST = None
ALPHAS = [0.01, 0.05, 0.10]
STRATS = ["max", "inflate", "deflate", "concentrate"]
EPSS = [1.0, 4.0]
B = 6


def lin_bound(cl, dec, task, mal, mu_clean):
    """Proposition bound on ||Delta S_raw||_F for COE2-LIN given the realised task shares."""
    T = cl.tasks.T
    n_t = np.bincount(task, minlength=T).astype(float)
    a_t = np.bincount(task[mal], minlength=T) / np.maximum(n_t, 1)
    R1 = dec.w["m1"].max() - dec.w["m1"].min()
    R2 = dec.w["m2"].max() - dec.w["m2"].min()
    d = cl.tasks.d
    # coefficient matrices of the weighted least squares map
    E = np.eye(T)
    rows1, rows2 = [], []
    for t in range(T):
        m1, M = gls_moments(cl.tasks, E[t], np.zeros(T), n_t)
        _, M2 = gls_moments(cl.tasks, np.zeros(T), E[t], n_t)
        rows1.append(m1); rows2.append(M2)
    C1 = np.abs(np.array(rows1))            # T x d
    C2 = np.abs(np.array(rows2))            # T x d x d
    dmu = (a_t * R1) @ C1
    dM = np.tensordot(a_t * R2, C2, axes=1)
    am = np.abs(mu_clean)
    dprod = np.outer(am, dmu) + np.outer(dmu, am) + np.outer(dmu, dmu)
    return float(np.linalg.norm(dM + dprod))


def coe2_attack(cl, dec, task, lev, mal, strat, rng):
    task = task.copy(); lev = lev.copy()
    L = cl.q.L
    centre = int(np.argmin(np.abs(dec.w["m1"])))
    ts = cl.tasks
    if strat == "concentrate":
        tp = [t for t in range(ts.T) if ts.kind[t] == 1 and ts.a[t] == 0 and ts.b[t] == 1]
        task[mal] = rng.choice(tp, size=mal.sum())
        strat = "inflate"
    kind, sgn = ts.kind[task[mal]], ts.sgn[task[mal]]
    ext = np.where(rng.random(mal.sum()) < 0.5, 0, L - 1)
    if strat == "max":
        new = np.full(mal.sum(), L - 1)
    elif strat == "inflate":
        new = np.where((kind == 1) & (sgn == 1), ext, centre)
    else:
        new = np.where((kind == 1) & (sgn == -1), ext, centre)
    lev[mal] = new
    return task, lev


def dm_attack(tid, y, tasks, aux, mech, eps, mal, strat, rng):
    tid = tid.copy(); y = y.copy()
    if mech == "rr":
        hi = 1.0 / np.tanh(eps / 2.0); lo = -hi
    else:
        q, dec = aux
        hi, lo = dec.w["m1"].max(), dec.w["m1"].min()
    cross = np.array([k >= 0 and k != j for (j, k) in tasks])
    if strat == "concentrate":
        t01 = tasks.index((0, 1))
        tid[mal] = t01
        strat = "inflate"
    c = cross[tid[mal]]
    rnd = np.where(rng.random(mal.sum()) < 0.5, hi, lo)
    if strat == "max":
        y[mal] = hi
    elif strat == "inflate":
        y[mal] = np.where(c, hi, rnd)
    else:
        y[mal] = np.where(c, lo, rnd)
    return tid, y


def split_attack(sc, pid, J, K, yj, yk, mal, strat, rng):
    pid, J, K, yj, yk = pid.copy(), J.copy(), K.copy(), yj.copy(), yk.copy()
    C = sc.q.C
    if strat == "concentrate":
        pid[mal] = 0; J[mal] = 0; K[mal] = 1
        strat = "inflate"
    s = np.where(rng.random(mal.sum()) < 0.5, 1.0, -1.0)
    if strat == "max":
        yj[mal] = C; yk[mal] = C
    elif strat == "inflate":
        yj[mal] = s * C; yk[mal] = s * C
    else:
        yj[mal] = s * C; yk[mal] = -s * C
    return pid, J, K, yj, yk


def one(args):
    eps, rep = args
    rng = np.random.default_rng([104729, int(eps * 10), rep])
    n, d = Z.shape
    perm = rng.permutation(n)
    out = {}
    cl = COE2Client(d, eps, b=B)
    dec = LinearDecoder(cl.q)
    task, lev = cl.privatize(Z, rng)
    sc = SplitClient(d, eps, b=B)
    sp = sc.privatize(Z, rng)
    dmr = dm_reports(Z, eps, rng, "rr")
    dmq = dm_reports(Z, eps, rng, "pmq", b=B)

    def evaluate(tag, task_, lev_, sp_, dmr_, dmq_, mal=None):
        res = {}
        H = cl.histograms(task_, lev_)
        mu, S, info = coe2_em(H, cl)
        res["COE2-EM"] = metrics(mu, S, MT, ST)
        mu, S, info = coe2_lin(H, cl, dec)
        res["COE2-LIN"] = metrics(mu, S, MT, ST)
        res["COE2-LIN"]["S_raw"] = info["S_raw"].tolist()
        res["COE2-LIN"]["mu"] = mu.tolist()
        T = cl.tasks.T
        cnt = np.bincount(task_, minlength=T)
        res["chi2_p"] = float(chisquare(cnt).pvalue)
        mu, S, _ = pm_ps(*sp_, d, eps, sc.pairs)
        res["PM-PS"] = metrics(mu, S, MT, ST)
        mu, S, _ = split_em(sp_[0], sp_[3], sp_[4], sc)
        res["Split-EM"] = metrics(mu, S, MT, ST)
        mu, S, _ = dm_estimate(dmr_[0], dmr_[1], d)
        res["DM-RR"] = metrics(mu, S, MT, ST)
        mu, S, _ = dm_estimate(dmq_[0], dmq_[1], d)
        res["DM-PM-Q"] = metrics(mu, S, MT, ST)
        return res

    clean = evaluate("clean", task, lev, sp, dmr[:2], dmq[:2])
    out["clean"] = clean
    S_clean = np.array(clean["COE2-LIN"]["S_raw"]); mu_clean = np.array(clean["COE2-LIN"]["mu"])
    for a in ALPHAS:
        mal = np.zeros(n, bool); mal[perm[:int(a * n)]] = True
        for st in STRATS:
            t2, l2 = coe2_attack(cl, dec, task, lev, mal, st, rng)
            sp2 = split_attack(sc, *sp, mal, st, rng)
            dr2 = dm_attack(*dmr, "rr", eps, mal, st, rng)
            dq2 = dm_attack(*dmq, "pmq", eps, mal, st, rng)
            res = evaluate(st, t2, l2, sp2, dr2, dq2, mal)
            dS = np.array(res["COE2-LIN"]["S_raw"]) - S_clean
            res["lin_delta"] = float(np.linalg.norm(dS))
            res["lin_bound"] = lin_bound(cl, dec, t2, mal, mu_clean)
            for k in ("COE2-LIN",):
                res[k].pop("S_raw"); res[k].pop("mu")
            out[f"{a}|{st}"] = res
    out["clean"]["COE2-LIN"].pop("S_raw"); out["clean"]["COE2-LIN"].pop("mu")
    return eps, rep, out


def main():
    global Z, MT, ST
    name = sys.argv[1]
    R = int(sys.argv[2])
    Z, meta = data.LOADERS[name]()
    MT, ST = truth(Z)
    jobs = [(e, r) for e in EPSS for r in range(R)]
    with Pool(2) as pool:
        res = pool.map(one, jobs, chunksize=1)
    out = {}
    for e, r, o in res:
        out.setdefault(str(e), []).append(o)
    dump(dict(meta=dict(name=name, N=int(Z.shape[0]), normS2=float(np.sum(ST ** 2))), results=out),
         f"attacks_{name}.json")


if __name__ == "__main__":
    main()
