"""Component ablation of COE2-EM and solver traces.

ablation <dataset> <reps> : shared margins vs free margins, prior strength c0,
    plain EM vs SQUAREM (estimates, evaluations, time), and the effect of the final
    projection (none / psd / K) on the same reports.
traces : objective gap against map evaluations for one pair problem.
"""
import sys
import time
import numpy as np
from multiprocessing import Pool
from common import truth, metrics, dump, COE2Client, coe2_em, proj_K, feasibility_report
from coe2.decoders import proj_psd, Pair, Marginal, squarem, EMDecoder, grid_size, _kappa
from coe2 import data

Z = None
MT = ST = None
EPSS = [1.0, 4.0]


def one(args):
    eps, rep = args
    rng = np.random.default_rng([32452843, int(eps * 10), rep])
    n, d = Z.shape
    cl = COE2Client(d, eps, b=6)
    task, lev = cl.privatize(Z, rng)
    H = cl.histograms(task, lev)
    out = {}
    variants = {
        "full": dict(),
        "free-margins": dict(fixed=False),
        "c0=1e-4": dict(c0=1e-4),
        "c0=0.1": dict(c0=0.1),
        "plain-EM": dict(accel=False, max_eval=20000),
    }
    ref = None
    for name, kw in variants.items():
        mu, S, info = coe2_em(H, cl, **kw)
        r = metrics(mu, S, MT, ST)
        r.update(evals=info["evals"], time=info["time"], capped=info["capped"], fixed_point=info["fixed_point_max"])
        Sr = info["S_raw"]
        f = feasibility_report(Sr)
        r.update(raw_indef=f["indefinite"], raw_diagviol=f["diag_violation"])
        for pname, P in (("none", Sr), ("psd", proj_psd(Sr)), ("K", proj_K(Sr))):
            r["proj_" + pname] = float(np.sum((P - ST) ** 2))
        if name == "full":
            ref = (mu, S)
        else:
            r["diff_vs_full"] = float(np.max(np.abs(S - ref[1])))
        out[name] = r
    return eps, rep, out


def traces():
    """One pair problem on Power: plain EM and SQUAREM, gap to a tightly solved optimum."""
    Zs, _ = data.power()
    res = {}
    for eps in [1.0, 4.0]:
        rng = np.random.default_rng([99, int(eps)])
        cl = COE2Client(Zs.shape[1], eps, b=6)
        task, lev = cl.privatize(Zs, rng)
        H = cl.histograms(task, lev)
        G = grid_size(eps)
        dec = EMDecoder(cl.q, G)
        g = dec.grid
        mom1 = lambda p: np.array([p @ g, p @ g ** 2])
        marg = []
        for j in (0, 1):
            pr = Marginal(H[j], dec.A, _kappa(H[j].sum(), G, 0.01))
            p, _ = squarem(pr.F, pr.obj, np.full(G, 1.0 / G), mom1, 1e-14, 1e-12, 20000)
            marg.append(p)
        ts = cl.tasks
        tp = [t for t in range(ts.T) if ts.kind[t] == 1 and ts.a[t] == 0 and ts.b[t] == 1]
        hp, hm = (H[tp[0]], H[tp[1]]) if ts.sgn[tp[0]] == 1 else (H[tp[1]], H[tp[0]])
        kap = _kappa(hp.sum() + hm.sum(), G * G, 0.01)
        mk = lambda: Pair(hp, hm, dec.AS, G, kap, r=marg[0], c=marg[1])
        pr = mk()
        Pstar, inf = squarem(pr.F, pr.obj, np.outer(*marg), lambda P: np.array([g @ P @ g]), 1e-15, 1e-12, 30000)
        ostar = pr.obj(Pstar)
        rec = {"ostar": ostar}
        for acc in (False, True):
            pr = mk()
            tr = []
            squarem(pr.F, pr.obj, np.outer(*marg), lambda P: np.array([g @ P @ g]), 0.0, 0.0,
                    20000 if not acc else 3000, acc, trace=tr)
            ev = np.array([t[0] for t in tr]); gap = ostar - np.array([t[1] for t in tr])
            keep = np.unique(np.concatenate([np.arange(0, len(ev), max(1, len(ev) // 300)), [len(ev) - 1]]))
            pr3 = mk()
            P3, info = squarem(pr3.F, pr3.obj, np.outer(*marg), lambda P: np.array([g @ P @ g]),
                               1e-10, 1e-6, 40000, acc)
            rec["accel" if acc else "plain"] = dict(evals=ev[keep].tolist(), gap=gap[keep].tolist(),
                                                     stop_evals=info["evals"], stop_gap=ostar - pr3.obj(P3))
        res[str(eps)] = rec
        print(eps, rec["plain"]["stop_evals"], rec["accel"]["stop_evals"], flush=True)
    dump(res, "traces.json")


def main():
    global Z, MT, ST
    if sys.argv[1] == "traces":
        traces()
        return
    name = sys.argv[1]
    R = int(sys.argv[2])
    Z, _ = data.LOADERS[name]()
    MT, ST = truth(Z)
    jobs = [(e, r) for e in EPSS for r in range(R)]
    with Pool(2) as pool:
        res = pool.map(one, jobs, chunksize=1)
    out = {}
    for e, r, o in res:
        out.setdefault(str(e), []).append(o)
    dump(dict(meta=dict(name=name), results=out), f"ablation_{name}.json")


if __name__ == "__main__":
    main()
