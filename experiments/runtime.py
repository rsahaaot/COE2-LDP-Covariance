"""End-to-end runtime and peak memory, measured in fresh processes.

usage: python experiments/runtime.py all
Each configuration runs in its own subprocess so that peak resident memory (RSS)
can be attributed to one server task. BLAS threads are fixed to one.
"""
import os
import sys
import json
import time
import resource
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = os.environ.get("COE2_TMP", "/tmp/coe2_rt")
os.makedirs(TMP, exist_ok=True)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def make_reports(N, d, eps, seed=0):
    """Reports of the first N Power records (d=4) or of MiniBooNE projected to d components."""
    from common import COE2Client
    from coe2 import data
    if d == 4:
        Z, _ = data.power()
        Z = Z[np.random.default_rng(5).permutation(len(Z))[:N]]
    else:
        Z, _ = data.miniboone(d)
        N = len(Z)
    cl = COE2Client(d, eps, b=6)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    task, lev = cl.privatize(Z, rng)
    t_client = time.perf_counter() - t0
    f = os.path.join(TMP, f"rep_{N}_{d}_{eps}.npz")
    np.savez(f, task=task.astype(np.uint16), lev=lev.astype(np.uint8))
    return dict(t_client=t_client, per_user_us=1e6 * t_client / N, file=f)


def server(f, d, eps, method, G=None):
    base = rss_mb()
    from common import COE2Client, coe2_em, coe2_lin
    from coe2.reportlevel import coe2_em_reports, pair_eval_time
    base = rss_mb()
    t0 = time.perf_counter()
    z = np.load(f)
    task, lev = z["task"].astype(np.int64), z["lev"].astype(np.int64)
    t_load = time.perf_counter() - t0
    cl = COE2Client(d, eps, b=6)
    out = dict(t_load=t_load, N=int(len(task)))
    if method in ("count", "lin"):
        t0 = time.perf_counter()
        H = cl.histograms(task, lev)
        out["t_count"] = time.perf_counter() - t0
        if method == "count":
            mu, S, info = coe2_em(H, cl, G=G)
            out.update(t_solve=info["time"], evals=info["evals"], S=S.tolist())
        else:
            mu, S, info = coe2_lin(H, cl)
            out.update(t_solve=info["time"], S=S.tolist())
    elif method == "report":
        mu, S, info = coe2_em_reports(task, lev, cl, G=G)
        out.update(t_solve=info["time"], evals=info["evals"], S=S.tolist())
    elif method in ("count_fixed", "report_fixed"):
        kw = dict(accel=False, max_eval=200, tol_obj=0.0, tol_mom=0.0)
        if method == "count_fixed":
            mu, S, info = coe2_em(cl.histograms(task, lev), cl, G=G, **kw)
        else:
            mu, S, info = coe2_em_reports(task, lev, cl, G=G, **kw)
        out.update(S=info["S_raw"].tolist(), t_solve=info["time"])
    elif method == "report_eval":
        out["t_pair_eval"] = pair_eval_time(task, lev, cl, G=G)
    out["rss_peak_mb"] = rss_mb()
    out["rss_above_imports_mb"] = rss_mb() - base
    return out


def run_sub(args):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, __file__, "worker"] + [str(a) for a in args],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return json.loads(r.stdout.strip().splitlines()[-1])


def main_all():
    from common import dump
    out = dict(N_sweep=[], d_sweep=[], G_sweep=[], exact=[])
    eps = 2.0
    for N in [10_000, 100_000, 1_000_000, 2_000_000]:
        info = run_sub(["make", N, 4, eps])
        rec = dict(N=N, client=info)
        reps = [run_sub(["server", info["file"], 4, eps, "count"]) for _ in range(3)]
        rec["count"] = dict(t_count=float(np.median([r["t_count"] for r in reps])),
                            t_solve=float(np.median([r["t_solve"] for r in reps])),
                            t_load=float(np.median([r["t_load"] for r in reps])),
                            evals=reps[0]["evals"], rss=float(np.max([r["rss_above_imports_mb"] for r in reps])))
        lin = [run_sub(["server", info["file"], 4, eps, "lin"]) for _ in range(3)]
        rec["lin"] = dict(t_count=float(np.median([r["t_count"] for r in lin])),
                          t_solve=float(np.median([r["t_solve"] for r in lin])),
                          rss=float(np.max([r["rss_above_imports_mb"] for r in lin])))
        if N == 10_000:
            a = run_sub(["server", info["file"], 4, eps, "count_fixed"])
            b = run_sub(["server", info["file"], 4, eps, "report_fixed"])
            out["exact"].append(dict(N=N, evals_per_problem=200, t_count_level=a["t_solve"], t_report_level=b["t_solve"],
                                     max_abs_diff=float(np.max(np.abs(np.array(a["S"]) - np.array(b["S"]))))))
            print(json.dumps(out["exact"][-1]), flush=True)
        if N <= 100_000:
            rl = run_sub(["server", info["file"], 4, eps, "report"])
            rec["report"] = dict(t_solve=rl["t_solve"], evals=rl["evals"], rss=rl["rss_above_imports_mb"],
                                 measured=True)
            rec["max_abs_diff"] = float(np.max(np.abs(np.array(rl["S"]) - np.array(reps[0]["S"]))))
        ev = run_sub(["server", info["file"], 4, eps, "report_eval"])
        # projected report-level time: measured per-evaluation cost of one pair problem, scaled
        # by the number of pair problems and by the evaluation count of the count-level run
        rec["report_projected"] = dict(t_pair_eval=ev["t_pair_eval"],
                                       t_total=ev["t_pair_eval"] * rec["count"]["evals"], measured=False)
        out["N_sweep"].append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "client"}), flush=True)
    for d in [3, 6, 8, 10, 12]:
        info = run_sub(["make", 0, d, eps])
        reps = [run_sub(["server", info["file"], d, eps, "count"]) for _ in range(3)]
        lin = run_sub(["server", info["file"], d, eps, "lin"])
        rec = dict(d=d, t_count=float(np.median([r["t_count"] for r in reps])),
                   t_solve=float(np.median([r["t_solve"] for r in reps])), evals=reps[0]["evals"],
                   t_lin=lin["t_solve"], rss=float(np.max([r["rss_above_imports_mb"] for r in reps])))
        out["d_sweep"].append(rec)
        print(json.dumps(rec), flush=True)
    from coe2 import data
    Z, _ = data.power()
    St = np.cov(Z, rowvar=False, bias=True)
    for e in [2.0, 8.0]:
        info = run_sub(["make", len(Z), 4, e])
        for G in [16, 24, 32, 48, 64]:
            r = run_sub(["server", info["file"], 4, e, "count", G])
            rec = dict(eps=e, G=G, t_solve=r["t_solve"], evals=r["evals"],
                       fro2=float(np.sum((np.array(r["S"]) - St) ** 2)), rss=r["rss_above_imports_mb"])
            out["G_sweep"].append(rec)
            print(json.dumps(rec), flush=True)
    dump(out, "runtime.json")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        a = sys.argv[2:]
        if a[0] == "make":
            res = make_reports(int(a[1]), int(a[2]), float(a[3]))
        else:
            G = int(a[5]) if len(a) > 5 else None
            res = server(a[1], int(a[2]), float(a[3]), a[4], G)
        print(json.dumps(res))
    else:
        main_all()
