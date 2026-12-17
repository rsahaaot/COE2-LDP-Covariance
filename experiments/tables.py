"""Prints the LaTeX tables and the summary numbers quoted in the paper."""
import os
import json
import numpy as np
from common import RESULTS


def load(n):
    p = os.path.join(RESULTS, n)
    return json.load(open(p)) if os.path.exists(p) else None


def sci(x):
    if x is None or not np.isfinite(x):
        return "--"
    e = int(np.floor(np.log10(abs(x)))) if x != 0 else 0
    m = x / 10 ** e
    return f"{m:.2f}{{\\times}}10^{{{e}}}"


def mean(runs, m, k):
    v = [r[m][k] for r in runs if m in r and r[m].get(k) is not None]
    return float(np.mean(v)) if v else None


def ci(runs, m, k):
    v = np.array([r[m][k] for r in runs if m in r and r[m].get(k) is not None], float)
    return float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


PRIV = ["COE2-EM", "COE2-LIN", "Split-EM", "PM-PS", "DM-RR", "DM-RR-opt", "DM-PM", "DM-PM-Q", "OP-Lap"]
DS = ["Adult", "Power", "Covertype", "MiniBooNE"]


def accuracy_table(key="fro2"):
    print("% accuracy table, key =", key)
    for n in DS:
        d = load(f"accuracy_{n}.json")
        if d is None:
            continue
        res = d["results"]
        for i, e in enumerate(sorted(res, key=float)):
            vals = {m: mean(res[e], m, key) for m in PRIV + ["Zero"]}
            best = min(PRIV, key=lambda m: vals[m])
            cells = []
            for m in PRIV + ["Zero"]:
                s = f"${sci(vals[m])}$"
                if m == best:
                    s = f"$\\boldsymbol{{{sci(vals[m])}}}$"
                cells.append(s)
            lab = n if i == 0 else ""
            print(f"{lab} & {float(e):g} & " + " & ".join(cells) + r" \\")
        print(r"\addlinespace[2pt]")


def ratios():
    print("% ratio best-DM / COE2-EM and winners")
    for n in DS:
        d = load(f"accuracy_{n}.json")
        if d is None:
            continue
        res = d["results"]
        for e in sorted(res, key=float):
            v = {m: mean(res[e], m, "fro2") for m in PRIV}
            dm = min(v[m] for m in ["DM-RR", "DM-RR-opt", "DM-PM", "DM-PM-Q"])
            win = min(PRIV, key=lambda m: v[m])
            zero = mean(res[e], "Zero", "fro2")
            print(n, e, "win", win, f"EM {v['COE2-EM']:.3g}+-{ci(res[e],'COE2-EM','fro2'):.2g}",
                  f"LIN {v['COE2-LIN']:.3g}", f"bestDM {dm:.3g}", f"ratio {dm / v['COE2-EM']:.2f}",
                  f"split {v['Split-EM']:.3g} PMPS {v['PM-PS']:.3g} zero {zero:.3g}",
                  "pca", {m: round(mean(res[e], m, 'pca'), 3) for m in ['COE2-EM', 'COE2-LIN', 'DM-PM-Q', 'DM-RR']},
                  "reg", {m: round(mean(res[e], m, 'reg'), 3) for m in ['COE2-EM', 'COE2-LIN', 'DM-PM-Q', 'DM-RR']},
                  "mean", {m: f"{mean(res[e], m, 'mean'):.2e}" for m in ['COE2-EM', 'COE2-LIN', 'DM-PM-Q', 'Split-EM']},
                  "indef", {m: np.mean([r[m]['raw_indef'] for r in res[e]]) for m in ['COE2-EM', 'COE2-LIN', 'DM-RR', 'DM-PM-Q', 'PM-PS']},
                  "diagv", {m: np.mean([r[m]['raw_diagviol'] for r in res[e]]) for m in ['COE2-EM', 'COE2-LIN', 'DM-RR', 'PM-PS']},
                  "cap", sum(r['COE2-EM']['capped'] for r in res[e]), "probs", len(res[e]) * (d['meta']['d'] * (d['meta']['d'] + 1) // 2),
                  "fp", max(r['COE2-EM']['fixed_point'] for r in res[e]),
                  "t", round(float(np.mean([r['COE2-EM']['time'] for r in res[e]])), 2),
                  "tlin", round(float(np.mean([r['COE2-LIN']['time'] for r in res[e]])), 4))


def other():
    for n in ["Adult", "Power"]:
        d = load(f"attacks_{n}.json")
        if d is None:
            continue
        print("% attacks", n, "normS2", d["meta"]["normS2"])
        for e, runs in d["results"].items():
            ms = ["COE2-EM", "COE2-LIN", "Split-EM", "PM-PS", "DM-RR", "DM-PM-Q"]
            print(e, "clean", {m: f"{np.mean([r['clean'][m]['fro2'] for r in runs]):.3g}" for m in ms},
                  "chi2 FP", np.mean([r['clean']['chi2_p'] < 0.05 for r in runs]))
            for k in runs[0]:
                if k == "clean":
                    continue
                print("  ", k, {m: f"{np.mean([r[k][m]['fro2'] for r in runs]):.3g}" for m in ms},
                      "det", np.mean([r[k]['chi2_p'] < 0.05 for r in runs]),
                      "lin_delta", f"{np.mean([r[k]['lin_delta'] for r in runs]):.3g}",
                      "bound", f"{np.mean([r[k]['lin_bound'] for r in runs]):.3g}",
                      "maxratio", f"{max(r[k]['lin_delta'] / r[k]['lin_bound'] for r in runs):.3f}")
    for n in ["Adult", "Power", "MiniBooNE"]:
        d = load(f"queries_{n}.json")
        if d is None:
            continue
        print("% queries", n, d["meta"])
        for e, runs in d["results"].items():
            print(e, {m: (f"{mean(runs, m, 'fro2'):.3g}", f"{mean(runs, m, 'q_mae'):.4f}", f"{mean(runs, m, 'q_max'):.3f}")
                      for m in runs[0]})
    for n in ["Adult", "Power"]:
        d = load(f"ablation_{n}.json")
        if d is None:
            continue
        print("% ablation", n)
        for e, runs in d["results"].items():
            for v in runs[0]:
                print(e, v, f"fro2 {mean(runs, v, 'fro2'):.3g}", f"mean {mean(runs, v, 'mean'):.3g}",
                      f"evals {mean(runs, v, 'evals'):.0f}", f"time {mean(runs, v, 'time'):.2f}",
                      f"cap {mean(runs, v, 'capped'):.2f}", f"diff {mean(runs, v, 'diff_vs_full')}",
                      f"none {mean(runs, v, 'proj_none'):.3g} psd {mean(runs, v, 'proj_psd'):.3g} K {mean(runs, v, 'proj_K'):.3g}",
                      f"indef {np.mean([r[v]['raw_indef'] for r in runs]):.2f}")
    d = load("shift.json")
    if d:
        print("% shift", d["meta"])
        for k, byeps in d["results"].items():
            for e, runs in byeps.items():
                print(k, e, {m: (f"{mean(runs, m, 'fro2'):.3g}", f"{mean(runs, m, 'orig_rel'):.3f}") for m in runs[0]})
    d = load("dim.json")
    if d:
        print("% dim", d["meta"])
        for k, byeps in d["results"].items():
            for e, runs in byeps.items():
                print(k, e, {m: f"{np.mean([r[m] for r in runs]):.3f}" for m in runs[0]})
    d = load("runtime.json")
    if d:
        print("% runtime")
        print(json.dumps(d, indent=0)[:6000])
    for n in ["Adult", "Power"]:
        d = load(f"bits_{n}.json")
        if d is None:
            continue
        print("% bits", n)
        for e, byb in d["results"].items():
            for b, runs in byb.items():
                print(e, b, runs[0]["bits"], {m: f"{mean(runs, m, 'fro2'):.3g}" for m in ["COE2-EM", "COE2-LIN", "DM-PM-Q", "Split-EM"]})




def supplement(path):
    """LaTeX tables for the supplementary material."""
    L = []
    w = L.append
    meths = ["COE2-EM", "COE2-LIN", "Split-EM", "PM-PS", "DM-RR", "DM-RR-opt", "DM-PM", "DM-PM-Q", "OP-Lap"]
    head = " & ".join(m.replace("COE2", "COE$_2$") for m in meths)
    for key, title in (("fro2", r"Covariance error $\|\hat{\boldsymbol\Sigma}-\boldsymbol\Sigma^*\|_F^2$"),
                       ("mean", r"Mean error $\|\hat{\boldsymbol\mu}-\boldsymbol\mu^*\|_2^2$"),
                       ("rel", r"Relative Frobenius error $\|\hat{\boldsymbol\Sigma}-\boldsymbol\Sigma^*\|_F/\|\boldsymbol\Sigma^*\|_F$"),
                       ("spec", r"Spectral error $\|\hat{\boldsymbol\Sigma}-\boldsymbol\Sigma^*\|_2$"),
                       ("maxabs", r"Largest entrywise error $\max_{jk}|\hat\Sigma_{jk}-\Sigma^*_{jk}|$")):
        w(r"\begin{table*}[p]\centering\scriptsize\setlength{\tabcolsep}{2pt}")
        w(r"\caption{" + title + r", mean $\pm$ 95\% half-width.}")
        w(r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}ll" + "r" * len(meths) + r"@{}}\toprule")
        w(r"Dataset & $\varepsilon$ & " + head + r" \\\midrule")
        for n in DS:
            d = load(f"accuracy_{n}.json")
            res = d["results"]
            for i, e in enumerate(sorted(res, key=float)):
                cells = []
                for m in meths:
                    mu, h = mean(res[e], m, key), ci(res[e], m, key)
                    cells.append(f"${mu:.2e}\\pm{h:.1e}$".replace("e-0", "e-").replace("e+0", "e+"))
                w(f"{n if i == 0 else ''} & {float(e):g} & " + " & ".join(cells) + r" \\")
            w(r"\addlinespace[2pt]")
        w(r"\bottomrule\end{tabular}}\end{table*}")
    # solver diagnostics
    w(r"\begin{table}[t]\centering\footnotesize")
    w(r"\caption{COE$_2$-EM solver diagnostics in the accuracy study: problems ended by the 4{,}000-evaluation cap, largest fixed-point residual $\|F(\theta)-\theta\|_1$, mean time (s), and share of runs whose raw matrix was indefinite.}")
    w(r"\begin{tabular}{@{}llrrrr@{}}\toprule Dataset & $\varepsilon$ & capped & residual & time & indefinite \\\midrule")
    for n in DS:
        d = load(f"accuracy_{n}.json")
        res = d["results"]; dd = d["meta"]["d"]
        for i, e in enumerate(sorted(res, key=float)):
            runs = res[e]
            cap = sum(r["COE2-EM"]["capped"] for r in runs); tot = len(runs) * dd * (dd + 1) // 2
            fp = max(r["COE2-EM"]["fixed_point"] for r in runs)
            t = np.mean([r["COE2-EM"]["time"] for r in runs])
            ind = np.mean([r["COE2-EM"]["raw_indef"] for r in runs])
            w(f"{n if i == 0 else ''} & {float(e):g} & {cap}/{tot} & ${fp:.1e}$ & {t:.2f} & {100 * ind:.0f}\\% \\\\")
    w(r"\bottomrule\end{tabular}\end{table}")
    # channel
    ch = load("channel.json")
    w(r"\begin{table*}[t]\centering\footnotesize")
    w(r"\caption{Channel diagnostics for all budgets and bit depths. $\delta_1,\delta_2$: bias bounds of the linear decoder for $s$ and $s^2$; $\sigma_1^2,\sigma_2^2$: worst-case per-report variances; residuals are relative row-space residuals.}")
    w(r"\begin{tabular}{@{}rrrrrrrrrrrr@{}}\toprule $\varepsilon$ & $b$ & $G$ & rank $A$ & $\kappa(A)$ & $\delta_1$ & $\delta_2$ & $\|w_1\|_\infty$ & $\|w_2\|_\infty$ & $\sigma_1^2$ & $\sigma_2^2$ & res. $g_ug_v$ (tomo.) \\\midrule")
    for r in ch:
        rt = f"${r['resid_prod_tomo']:.1e}$" if "resid_prod_tomo" in r else "--"
        w(f"{r['eps']:g} & {r['b']} & {r['G']} & {r['rankA']} & {r['condA']:.3g} & ${r['lin_delta1']:.1e}$ & ${r['lin_delta2']:.1e}$ & {r['lin_wmax1']:.2f} & {r['lin_wmax2']:.2f} & {r['lin_var1']:.3g} & {r['lin_var2']:.3g} & {rt} \\\\")
    w(r"\bottomrule\end{tabular}\end{table*}")
    # attacks, all alphas
    for n in ["Adult", "Power"]:
        d = load(f"attacks_{n}.json")
        if d is None:
            continue
        ms_ = ["COE2-EM", "COE2-LIN", "Split-EM", "PM-PS", "DM-RR", "DM-PM-Q"]
        w(r"\begin{table*}[t]\centering\footnotesize")
        w(r"\caption{" + n + r": covariance error under attack (mean of 10 runs), chi-square flag rate, and the observed and bounded change of the COE$_2$-LIN matrix.}")
        w(r"\begin{tabular}{@{}lll" + "r" * 9 + r"@{}}\toprule $\varepsilon$ & $\alpha$ & attack & " + " & ".join(m.replace("COE2", "COE$_2$") for m in ms_) + r" & flag & obs. & bound \\\midrule")
        for e, runs in d["results"].items():
            w(f"{float(e):g} & 0 & clean & " + " & ".join(f"{np.mean([r['clean'][m]['fro2'] for r in runs]):.3g}" for m in ms_)
              + f" & {np.mean([r['clean']['chi2_p'] < 0.05 for r in runs]):.1f} & -- & -- \\\\")
            for k in runs[0]:
                if k == "clean":
                    continue
                a, st = k.split("|")
                w(f" & {a} & {st} & " + " & ".join(f"{np.mean([r[k][m]['fro2'] for r in runs]):.3g}" for m in ms_)
                  + f" & {np.mean([r[k]['chi2_p'] < 0.05 for r in runs]):.1f} & {np.mean([r[k]['lin_delta'] for r in runs]):.3g} & {np.mean([r[k]['lin_bound'] for r in runs]):.3g} \\\\")
        w(r"\bottomrule\end{tabular}\end{table*}")
    open(path, "w").write("\n".join(L))


if __name__ == "__main__":
    accuracy_table()
    ratios()
    other()
    supplement(os.path.join(RESULTS, "supplement_tables.tex"))
