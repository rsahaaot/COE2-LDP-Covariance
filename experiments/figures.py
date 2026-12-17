"""Figures for the paper (vector PDF). usage: python experiments/figures.py <out_dir>"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, LogLocator
from common import RESULTS

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS, "..", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 4,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STY = {"COE2-EM": (PAL[0], "o", "-"), "COE2-LIN": (PAL[6], "s", "-"), "Split-EM": (PAL[2], "^", "--"),
       "PM-PS": (PAL[3], "v", "--"), "DM-RR": (PAL[7], "D", ":"), "DM-PM-Q": (PAL[1], "P", ":"),
       "DM-PM": (PAL[4], "X", ":"), "DM-RR-ext": (PAL[7], "D", ":"), "DM-PM-Q-ext": (PAL[1], "P", ":")}
LAB = {"COE2-EM": "COE$_2$-EM", "COE2-LIN": "COE$_2$-LIN"}


def load(name):
    with open(os.path.join(RESULTS, name)) as fh:
        return json.load(fh)


def ms(runs, m, key):
    v = np.array([r[m][key] for r in runs if r[m].get(key) is not None], float)
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def line(ax, x, y, e, m):
    c, mk, ls = STY[m]
    ax.errorbar(x, y, yerr=e, color=c, marker=mk, ls=ls, label=LAB.get(m, m), capsize=1.5, elinewidth=0.7)


def accuracy():
    names = ["Adult", "Power", "Covertype", "MiniBooNE"]
    meths = ["COE2-EM", "COE2-LIN", "Split-EM", "PM-PS", "DM-RR", "DM-PM-Q"]
    fig, axes = plt.subplots(2, 5, figsize=(7.16, 3.3))
    for c, n in enumerate(names):
        f = os.path.join(RESULTS, f"accuracy_{n}.json")
        if not os.path.exists(f):
            continue
        d = load(f"accuracy_{n}.json")
        res = d["results"]
        eps = sorted(res, key=float)
        x = [float(e) for e in eps]
        for row, key in ((0, "fro2"), (1, "mean")):
            ax = axes[row, c]
            for m in meths:
                if row == 1 and m == "PM-PS":
                    continue
                y = [ms(res[e], m, key) for e in eps]
                line(ax, x, [a for a, _ in y], [b for _, b in y], m)
            if row == 0:
                ax.axhline(d["meta"]["normS2"], color="#999999", ls="--", lw=0.9)
                ax.set_title(f"{n}\nN={d['meta']['N']:,}, d={d['meta']['d']}")
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in x])
            if row == 1:
                ax.set_xlabel(r"$\varepsilon$")
        axes[0, 0].set_ylabel(r"$\|\hat\Sigma-\Sigma^*\|_F^2$")
        axes[1, 0].set_ylabel(r"$\|\hat\mu-\mu^*\|_2^2$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.3, h_pad=0.4)
    fig.savefig(os.path.join(OUT, "accuracy.pdf"))
    plt.close(fig)


def queries():
    names = [n for n in ["Adult", "Power", "MiniBooNE"] if os.path.exists(os.path.join(RESULTS, f"queries_{n}.json"))]
    if not names:
        return
    fig, axes = plt.subplots(2, len(names), figsize=(3.5, 2.9), squeeze=False)
    for c, n in enumerate(names):
        res = load(f"queries_{n}.json")["results"]
        eps = sorted(res, key=float); x = [float(e) for e in eps]
        for row, key in ((0, "fro2"), (1, "q_mae")):
            ax = axes[row, c]
            for m in ["COE2-EM", "DM-RR-ext", "DM-PM-Q-ext"]:
                y = [ms(res[e], m, key) for e in eps]
                line(ax, x, [a for a, _ in y], [b for _, b in y], m)
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in x])
            if row == 0:
                ax.set_title(n)
            else:
                ax.set_xlabel(r"$\varepsilon$")
        axes[0, 0].set_ylabel("cov. error")
        axes[1, 0].set_ylabel("query MAE")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.2)
    fig.savefig(os.path.join(OUT, "queries.pdf")); plt.close(fig)


def traces():
    f = os.path.join(RESULTS, "traces.json")
    if not os.path.exists(f):
        return
    d = load("traces.json")
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.7), sharey=True)
    for ax, e in zip(axes, ["1.0", "4.0"]):
        for k, c, lab in (("plain", PAL[1], "plain EM"), ("accel", PAL[0], "safeguarded SQUAREM")):
            r = d[e][k]
            g = np.maximum(np.array(r["gap"]), 1e-12)
            ax.plot(np.maximum(r["evals"], 1), g, color=c, label=lab)
            ax.plot(r["stop_evals"], max(r["stop_gap"], 1e-12), marker="o", color=c, ms=4)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(rf"$\varepsilon={float(e):g}$"); ax.set_xlabel("map evaluations")
    axes[0].set_ylabel(r"$J^\star-J$")
    axes[0].legend(frameon=False, loc="lower left", fontsize=6)
    fig.tight_layout(w_pad=0.3)
    fig.savefig(os.path.join(OUT, "traces.pdf")); plt.close(fig)


def attacks():
    names = [n for n in ["Power"] if os.path.exists(os.path.join(RESULTS, f"attacks_{n}.json"))]
    if not names:
        return
    meths = ["COE2-EM", "COE2-LIN", "Split-EM", "PM-PS", "DM-RR", "DM-PM-Q"]
    strats = ["max", "inflate", "deflate", "concentrate"]
    fig, axes = plt.subplots(len(names), 4, figsize=(7.16, 1.9 * len(names)), squeeze=False)
    for r_, n in enumerate(names):
        res = load(f"attacks_{n}.json")["results"]["1.0"]
        alphas = [0.01, 0.05, 0.1]
        for c, st in enumerate(strats):
            ax = axes[r_, c]
            for m in meths:
                y = [np.mean([run[f"{a}|{st}"][m]["fro2"] for run in res]) for a in alphas]
                cc, mk, ls = STY[m]
                ax.plot([100 * a for a in alphas], y, color=cc, marker=mk, ls=ls, label=LAB.get(m, m))
            ax.set_yscale("log"); ax.set_xticks([1, 5, 10])
            ax.set_title(f"{n}: {st}")
            if r_ == len(names) - 1:
                ax.set_xlabel(r"malicious users $\alpha$ (%)")
        axes[r_, 0].set_ylabel(r"$\|\hat\Sigma-\Sigma^*\|_F^2$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=0.3)
    fig.savefig(os.path.join(OUT, "attacks.pdf")); plt.close(fig)


def runtime():
    f = os.path.join(RESULTS, "runtime.json")
    if not os.path.exists(f):
        return
    d = load("runtime.json")
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2))
    Ns = [r["N"] for r in d["N_sweep"]]
    ax = axes[0]
    ax.plot(Ns, [r["count"]["t_count"] + r["count"]["t_solve"] for r in d["N_sweep"]], color=PAL[0], marker="o", label="COE$_2$-EM")
    ax.plot(Ns, [r["lin"]["t_count"] + r["lin"]["t_solve"] for r in d["N_sweep"]], color=PAL[6], marker="s", label="COE$_2$-LIN")
    mN = [r["N"] for r in d["N_sweep"] if "report" in r]
    ax.plot(mN, [r["report"]["t_solve"] for r in d["N_sweep"] if "report" in r], color=PAL[1], marker="^", label="report-level EM (run)")
    ax.plot(Ns, [r["report_projected"]["t_total"] for r in d["N_sweep"]], color=PAL[1], ls=":", marker="^", mfc="white",
            label="report-level EM (projected)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("users $N$"); ax.set_ylabel("server time (s)")
    ax = axes[1]
    ds = [r["d"] for r in d["d_sweep"]]
    ax.plot(ds, [r["t_solve"] for r in d["d_sweep"]], color=PAL[0], marker="o", label="COE$_2$-EM")
    ax.plot(ds, [r["t_lin"] for r in d["d_sweep"]], color=PAL[6], marker="s", label="COE$_2$-LIN")
    ax.set_yscale("log"); ax.set_xlabel("dimension $d$ (MiniBooNE)"); ax.set_xticks(ds)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.8), w_pad=0.4)
    fig.savefig(os.path.join(OUT, "runtime.pdf")); plt.close(fig)


def dim():
    f = os.path.join(RESULTS, "dim.json")
    if not os.path.exists(f):
        return
    d = load("dim.json")
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.6))
    c = 0
    for ds in ["MiniBooNE", "Covertype"]:
        keys = [k for k in d["results"] if k.startswith(ds + "|")]
        num = sorted([k for k in keys if not k.endswith("none")], key=lambda k: int(k.split("|")[1]))
        for e in ["1.0", "4.0"]:
            ax = axes[c]; c += 1
            xs = [int(k.split("|")[1]) for k in num]
            xn = max(xs) + 2
            for m in ["COE2-EM", "COE2-LIN", "DM-PM-Q", "DM-RR"]:
                ys = [np.mean([r[m] for r in d["results"][k][e]]) for k in num]
                col, mk, ls = STY[m]
                ax.plot(xs, ys, color=col, marker=mk, ls=ls, label=LAB.get(m, m))
                rn = d["results"][ds + "|none"][e]
                if m in rn[0]:
                    ax.plot([xn], [np.mean([r[m] for r in rn])], color=col, marker=mk, ls="none")
            ax.plot(xs, [np.mean([r["floor"] for r in d["results"][k][e]]) for k in num], color="#999999", ls="--", label="no-noise floor")
            ax.plot([xn], [np.mean([r["floor"] for r in d["results"][ds + "|none"][e]])], color="#999999", marker="_", ms=8)
            ax.set_xticks(xs + [xn]); ax.set_xticklabels([str(x) for x in xs] + ["none"])
            ax.set_yscale("log"); ax.set_title(rf"{ds}, $\varepsilon={float(e):g}$"); ax.set_xlabel("projected dimension $d$")
    axes[0].set_ylabel("relative error (orig. space)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.3)
    fig.savefig(os.path.join(OUT, "dim.pdf")); plt.close(fig)


def bits():
    names = [n for n in ["Adult", "Power"] if os.path.exists(os.path.join(RESULTS, f"bits_{n}.json"))]
    if not names:
        return
    fig, axes = plt.subplots(1, 2 * len(names), figsize=(7.16 if len(names) > 1 else 3.5, 1.8), squeeze=False)
    c = 0
    for n in names:
        res = load(f"bits_{n}.json")["results"]
        for e in ["1.0", "4.0"]:
            ax = axes[0, c]; c += 1
            bs = sorted(res[e], key=int)
            for m in ["COE2-EM", "COE2-LIN", "DM-PM-Q", "Split-EM"]:
                y = [ms(res[e][b], m, "fro2") for b in bs]
                line(ax, [int(b) for b in bs], [a for a, _ in y], [q for _, q in y], m)
            ax.set_yscale("log"); ax.set_xticks([int(b) for b in bs]); ax.set_xlabel("payload bits $b$")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(rf"{n}, $\varepsilon={float(e):g}$")
    axes[0, 0].set_ylabel(r"$\|\hat\Sigma-\Sigma^*\|_F^2$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.3)
    fig.savefig(os.path.join(OUT, "bits.pdf")); plt.close(fig)


if __name__ == "__main__":
    for f in (accuracy, queries, traces, attacks, runtime, dim, bits):
        f()
