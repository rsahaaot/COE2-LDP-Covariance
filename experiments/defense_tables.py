"""LaTeX tables of the defence comparison from results/defenses_<dataset>.json.
usage: python experiments/defense_tables.py   (writes results/defense_main.tex and
results/defense_supp.tex)"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
DATA = ["Adult", "Power"]
KEYS = ["clean", "max", "inflate", "deflate", "concentrate"]
SHORT = {"clean": "clean", "max": "max", "inflate": "inflate", "deflate": "deflate", "concentrate": "concentr."}
MAIN = ["COE2-EM", "COE2-EM+EMF", "COE2+EMF", "DM-PM-Q+EMF", "DM-RR+LDPRecover", "DM-RR+LDPRecover*"]
MAIN_HEAD = ["EM", "EM+EMF", "WLS+EMF", "DM-Q+EMF", "RR+LDPR", "RR+LDPR*"]
ALL = ["COE2-EM", "COE2-EM+EMF", "COE2+EMF", "COE2-LIN", "DM-PM-Q", "DM-PM-Q+EMF", "DM-RR",
       "DM-RR+LDPRecover", "DM-RR+LDPRecover*"]
ALL_HEAD = ["EM", "EM+EMF", "WLS+EMF", "LIN", "DM-Q", "DM-Q+EMF", "DM-RR", "RR+LDPR", "RR+LDPR*"]


def fmt(x):
    if x >= 0.01:
        return f"{x:#.2g}" if x < 10 else f"{x:.0f}"
    e = int(np.floor(np.log10(x)))
    m = x / 10 ** e
    return f"${m:.1f}{{\\times}}10^{{{e}}}$"


def cell(runs, key, m):
    return float(np.mean([r[key][m]["fro2"] for r in runs]))


def best_mark(vals):
    i = int(np.argmin(vals))
    out = [fmt(v) for v in vals]
    out[i] = ("{\\boldmath" + out[i] + "}") if out[i].startswith("$") else ("\\textbf{" + out[i] + "}")
    return out


def load(name):
    return json.load(open(os.path.join(RES, f"defenses_{name}.json")))["results"]


def main_table(eps="1.0", alpha="0.05"):
    rows = []
    for name in DATA:
        r = load(name)[eps]
        for i, k in enumerate(KEYS):
            key = "clean" if k == "clean" else f"{alpha}|{k}"
            vals = [cell(r, key, m) for m in MAIN]
            g = np.mean([x[key]["gamma_hat_mean"] for x in r])
            lab = name if i == 0 else ""
            rows.append(f"{lab} & {SHORT[k]} & " + " & ".join(best_mark(vals)) + f" & {g:.3f} \\\\")
        rows.append("\\addlinespace[2pt]")
    rows = rows[:-1]
    head = "Data & Attack & " + " & ".join(MAIN_HEAD) + " & $\\bar\\gamma$ \\\\"
    return ("\\begin{tabular}{@{}ll" + "r" * (len(MAIN) + 1) + "@{}}\n\\toprule\n" + head +
            "\n\\midrule\n" + "\n".join(rows) + "\n\\botrule\n\\end{tabular}\n")


def supp_table():
    out = []
    for name in DATA:
        R = load(name)
        for eps in ("1.0", "4.0"):
            r = R[eps]
            rows = []
            for a in ("0.01", "0.05", "0.1"):
                for k in KEYS[1:]:
                    key = f"{a}|{k}"
                    vals = [cell(r, key, m) for m in ALL]
                    rows.append(f"{float(a):.0%} & {SHORT[k]} & ".replace("%", "\\%") + " & ".join(best_mark(vals)) + " \\\\")
                rows.append("\\addlinespace[2pt]")
            vals = [cell(r, "clean", m) for m in ALL]
            rows.insert(0, "0\\% & clean & " + " & ".join(best_mark(vals)) + " \\\\\n\\addlinespace[2pt]")
            rows = rows[:-1]
            head = "$\\alpha$ & Attack & " + " & ".join(ALL_HEAD) + " \\\\"
            out.append(
                "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}"
                f"\\caption{{Covariance error with dedicated poisoning defences on {name}, "
                f"$\\varepsilon={float(eps):g}$ (mean of {len(r)} runs; lowest in bold).}}\n"
                "\\begin{tabular}{@{}ll" + "r" * len(ALL) + "@{}}\\toprule " + head + "\\midrule\n" +
                "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    return "\n".join(out)


def timing():
    t = {}
    for name in DATA:
        r = load(name)["1.0"]
        t[name] = float(np.mean([x["0.05|max"]["COE2+EMF"]["time"] for x in r]))
    return t


if __name__ == "__main__":
    open(os.path.join(RES, "defense_main.tex"), "w").write(main_table())
    open(os.path.join(RES, "defense_supp.tex"), "w").write(supp_table())
    print(timing())
