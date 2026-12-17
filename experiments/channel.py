"""Identifiability and conditioning of the report channels.

For each budget and bit depth this script reports
  * rank and condition number of the grid channel A (L x G),
  * rank of the tomographic pair operator (plus/minus projections and both margins),
  * relative row-space residual of the product functional g_u g_v for the
    tomographic operator and for the budget-split product channel A' (x) A',
  * bias bound delta, max weight and worst-case per-report variance of the
    channel-aware linear decoder for s and s^2 (fitted on the continuum).
"""
import numpy as np
from common import dump, LinearDecoder, grid_size
from coe2.mechanisms import QuantizedPM


def rank_cond(M, tol=1e-10):
    s = np.linalg.svd(M, compute_uv=False)
    r = int(np.sum(s > tol * s[0]))
    return r, float(s[0] / s[r - 1])


def rowspace_resid(M, f, tol=1e-10):
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    V = Vt[s > tol * s[0]]
    return float(np.linalg.norm(f - V.T @ (V @ f)) / np.linalg.norm(f))


def tomographic_operator(A_S, G):
    u = np.arange(G)
    IP = (u[:, None] + u[None, :]).ravel()
    IM = (u[:, None] - u[None, :] + G - 1).ravel()
    n = 2 * G - 1
    Pp = np.zeros((n, G * G)); Pp[IP, np.arange(G * G)] = 1.0
    Pm = np.zeros((n, G * G)); Pm[IM, np.arange(G * G)] = 1.0
    R = np.kron(np.eye(G), np.ones((1, G)))
    C = np.kron(np.ones((1, G)), np.eye(G))
    return np.vstack([A_S @ Pp, A_S @ Pm, R, C])


def main():
    out = []
    for eps in [0.5, 1.0, 2.0, 4.0, 8.0]:
        for b in [3, 4, 6, 8]:
            q = QuantizedPM(eps, b)
            lin = LinearDecoder(q)
            G = grid_size(eps)
            g = np.linspace(-1, 1, G)
            A = q.channel(g)
            rA, cA = rank_cond(A)
            rec = dict(eps=eps, b=b, L=q.L, G=G, rankA=rA, condA=cA,
                       resid_g=rowspace_resid(A, g), resid_g2=rowspace_resid(A, g * g),
                       lin_delta1=lin.resid["m1"], lin_delta2=lin.resid["m2"],
                       lin_wmax1=lin.wmax["m1"], lin_wmax2=lin.wmax["m2"],
                       lin_var1=lin.var["m1"], lin_var2=lin.var["m2"])
            if b in (3, 6):
                Gp = 32
                gp = np.linspace(-1, 1, Gp)
                sg = np.linspace(-1, 1, 2 * Gp - 1)
                T = tomographic_operator(q.channel(sg), Gp)
                f = np.outer(gp, gp).ravel()
                rT, _ = rank_cond(T)
                rec.update(rank_tomo=rT, cells=Gp * Gp, resid_prod_tomo=rowspace_resid(T, f))
                qs = QuantizedPM(eps / 2.0, b)
                As = qs.channel(gp)
                K = np.kron(As, As)
                rK, cK = rank_cond(K)
                rec.update(rank_split=rK, cond_split=cK, resid_prod_split=rowspace_resid(K, f))
            out.append(rec)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    dump(out, "channel.json")


if __name__ == "__main__":
    main()
