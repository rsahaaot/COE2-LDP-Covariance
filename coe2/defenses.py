"""Server-side defences against data poisoning, applied to the same reports.

EMF   : the expectation-maximization filter of the Differential Aggregation
        Protocol (Du et al., ICDE 2023). Normal users are modelled through the
        exact quantized-PM channel on an input grid; poison reports are modelled
        as un-perturbed mass on the output levels of one side of the centre. The
        side is chosen by the smaller variance of the recovered normal
        histogram (their Algorithm 3); the fraction of malicious users is the
        total poison mass (EMF), after which the constrained refits EMF* and
        CEMF* are run with the suppression threshold 0.5*gamma/(L/2) used in
        their experiments.
LDPRecover : the constraint-inference recovery of Sun et al. (ICDE 2024) for a
        generalized randomized-response frequency oracle, used here on the binary
        direct-moment protocol, which is randomized rounding followed by binary
        randomized response. Both the no-knowledge version and LDPRecover*
        (target item known) are provided.
"""
import numpy as np


# ------------------------------------------------------------------------ EMF
def _em(c, M, theta, fixed_split=None, n_norm=None, max_iter=5000, tol=1e-10):
    """EM for counts c ~ Multinomial(M theta). fixed_split=(gamma, n_norm) enforces
    sum(theta[:n_norm]) = 1-gamma and sum(theta[n_norm:]) = gamma (EMF*)."""
    ll_old = -np.inf
    for _ in range(max_iter):
        mix = M @ theta
        z = np.where(c > 0, c / np.maximum(mix, 1e-300), 0.0)
        P = theta * (M.T @ z)
        if fixed_split is None:
            theta = P / P.sum()
        else:
            g, k = fixed_split
            px, py = P[:k], P[k:]
            tx = (1.0 - g) * px / max(px.sum(), 1e-300)
            ty = g * py / py.sum() if py.sum() > 0 else py
            theta = np.concatenate([tx, ty])
        ll = float(c @ np.log(np.maximum(M @ theta, 1e-300)))
        if abs(ll - ll_old) < tol * max(1.0, abs(ll)):
            break
        ll_old = ll
    return theta


def emf_task(h, A, side=None):
    """Filter one task histogram h (L levels) with channel A (L x G).

    Returns (x, gamma, side): x is the recovered normal input histogram on the
    grid (sums to 1), gamma the estimated poison fraction."""
    L, G = A.shape
    half = L // 2
    sides = ("left", "right") if side is None else (side,)
    best = None
    for sd in sides:
        lv = np.arange(half) if sd == "left" else np.arange(half, L)
        Mp = np.zeros((L, half)); Mp[lv, np.arange(half)] = 1.0
        M = np.hstack([A, Mp])
        th0 = np.full(G + half, 1.0 / (G + half))
        th = _em(h, M, th0)                                  # EMF
        x, y = th[:G], th[G:]
        gam = float(y.sum())
        th = _em(h, M, th, fixed_split=(gam, G))             # EMF*
        keep = th[G:] >= 0.5 * gam / half                    # CEMF*: suppress small poison buckets
        if gam > 0 and keep.any():
            Mk = np.hstack([A, Mp[:, keep]])
            thk = np.concatenate([th[:G], th[G:][keep]])
            thk = _em(h, Mk, thk, fixed_split=(gam, G))
            x = thk[:G]
        else:
            x = th[:G]
        x = x / x.sum()
        score = float(np.var(x))
        if best is None or score < best[0]:
            best = (score, x, gam, sd)
    return best[1], best[2], best[3]


def emf_histograms(H, A):
    """Apply EMF to every row of H. Returns (X, gamma) with X[t] the normal input
    histogram of task t and gamma[t] its estimated poison fraction."""
    X, gam = [], []
    for h in H:
        x, g, _ = emf_task(h, A)
        X.append(x); gam.append(g)
    return np.array(X), np.array(gam)


# ----------------------------------------------------------------- LDPRecover
def ldprecover_binary(y, tid, T, eps, eta=0.2, target=None):
    """LDPRecover on binary randomized response (items -1 and +1, domain size 2).

    y: raw +-1 outputs, tid: task ids. Returns per-task recovered means
    E[x_t] = f(+1) - f(-1). target: None (no knowledge) or a length-T array with
    +1 / -1 / 0 giving the target item of each task (LDPRecover*); 0 = no target.
    """
    p = np.exp(eps) / (1.0 + np.exp(eps))
    q = 1.0 - p
    dsz = 2
    n = np.bincount(tid, minlength=T).astype(float)
    n_plus = np.bincount(tid, weights=(y > 0).astype(float), minlength=T)
    o_plus = n_plus / np.maximum(n, 1.0)
    fz = np.stack([((1.0 - o_plus) - q) / (p - q), (o_plus - q) / (p - q)], 1)   # items (-1, +1)
    total_fake = (1.0 - q * dsz) / (p - q)
    out = np.zeros(T)
    for t in range(T):
        f = fz[t]
        tg = 0 if target is None else int(target[t])
        if tg == 0:
            D1 = f > 0
            fy = np.where(D1, total_fake / max(D1.sum(), 1), 0.0)
        else:
            ti = 1 if tg > 0 else 0
            fy = np.full(2, -q * dsz / (1 * (p - q)))            # non-target items
            fy[ti] = total_fake - fy[1 - ti]                     # remaining mass on the target
        g = (1.0 + eta) * f - eta * fy
        out[t] = _simplex(g) @ np.array([-1.0, 1.0])
    return out


def _simplex(v):
    """Euclidean projection onto the probability simplex."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    k = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / k > 0)[0][-1]
    tau = css[rho] / (rho + 1.0)
    return np.maximum(v - tau, 0.0)
