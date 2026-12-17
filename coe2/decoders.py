"""Server-side decoders for COE2 reports.

COE2-LIN : channel-aware linear moment decoder (unbiased up to a computable
           off-grid residual) followed by weighted least squares over tasks.
COE2-EM  : distributional decoder. Penalised EM for every marginal, then a
           tomographic EM for every pair whose M-step keeps the pair's margins
           equal to the fitted marginals. Safeguarded SQUAREM acceleration.
Both finish with the Euclidean projection onto K = {S psd, diag(S) <= 1}.
"""
import time
import numpy as np


# ===================================================================== projection
def proj_psd(S):
    S = 0.5 * (S + S.T)
    w, V = np.linalg.eigh(S)
    return (V * np.maximum(w, 0.0)) @ V.T


def proj_K(S, tol=1e-12, max_iter=2000):
    """Euclidean projection onto {psd} intersect {diag <= 1} by Dykstra's algorithm."""
    X = 0.5 * (S + S.T)
    P = np.zeros_like(X)
    Q = np.zeros_like(X)
    for _ in range(max_iter):
        Y = proj_psd(X + P)
        P = X + P - Y
        Xn = Y + Q
        dg = np.minimum(np.diag(Xn), 1.0)
        Xn = Xn.copy()
        np.fill_diagonal(Xn, dg)
        Q = Y + Q - Xn
        if np.max(np.abs(Xn - X)) < tol:
            X = Xn
            break
        X = Xn
    X = proj_psd(X)
    return X


def feasibility_report(S):
    w = np.linalg.eigvalsh(0.5 * (S + S.T))
    return dict(min_eig=float(w.min()), max_diag=float(np.max(np.diag(S))),
                indefinite=bool(w.min() < -1e-12), diag_violation=bool(np.max(np.diag(S)) > 1 + 1e-12))


# ===================================================================== linear decoder
class LinearDecoder:
    """Weights w_f with sum_l w_f[l] A[l, x] ~= f(x) for f(x) = x and x^2.

    The fit is done on a fine grid of K points that covers every possible input,
    so the reported residual bounds the bias for off-grid inputs as well.
    """

    def __init__(self, qpm, K=4001, ridge_rel=1e-11):
        C = qpm.C
        e = qpm.edges
        kinks = np.concatenate([(2 * e + C - 1) / (C + 1), (2 * e - C + 1) / (C + 1)])
        kinks = kinks[(kinks > -1) & (kinks < 1)]
        x = np.unique(np.concatenate([np.linspace(-1.0, 1.0, K), kinks]))
        self.spacing = float(np.max(np.diff(x)))
        A = qpm.channel(x)                      # L x K'
        AAt = A @ A.T
        lam = ridge_rel * np.trace(AAt) / AAt.shape[0]
        self.x, self.A = x, A
        self.w, self.resid, self.wmax, self.var = {}, {}, {}, {}
        for name, f in (("m1", x), ("m2", x * x)):
            w = np.linalg.solve(AAt + lam * np.eye(AAt.shape[0]), A @ f)
            fit = A.T @ w
            self.w[name] = w
            # the fit is linear in x between consecutive nodes; x^2 deviates from its
            # chord by at most spacing^2/4, which bounds the residual off the nodes
            extra = self.spacing ** 2 / 4.0 if name == "m2" else 0.0
            self.resid[name] = float(np.max(np.abs(fit - f))) + extra
            self.wmax[name] = float(np.max(np.abs(w)))
            # worst-case per-report variance over inputs
            self.var[name] = float(np.max(A.T @ (w * w) - fit * fit))

    def task_moments(self, H):
        n = H.sum(1)
        n_safe = np.maximum(n, 1.0)
        return H @ self.w["m1"] / n_safe, H @ self.w["m2"] / n_safe, n


def gls_moments(tasks, e1, e2, n):
    """Weighted least squares for mu and M = E[z z^T] from per-task moments."""
    d, T = tasks.d, tasks.T
    pidx = {p: i for i, p in enumerate(tasks.pairs)}
    X1 = np.zeros((T, d))
    X2 = np.zeros((T, d + tasks.m))
    for t in range(T):
        j, k, s = tasks.a[t], tasks.b[t], tasks.sgn[t]
        if tasks.kind[t] == 0:
            X1[t, j] = 1.0
            X2[t, j] = 1.0
        else:
            X1[t, j] = 0.5; X1[t, k] = 0.5 * s
            X2[t, j] = 0.25; X2[t, k] = 0.25; X2[t, d + pidx[(j, k)]] = 0.5 * s
    W = n.astype(float)
    mu = np.linalg.solve(X1.T @ (W[:, None] * X1), X1.T @ (W * e1))
    th = np.linalg.solve(X2.T @ (W[:, None] * X2), X2.T @ (W * e2))
    M = np.diag(th[:d])
    for (j, k), i in pidx.items():
        M[j, k] = M[k, j] = th[d + i]
    return mu, M


def coe2_lin(H, client, dec=None):
    t0 = time.perf_counter()
    if dec is None:
        dec = LinearDecoder(client.q)
    e1, e2, n = dec.task_moments(H)
    mu, M = gls_moments(client.tasks, e1, e2, n)
    mu = np.clip(mu, -1.0, 1.0)          # post-processing onto the known range
    S_raw = M - np.outer(mu, mu)
    S = proj_K(S_raw)
    return mu, S, dict(S_raw=S_raw, time=time.perf_counter() - t0)


# ===================================================================== SQUAREM
def squarem(Fmap, obj, x0, moments, tol_obj=1e-10, tol_mom=1e-7, max_eval=4000, accel=True, trace=None):
    """Safeguarded SQUAREM with positivity-preserving step control.

    Extrapolated points that leave the open simplex are pulled back toward the
    plain double step (gamma -> -1) instead of being clipped, so every iterate
    keeps full support. A candidate is accepted only if its objective is at
    least that of the plain double step.
    """
    x = x0.copy()
    o = obj(x)
    th = moments(x)
    nev, rej, backtracks, gmax = 0, 0, 0, 1.0
    status = "cap"
    while nev < max_eval:
        if accel:
            x1 = Fmap(x); x2 = Fmap(x1); nev += 2
            r = x1 - x
            v = x2 - x1 - r
            nr = np.sqrt(np.sum(r * r)); nv = np.sqrt(np.sum(v * v))
            xn = x2
            if nv > 0:
                g = -nr / nv
                gc = max(min(g, -1.0), -gmax)
                if gc == -1.0:
                    if g < -1.0:
                        gmax *= 4.0
                else:
                    xe = None
                    while gc < -1.0 - 1e-9:
                        cand = x - 2.0 * gc * r + gc * gc * v
                        if cand.min() > 0:
                            xe = cand
                            break
                        gc = 0.5 * (gc - 1.0)
                        backtracks += 1
                    if xe is not None:
                        xc = Fmap(xe); nev += 1
                        o2 = obj(x2)
                        oc = obj(xc)
                        if oc >= o2:
                            xn = xc
                            if gc <= -gmax + 1e-12:
                                gmax *= 4.0
                        else:
                            rej += 1
                            gmax = max(1.0, gmax / 4.0)
        else:
            xn = Fmap(x); nev += 1
        on = obj(xn)
        thn = moments(xn)
        if trace is not None:
            trace.append((nev, on))
        done = abs(on - o) / max(1.0, abs(o)) < tol_obj and np.max(np.abs(thn - th)) < tol_mom
        x, o, th = xn, on, thn
        if done:
            status = "ok"
            break
    fp = float(np.sum(np.abs(Fmap(x) - x)))
    return x, dict(evals=nev, rejected=rej, backtracks=backtracks, status=status, obj=o, fixed_point=fp)


# ===================================================================== EM problems
class Marginal:
    """MAP-EM for a latent distribution p on the grid from one histogram."""

    def __init__(self, h, A, kappa):
        self.h, self.A, self.kappa = h.astype(float), A, kappa
        self.mask = self.h > 0

    def F(self, p):
        Z = self.A @ p
        rho = np.zeros_like(Z)
        rho[self.mask] = self.h[self.mask] / Z[self.mask]
        e = p * (self.A.T @ rho) + self.kappa
        return e / e.sum()

    def obj(self, p):
        Z = self.A @ p
        return float(self.h[self.mask] @ np.log(Z[self.mask])) + self.kappa * float(np.sum(np.log(p)))


class Pair:
    """Tomographic MAP-EM for a G x G joint P from the plus and minus histograms.

    With fixed=True the M-step maximises the expected complete-data objective
    subject to row sums r and column sums c (exact constrained M-step solved in
    the dual by Newton's method), so every iterate keeps the given margins.
    With fixed=False the marginal histograms hj, hk enter the likelihood and P is
    unconstrained (ablation).
    """

    def __init__(self, hp, hm, AS, G, kappa, r=None, c=None, hj=None, hk=None, A=None):
        self.hp, self.hm, self.AS, self.G, self.kappa = hp.astype(float), hm.astype(float), AS, G, kappa
        u = np.arange(G)
        self.IP = (u[:, None] + u[None, :])
        self.IM = (u[:, None] - u[None, :] + G - 1)
        self.r, self.c = r, c
        self.fixed = r is not None
        self.hj, self.hk, self.A = hj, hk, A
        self.alpha = None
        self.beta = None

    def _proj(self, P):
        n = 2 * self.G - 1
        pp = np.bincount(self.IP.ravel(), weights=P.ravel(), minlength=n)
        pm = np.bincount(self.IM.ravel(), weights=P.ravel(), minlength=n)
        return pp, pm

    @staticmethod
    def _ratio(h, Z):
        out = np.zeros_like(Z)
        m = h > 0
        out[m] = h[m] / Z[m]
        return out

    def expected(self, P):
        pp, pm = self._proj(P)
        rp = self.AS.T @ self._ratio(self.hp, self.AS @ pp)
        rm = self.AS.T @ self._ratio(self.hm, self.AS @ pm)
        back = rp[self.IP] + rm[self.IM]
        if not self.fixed:
            rj = self.A.T @ self._ratio(self.hj, self.A @ P.sum(1))
            rk = self.A.T @ self._ratio(self.hk, self.A @ P.sum(0))
            back = back + rj[:, None] + rk[None, :]
        return P * back + self.kappa

    def F(self, P):
        E = self.expected(P)
        if not self.fixed:
            return E / E.sum()
        return self._mstep_fixed(E / E.sum())

    def _mstep_fixed(self, E, tol=1e-13, max_newton=60):
        G = self.G
        r, c = self.r, self.c
        if self.alpha is None:
            al = np.full(G, 0.5); be = np.full(G, 0.5)
        else:
            al, be = self.alpha.copy(), self.beta.copy()
        for _ in range(max_newton):
            S = al[:, None] + be[None, :]
            P = E / S
            ga = r - P.sum(1)
            gb = c - P.sum(0)
            if max(np.max(np.abs(ga)), np.max(np.abs(gb))) < tol:
                break
            W = P / S
            H = np.zeros((2 * G, 2 * G))
            H[:G, :G] = np.diag(W.sum(1))
            H[G:, G:] = np.diag(W.sum(0))
            H[:G, G:] = W
            H[G:, :G] = W.T
            grad = np.concatenate([ga, gb])
            delta = np.linalg.solve(H + 1e-12 * np.eye(2 * G), -grad)
            da, db = delta[:G], delta[G:]
            dS = da[:, None] + db[None, :]
            t = 1.0
            neg = dS < 0
            if np.any(neg):
                t = min(1.0, 0.95 * np.min(-S[neg] / dS[neg]))
            D0 = al @ r + be @ c - np.sum(E * np.log(S))
            while True:
                al2, be2 = al + t * da, be + t * db
                S2 = al2[:, None] + be2[None, :]
                D1 = al2 @ r + be2 @ c - np.sum(E * np.log(S2))
                if D1 <= D0 + 1e-4 * t * grad @ delta or t < 1e-10:
                    break
                t *= 0.5
            al, be = al2, be2
        self.alpha, self.beta = al, be
        P = E / (al[:, None] + be[None, :])
        return P / P.sum()

    def obj(self, P):
        pp, pm = self._proj(P)
        Zp, Zm = self.AS @ pp, self.AS @ pm
        o = float(self.hp[self.hp > 0] @ np.log(Zp[self.hp > 0]) + self.hm[self.hm > 0] @ np.log(Zm[self.hm > 0]))
        if not self.fixed:
            Zj, Zk = self.A @ P.sum(1), self.A @ P.sum(0)
            o += float(self.hj[self.hj > 0] @ np.log(Zj[self.hj > 0]) + self.hk[self.hk > 0] @ np.log(Zk[self.hk > 0]))
        return o + self.kappa * float(np.sum(np.log(P)))


def _kappa(n, G2, c0):
    """Per-cell pseudo-count: total prior mass c0 * sqrt(n), spread over the cells."""
    return c0 * np.sqrt(max(n, 1.0)) / G2


class EMDecoder:
    def __init__(self, qpm, G=32):
        self.G = G
        self.grid = np.linspace(-1.0, 1.0, G)
        self.sgrid = np.linspace(-1.0, 1.0, 2 * G - 1)
        self.A = qpm.channel(self.grid)
        self.AS = qpm.channel(self.sgrid)


def grid_size(eps, G_min=32):
    """Grid spacing at most half the PM noise standard deviation at input 0."""
    from .mechanisms import pm_variance
    sd0 = float(np.sqrt(pm_variance(0.0, eps)))
    return int(max(G_min, np.ceil(4.0 / sd0) + 1))


def coe2_em(H, client, G=None, c0=0.01, accel=True, fixed=True, dec=None, tol_obj=1e-10,
            tol_mom=1e-6, max_eval=4000, keep_joints=False):
    t0 = time.perf_counter()
    tasks = client.tasks
    d = tasks.d
    if G is None:
        G = grid_size(client.eps)
    if dec is None or dec.G != G:
        dec = EMDecoder(client.q, G)
    g = dec.grid
    diag = dict(evals=0, rejected=0, capped=0, fixed_point_max=0.0, problems=0)
    marg = []
    mu = np.zeros(d)
    S = np.zeros((d, d))
    mom1 = lambda p: np.array([p @ g, p @ g ** 2])
    for j in range(d):
        h = H[j]
        prob = Marginal(h, dec.A, _kappa(h.sum(), G, c0))
        p, info = squarem(prob.F, prob.obj, np.full(G, 1.0 / G), mom1, tol_obj, tol_mom, max_eval, accel)
        marg.append(p)
        mu[j] = p @ g
        S[j, j] = p @ (g - mu[j]) ** 2
        diag["evals"] += info["evals"]; diag["rejected"] += info["rejected"]
        diag["capped"] += info["status"] != "ok"; diag["problems"] += 1
        diag["fixed_point_max"] = max(diag["fixed_point_max"], info["fixed_point"])
    joints = {}
    t_index = {}
    for t in range(tasks.T):
        if tasks.kind[t] == 1:
            t_index[(tasks.a[t], tasks.b[t], tasks.sgn[t])] = t
    for (j, k) in tasks.pairs:
        hp = H[t_index[(j, k, 1)]]; hm = H[t_index[(j, k, -1)]]
        kap = _kappa(hp.sum() + hm.sum(), G * G, c0)
        if fixed:
            prob = Pair(hp, hm, dec.AS, G, kap, r=marg[j], c=marg[k])
        else:
            prob = Pair(hp, hm, dec.AS, G, kap, hj=H[j], hk=H[k], A=dec.A)
        mom2 = lambda P: np.array([g @ P @ g])
        P, info = squarem(prob.F, prob.obj, np.outer(marg[j], marg[k]), mom2, tol_obj, tol_mom, max_eval, accel)
        if fixed:
            S[j, k] = S[k, j] = g @ P @ g - mu[j] * mu[k]
        else:
            S[j, k] = S[k, j] = g @ P @ g - (P.sum(1) @ g) * (P.sum(0) @ g)
        if keep_joints:
            joints[(j, k)] = P
        diag["evals"] += info["evals"]; diag["rejected"] += info["rejected"]
        diag["capped"] += info["status"] != "ok"; diag["problems"] += 1
        diag["fixed_point_max"] = max(diag["fixed_point_max"], info["fixed_point"])
    diag["S_raw"] = S.copy()
    diag["time"] = time.perf_counter() - t0
    diag["marginals"] = marg
    if keep_joints:
        diag["joints"] = joints
    return mu, proj_K(S), diag
