"""Shared helpers for the experiment scripts."""
import os
import sys
import json
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
RESULTS = os.environ.get("COE2_RESULTS", os.path.join(ROOT, "results"))
os.makedirs(RESULTS, exist_ok=True)

from coe2.protocol import COE2Client                      # noqa: E402
from coe2.decoders import (coe2_em, coe2_lin, LinearDecoder, EMDecoder, grid_size,  # noqa: E402
                           feasibility_report, proj_K)
from coe2.baselines import (direct_moments, dm_opt_weights, SplitClient, pm_ps,   # noqa: E402
                            split_em, op_laplace, dm_bits)

EPS = [0.5, 1.0, 2.0, 4.0, 8.0]


def truth(Z):
    return Z.mean(0), np.cov(Z, rowvar=False, bias=True)


def metrics(mu, S, mt, St):
    D = S - St
    return dict(mean=float(np.sum((mu - mt) ** 2)), fro2=float(np.sum(D * D)),
                rel=float(np.linalg.norm(D) / np.linalg.norm(St)),
                spec=float(np.linalg.norm(D, 2)), maxabs=float(np.max(np.abs(D))))


def subspace_err(S, St, k=2):
    """Spectral norm of the difference of the projectors on the top-k eigenspaces."""
    _, U = np.linalg.eigh(St); U = U[:, ::-1][:, :k]
    _, V = np.linalg.eigh(0.5 * (S + S.T)); V = V[:, ::-1][:, :k]
    return float(np.linalg.norm(U @ U.T - V @ V.T, 2))


def regression_err(S, St):
    """Relative error of the population least-squares coefficients of the last attribute
    on the others, computed from the covariance (ridge 1e-6 for numerical safety)."""
    d = S.shape[0]
    def beta(M):
        return np.linalg.solve(M[:-1, :-1] + 1e-6 * np.eye(d - 1), M[:-1, -1])
    bt = beta(St)
    return float(np.linalg.norm(beta(S) - bt) / max(np.linalg.norm(bt), 1e-12))


def full_metrics(mu, S, mt, St, S_raw=None):
    out = metrics(mu, S, mt, St)
    out["pca"] = subspace_err(S, St)
    out["reg"] = regression_err(S, St)
    if S_raw is not None:
        f = feasibility_report(S_raw)
        out["raw_indef"] = f["indefinite"]
        out["raw_diagviol"] = f["diag_violation"]
        out["raw_fro2"] = float(np.sum((S_raw - St) ** 2))
    return out


def dump(obj, name):
    path = os.path.join(RESULTS, name)
    with open(path, "w") as fh:
        json.dump(obj, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return path


def load(name):
    with open(os.path.join(RESULTS, name)) as fh:
        return json.load(fh)


def summarize(vals):
    v = np.asarray([x for x in vals if x is not None], float)
    if len(v) == 0:
        return None
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
                median=float(np.median(v)), n=int(len(v)))
