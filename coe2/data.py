"""Datasets and public preprocessing maps.

Every dataset returns (Z, meta) where Z in [-1,1]^{N x d} holds the user records
after the public map phi. phi is fitted only on a public reference sample that is
disjoint from the user population. The general form of phi is

    z = clip( a * (W^T (x - m) / sd) + c , -1, 1 )

with W = I (no projection) for per-feature scaling, and a, c chosen from
reference quantiles. Dataset-specific transforms are listed in each loader.
Set the environment variable COE2_DATA to the folder that holds the raw files
(see data/README.md for download links and checksums).
"""
import os
import gzip
import numpy as np
import pandas as pd

DATA = os.environ.get("COE2_DATA", os.path.join(os.path.dirname(__file__), "..", "data", "raw"))


def quantile_map(Xref, lo_q=0.005, hi_q=0.995):
    """Per-feature affine map sending the reference [lo_q, hi_q] quantile range to [-1,1]."""
    lo = np.quantile(Xref, lo_q, axis=0)
    hi = np.quantile(Xref, hi_q, axis=0)
    hi = np.where(hi - lo < 1e-12, lo + 1.0, hi)
    a = 2.0 / (hi - lo)
    c = -1.0 - a * lo
    return dict(a=a, c=c, lo=lo, hi=hi)


def apply_quantile_map(X, mp):
    return np.clip(mp["a"] * X + mp["c"], -1.0, 1.0)


def pca_map(Xref, d, q=0.995):
    m = Xref.mean(0)
    sd = Xref.std(0) + 1e-12
    R = (Xref - m) / sd
    _, s, Vt = np.linalg.svd(R, full_matrices=False)
    W = Vt[:d].T
    c = np.quantile(np.abs(R @ W), q, axis=0)
    return dict(m=m, sd=sd, W=W, scale=c, explained=float((s[:d] ** 2).sum() / (s ** 2).sum()))


def apply_pca_map(X, mp):
    return np.clip(((X - mp["m"]) / mp["sd"]) @ mp["W"] / mp["scale"], -1.0, 1.0)


def _clip_frac(Zpre):
    return float(np.mean(np.abs(Zpre) > 1.0))


# --------------------------------------------------------------------- Adult
ADULT_COLS = [0, 2, 4, 10, 11, 12]   # age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week


def _adult_raw(fname):
    df = pd.read_csv(os.path.join(DATA, fname), header=None, skipinitialspace=True,
                     comment="|", na_values="?")
    X = df[ADULT_COLS].dropna().to_numpy(float)
    X[:, 1] = np.log(X[:, 1])
    X[:, 3] = np.log1p(X[:, 3])
    X[:, 4] = np.log1p(X[:, 4])
    return X, df


def adult(reference="test"):
    """Users: adult.data (32,561). Public reference: the separately released adult.test
    file (16,281 records), or a shifted reference (records with age < 35)."""
    Xu, _ = _adult_raw("adult.data")
    Xr, _ = _adult_raw("adult.test")
    if reference == "shifted":
        Xr = Xr[Xr[:, 0] < 35]
    mp = quantile_map(Xr)
    pre = mp["a"] * Xu + mp["c"]
    Z = np.clip(pre, -1, 1)
    return Z, dict(name="Adult", N=len(Z), d0=6, d=6, ref_size=len(Xr), clip_frac=_clip_frac(pre),
                   map=mp, X=Xu, Xref=Xr, kind="quantile", Zref=apply_quantile_map(Xr, mp))


# --------------------------------------------------------------------- Power
def power(d=4):
    """Minute-level readings of one household (2,049,280 complete records). Each reading is
    treated as one record (record-level privacy). Public reference: the first 2% of
    records in time order (16 Dec 2006 to mid Jan 2007), disjoint from the users."""
    f = os.path.join(DATA, "household_power_consumption.txt")
    df = pd.read_csv(f, sep=";", na_values="?", usecols=range(2, 9), low_memory=False).dropna()
    X = df.to_numpy(float)
    X[:, [0, 1, 3, 4, 5, 6]] = np.log1p(X[:, [0, 1, 3, 4, 5, 6]])
    nref = int(0.02 * len(X))
    Xr, Xu = X[:nref], X[nref:]
    mp = pca_map(Xr, d)
    pre = ((Xu - mp["m"]) / mp["sd"]) @ mp["W"] / mp["scale"]
    Z = np.clip(pre, -1, 1)
    return Z, dict(name="Power", N=len(Z), d0=7, d=d, ref_size=nref, clip_frac=_clip_frac(pre),
                   explained=mp["explained"], kind="pca", Zref=apply_pca_map(Xr, mp))


# --------------------------------------------------------------------- Covertype
COV_NUM = list(range(10))


def covertype(reference="random", seed=21):
    """Ten numeric cartographic attributes of 581,012 cells. A disjoint 2% sample is the
    public (consented) reference; 'shifted' draws it from wilderness area 1 only."""
    with gzip.open(os.path.join(DATA, "covtype.data.gz"), "rt") as fh:
        A = pd.read_csv(fh, header=None).to_numpy(float)
    X = A[:, COV_NUM]
    area1 = A[:, 10] == 1
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    nref = int(0.02 * len(X))
    ref = perm[:nref]
    if reference == "shifted":
        cand = perm[area1[perm]]
        ref = cand[:nref]
    mask = np.ones(len(X), bool)
    mask[ref] = False
    Xr, Xu = X[ref], X[mask]
    mp = quantile_map(Xr)
    pre = mp["a"] * Xu + mp["c"]
    Z = np.clip(pre, -1, 1)
    return Z, dict(name="Covertype", N=len(Z), d0=10, d=10, ref_size=nref, clip_frac=_clip_frac(pre),
                   map=mp, X=Xu, Xref=Xr, kind="quantile", Zref=apply_quantile_map(Xr, mp))


# --------------------------------------------------------------------- MiniBooNE
def _miniboone_raw():
    f = os.path.join(DATA, "MiniBooNE_PID.txt")
    X = pd.read_csv(f, sep=r"\s+", skiprows=1, header=None).to_numpy(float)
    X = X[(X > -998).all(1)]             # drop the records with the -999 missing-value code
    # public signed-log transform: some variables reach 1.6e7, so raw moments are dominated
    # by a handful of events; the transform is part of the public map phi
    return np.sign(X) * np.log1p(np.abs(X))


def miniboone(d=6, seed=31):
    """50 particle-identification variables of 129,593 complete events. A disjoint 2% random
    sample is the consented reference; the PCA map keeps d components. With d=None the
    per-feature quantile map is used without projection."""
    X = _miniboone_raw()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    nref = int(0.02 * len(X))
    Xr, Xu = X[perm[:nref]], X[perm[nref:]]
    if d is None:
        mp = quantile_map(Xr)
        pre = mp["a"] * Xu + mp["c"]
        Z = np.clip(pre, -1, 1)
        return Z, dict(name="MiniBooNE", N=len(Z), d0=50, d=50, ref_size=nref, clip_frac=_clip_frac(pre),
                       kind="quantile", map=mp, X=Xu, Xref=Xr, Zref=apply_quantile_map(Xr, mp))
    mp = pca_map(Xr, d)
    pre = ((Xu - mp["m"]) / mp["sd"]) @ mp["W"] / mp["scale"]
    Z = np.clip(pre, -1, 1)
    return Z, dict(name="MiniBooNE", N=len(Z), d0=50, d=d, ref_size=nref, clip_frac=_clip_frac(pre),
                   explained=mp["explained"], kind="pca", map=mp, X=Xu, Xref=Xr, Zref=apply_pca_map(Xr, mp))


LOADERS = {
    "Adult": lambda: adult(),
    "Power": lambda: power(),
    "Covertype": lambda: covertype(),
    "MiniBooNE": lambda: miniboone(),
}
