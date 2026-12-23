"""outcome_probe: time-window evaluation of patient-state embeddings.

Question it answers: does a patient representation S(t0), computed at baseline, contain the future?
Operationally: a LIGHTWEIGHT head (L2 logistic, fixed C, no tuning) is fit on S(t0) to predict
"death within h months", and scored out-of-fold with censoring-aware metrics.

Design rules (each one is a way these evaluations usually go wrong):
  1. Patient-level folds. Every unsupervised step (scaling, PCA) is fit on the training fold only.
  2. Censoring is handled, not dropped: Uno's IPCW time-dependent AUC and IPCW Brier at horizon h.
  3. Training labels exclude patients censored before h (their window outcome is unknown).
  4. Uncertainty is a patient-level bootstrap on pooled out-of-fold risk, with PAIRED differences
     between embeddings, because n is small and unpaired CIs overstate separation.
  5. A leakage canary: the same pipeline run on survival labels shuffled across patients must give AUC ~ 0.5.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HORIZONS = (12, 24, 36)  # months


# ---------------------------------------------------------------- censoring-aware metrics
def km_censoring(time, event):
    """Kaplan-Meier survivor function of the CENSORING distribution G(t) = P(C > t)."""
    order = np.argsort(time)
    t, cens = time[order], 1 - event[order]
    ut = np.unique(t[cens == 1])
    G, s = [], 1.0
    for u in ut:
        at_risk = (t >= u).sum()
        d = ((t == u) & (cens == 1)).sum()
        s *= 1 - d / at_risk
        G.append(s)
    ut, G = np.array(ut), np.array(G)

    def f(x):
        x = np.atleast_1d(x)
        idx = np.searchsorted(ut, x, side="right") - 1
        return np.where(idx >= 0, G[np.clip(idx, 0, None)] if len(G) else 1.0, 1.0)
    return f


def uno_auc(time, event, risk, h, G=None):
    """Uno's IPCW cumulative/dynamic AUC at horizon h. Cases: died by h. Controls: alive past h."""
    G = G or km_censoring(time, event)
    case = (time <= h) & (event == 1)
    ctrl = time > h
    if case.sum() == 0 or ctrl.sum() == 0:
        return np.nan
    w = 1.0 / np.clip(G(time[case]), 1e-3, None)
    rc, rk = risk[case], risk[ctrl]
    cmp = (rc[:, None] > rk[None, :]) + 0.5 * (rc[:, None] == rk[None, :])
    return float((w[:, None] * cmp).sum() / (w.sum() * ctrl.sum()))


def harrell_c(time, event, risk):
    num = den = 0.0
    for i in np.where(event == 1)[0]:
        m = time > time[i]
        den += m.sum()
        num += (risk[i] > risk[m]).sum() + 0.5 * (risk[i] == risk[m]).sum()
    return num / den if den else np.nan


def ipcw_brier(time, event, p, h, G=None):
    """IPCW Brier score at horizon h for predicted P(death by h). Lower is better."""
    G = G or km_censoring(time, event)
    dead = (time <= h) & (event == 1)
    alive = time > h
    w = np.where(dead, 1 / np.clip(G(time), 1e-3, None), np.where(alive, 1 / np.clip(G(np.full_like(time, h)), 1e-3, None), 0.0))
    y = dead.astype(float)
    return float(np.mean(w * (p - y) ** 2))


# ---------------------------------------------------------------- embeddings
class Modality:
    """A named block of baseline features and how it is turned into an embedding, fit on TRAIN only."""

    def __init__(self, name, X, pca=None):
        self.name, self.X, self.pca = name, np.asarray(X, float), pca

    def fit_transform(self, tr, te):
        sc = StandardScaler().fit(self.X[tr])
        A, B = sc.transform(self.X[tr]), sc.transform(self.X[te])
        if self.pca:
            p = PCA(self.pca, random_state=0).fit(A)
            A, B = p.transform(A), p.transform(B)
            s = A.std(0) + 1e-9
            A, B = A / s, B / s
        return A, B


def build_embedder(mods):
    def emb(tr, te):
        pairs = [m.fit_transform(tr, te) for m in mods]
        return np.hstack([p[0] for p in pairs]), np.hstack([p[1] for p in pairs])
    return emb


def precomputed_embedder(Z):
    """Plug in your own embeddings (n_patients x d, row order = dataset order). Only scaling is fit in-fold."""
    Z = np.asarray(Z, float)

    def emb(tr, te):
        sc = StandardScaler().fit(Z[tr])
        return sc.transform(Z[tr]), sc.transform(Z[te])
    return emb


# ---------------------------------------------------------------- cross-validated scoring
def oof_risk(embedder, time, event, h, repeats=10, folds=5, C=0.05, seed=0):
    """Out-of-fold P(death by h), averaged over repeated stratified CV. One value per patient."""
    n = len(time)
    acc, cnt = np.zeros(n), np.zeros(n)
    strat = event + 2 * (time > h)
    for r in range(repeats):
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
        for tr, te in skf.split(np.zeros(n), strat):
            Xtr, Xte = embedder(tr, te)
            known = (event[tr] == 1) & (time[tr] <= h) | (time[tr] > h)  # window outcome observed
            y = ((event[tr] == 1) & (time[tr] <= h)).astype(int)
            if known.sum() < 20 or y[known].min() == y[known].max():
                continue
            clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr[known], y[known])
            acc[te] += clf.predict_proba(Xte)[:, 1]
            cnt[te] += 1
    return acc / np.maximum(cnt, 1)


def evaluate(embedder, time, event, horizons=HORIZONS, n_boot=400, seed=0, **kw):
    """Return {h: dict(auc, brier, risk)} and C-index at the longest horizon's risk."""
    rng = np.random.default_rng(seed)
    out = {}
    for h in horizons:
        risk = oof_risk(embedder, time, event, h, seed=seed, **kw)
        G = km_censoring(time, event)
        auc = uno_auc(time, event, risk, h, G)
        out[h] = dict(risk=risk, auc=auc, brier=ipcw_brier(time, event, risk, h, G), c=harrell_c(time, event, risk))
    return out


def bootstrap_auc(time, event, risk, h, n_boot=400, seed=0):
    rng = np.random.default_rng(seed)
    n = len(time)
    v = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        v.append(uno_auc(time[i], event[i], risk[i], h))
    v = np.array([x for x in v if not np.isnan(x)])
    return np.percentile(v, [2.5, 97.5])


def paired_bootstrap(time, event, risk_a, risk_b, h, n_boot=400, seed=0):
    """AUC(a) - AUC(b) with the SAME bootstrap resamples. Returns (delta, lo, hi)."""
    rng = np.random.default_rng(seed)
    n = len(time)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        a, b = uno_auc(time[i], event[i], risk_a[i], h), uno_auc(time[i], event[i], risk_b[i], h)
        if not (np.isnan(a) or np.isnan(b)):
            d.append(a - b)
    d = np.array(d)
    base = uno_auc(time, event, risk_a, h) - uno_auc(time, event, risk_b, h)
    return base, *np.percentile(d, [2.5, 97.5])


# ---------------------------------------------------------------- leakage canary
def leaky_selection_auc(X, time, event, h, k=10, repeats=10, folds=5, C=0.05, seed=0):
    """THE COMMON MISTAKE: pick the k features most associated with the label using ALL patients,
    then cross-validate. Returns the (inflated) Uno AUC. Compare with the honest in-fold version."""
    y = ((event == 1) & (time <= h)).astype(float)
    known = ((event == 1) & (time <= h)) | (time > h)
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    corr = np.abs((Xs[known] * (y[known] - y[known].mean())[:, None]).mean(0))
    top = np.argsort(-corr)[:k]
    Z = X[:, top]
    return uno_auc(time, event, oof_risk(precomputed_embedder(Z), time, event, h, repeats=repeats, folds=folds, C=C, seed=seed), h)


def honest_selection_embedder(X, time, event, h, k=10):
    """Same selection, done correctly: inside each training fold only."""
    def emb(tr, te):
        known = (((event[tr] == 1) & (time[tr] <= h)) | (time[tr] > h))
        y = ((event[tr] == 1) & (time[tr] <= h)).astype(float)
        sc = StandardScaler().fit(X[tr])
        A, B = sc.transform(X[tr]), sc.transform(X[te])
        corr = np.abs((A[known] * (y[known] - y[known].mean())[:, None]).mean(0))
        top = np.argsort(-corr)[:k]
        return A[:, top], B[:, top]
    return emb
