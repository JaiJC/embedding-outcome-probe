"""Run: python tests/test_metrics.py   (no pytest needed)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from sklearn.metrics import roc_auc_score
import outcome_probe as sp

rng = np.random.default_rng(0)
n = 400
risk = rng.normal(size=n)
t = rng.exponential(24 * np.exp(-0.7 * risk))

# 1) With no censoring, Uno's IPCW AUC must equal the ordinary ROC AUC of (died by h) vs (alive past h).
e = np.ones(n, int)
for h in (12, 24):
    ref = roc_auc_score((t <= h).astype(int), risk)
    got = sp.uno_auc(t, e, risk, h)
    assert abs(ref - got) < 1e-9, (h, ref, got)

# 2) Heavy random censoring: IPCW AUC should stay close to the uncensored truth, naive "drop censored" drifts.
c = rng.exponential(30, n)
tc, ec = np.minimum(t, c), (t <= c).astype(int)
truth = roc_auc_score((t <= 24).astype(int), risk)
ipcw = sp.uno_auc(tc, ec, risk, 24)
assert abs(ipcw - truth) < 0.04, (ipcw, truth)

# 3) Harrell C: perfectly ordered risk gives 1.0.
assert sp.harrell_c(np.arange(1, 6, dtype=float), np.ones(5, int), -np.arange(1, 6, dtype=float)) == 1.0

# 4) Brier at h for the oracle probability beats a constant prediction.
p_or = (t <= 24).astype(float)
assert sp.ipcw_brier(t, np.ones(n, int), p_or, 24) < sp.ipcw_brier(t, np.ones(n, int), np.full(n, 0.5), 24)
print("all metric tests passed")
