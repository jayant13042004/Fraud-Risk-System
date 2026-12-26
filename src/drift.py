"""Data / prediction drift detection: PSI + Kolmogorov-Smirnov.

PSI rule of thumb: <0.1 stable | 0.1-0.25 moderate shift | >0.25 major shift (investigate / retrain).
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(ref, cur, bins=10, eps=1e-4):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status(v):
    return "MAJOR" if v > 0.25 else "MODERATE" if v > 0.10 else "STABLE"


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ref.columns:
        p = psi(ref[c], cur[c])
        ks = ks_2samp(ref[c], cur[c])
        rows.append({"feature": c, "psi": p, "ks_stat": float(ks.statistic),
                     "ks_pvalue": float(ks.pvalue), "status": status(p)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
