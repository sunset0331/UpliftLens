"""
Covariate balance between treatment and control.

In a correctly randomised experiment, pre-treatment covariates have the same
distribution in both arms, so every standardised mean difference (SMD) is close
to zero: its sampling standard error is about sqrt(1/n_t + 1/n_c). A common
practical threshold is |SMD| < 0.1 for "balanced enough"; with millions of
units, z = SMD / SE shows whether a difference is chance or systematic.

A second, multivariate check is how well the covariates predict treatment: the
cross-validated ROC AUC of a propensity model is 0.5 under randomisation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np


def smd_table(X, t, names: Sequence[str]) -> List[Dict]:
    X = np.asarray(X, dtype=float)
    t = np.asarray(t).astype(bool)
    n_t, n_c = int(t.sum()), int((~t).sum())
    se_null = math.sqrt(1 / n_t + 1 / n_c)
    rows = []
    for j, name in enumerate(names):
        a, b = X[t, j], X[~t, j]
        sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        smd = (a.mean() - b.mean()) / sd if sd > 0 else 0.0
        rows.append({
            "feature": name,
            "mean_treated": float(a.mean()),
            "mean_control": float(b.mean()),
            "smd": float(smd),
            "z": float(smd / se_null),
        })
    return rows


def balance_summary(rows: List[Dict], practical_threshold: float = 0.1, z_threshold: float = 4.0) -> Dict:
    abs_smd = [abs(r["smd"]) for r in rows]
    return {
        "max_abs_smd": max(abs_smd),
        "worst_feature": rows[int(np.argmax(abs_smd))]["feature"],
        "n_features": len(rows),
        "n_over_practical_threshold": sum(a > practical_threshold for a in abs_smd),
        "n_systematic": sum(abs(r["z"]) > z_threshold for r in rows),
        "practical_threshold": practical_threshold,
        "z_threshold": z_threshold,
    }
