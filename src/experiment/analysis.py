"""
End-to-end experiment analysis of the Criteo Uplift v2.1 A/B test.

Order of work (each step's result goes into one dictionary):

1. Data quality    rows, missing values, duplicate rows (overall and among visitors)
2. Design checks   sample ratio vs the 85 % split in the file and the 84.6 % the
                   dataset card states; covariate balance (SMD per feature, and the
                   cross-fitted propensity model's ROC AUC: 0.5 under randomisation)
3. Effects         for visit and conversion: unadjusted difference and relative lift;
                   regression adjustment (ANCOVA); CUPAC; doubly robust AIPW
4. Non-compliance  only a few treated users were actually exposed to an ad: effect of
                   assignment (ITT) vs effect of exposure (LATE, Wald and AIPW-based),
                   next to the selection-biased exposed-vs-unexposed comparison
5. Power           minimum detectable effect at this sample size, and the sample size a
                   follow-up test would need for given relative lifts

The machine-learning steps (propensity, CUPAC, AIPW) are cross-fitted and can be
switched off with ml=False for a quick run.
"""

from __future__ import annotations

import time
from typing import Dict, Sequence

import numpy as np
import pandas as pd

from src.experiment.adjustment import aipw, ancova, cross_fit_proba, cupac, make_folds
from src.experiment.balance import balance_summary, smd_table
from src.experiment.effects import proportion_effect
from src.experiment.noncompliance import counts_from_arrays, late_from_influence, wald_late
from src.experiment.power import mde, sample_size
from src.experiment.srm import srm_test

FEATURES = [f"f{i}" for i in range(12)]
OUTCOMES = ("visit", "conversion")
FILE_SHARE = 0.85          # the split the published file was built with
DOCUMENTED_SHARE = 0.846   # "The global treatment ratio is 84.6%" (dataset card)
REL_LIFTS = (0.01, 0.02, 0.05, 0.10)


def load(path: str) -> pd.DataFrame:
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, engine="pyarrow")


def data_quality(df: pd.DataFrame) -> Dict:
    dup = df.duplicated()
    return {
        "rows": int(len(df)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(dup.sum()),
        "duplicate_share": float(dup.mean()),
        "duplicate_share_among_visitors": float(dup[df.visit == 1].mean()),
        "duplicate_share_among_non_visitors": float(dup[df.visit == 0].mean()),
        "duplicate_share_treated": float(dup[df.treatment == 1].mean()),
        "duplicate_share_control": float(dup[df.treatment == 0].mean()),
    }


def _relative(effect: Dict, p_control: float) -> Dict:
    """Relative lift of an adjusted estimate, scaled by the control rate (rate uncertainty ignored)."""
    out = dict(effect)
    out["rel_lift"] = effect["effect"] / p_control
    out["rel_lift_ci"] = [c / p_control for c in effect["ci"]]
    return out


def run(df: pd.DataFrame, ml: bool = True, n_folds: int = 3, seed: int = 42, alpha: float = 0.05,
        outcomes: Sequence[str] = OUTCOMES) -> Dict:
    timings: Dict[str, float] = {}
    start = time.time()

    t = df["treatment"].to_numpy().astype(np.int8)
    d = df["exposure"].to_numpy().astype(np.int8)
    X = df[FEATURES].to_numpy(dtype=np.float64)
    n = len(df)
    n_t, n_c = int(t.sum()), int(n - t.sum())
    share = n_t / n

    res: Dict = {"n": n, "n_treated": n_t, "n_control": n_c, "ml": ml, "n_folds": n_folds, "seed": seed}
    res["data_quality"] = data_quality(df)
    res["srm"] = {
        "vs_file_share_0.85": srm_test(n_t, n_c, FILE_SHARE),
        "vs_documented_share_0.846": srm_test(n_t, n_c, DOCUMENTED_SHARE),
    }
    rows = smd_table(X, t, FEATURES)
    res["balance"] = {"features": rows, "summary": balance_summary(rows)}
    # Balance within outcome strata. If the published file was sub-sampled on the
    # outcome, non-visitors (the treatment barely changes who is in this group)
    # should stay close to balanced while visitors do not. The visitor stratum also
    # differs by design, since treatment adds extra visitors with their own features.
    res["balance"]["by_visit"] = {}
    for v in (0, 1):
        m = df["visit"].to_numpy() == v
        strat = smd_table(X[m], t[m], FEATURES)
        res["balance"]["by_visit"][str(v)] = {"n": int(m.sum()), "features": strat, "summary": balance_summary(strat)}
    timings["design_checks"] = time.time() - start

    folds = make_folds(n, n_folds, seed) if ml else None
    e = None
    if ml:
        s = time.time()
        from sklearn.metrics import roc_auc_score

        e = cross_fit_proba(t, X, folds, seed=seed)
        res["balance"]["propensity_auc"] = float(roc_auc_score(t, e))
        res["balance"]["propensity_quantiles"] = {
            str(q): float(np.quantile(e, q)) for q in (0.0, 0.01, 0.5, 0.99, 1.0)
        }
        timings["propensity"] = time.time() - s

    res["effects"], res["noncompliance"] = {}, {}
    psi_d = None
    if ml:
        s = time.time()
        mu1_d = cross_fit_proba(d, X, folds, mask=t == 1, seed=seed)
        mu0_d = cross_fit_proba(d, X, folds, mask=t == 0, seed=seed)
        psi_d = aipw(d, t, mu1_d, mu0_d, e)["psi"]
        timings["exposure_models"] = time.time() - s

    for outcome in outcomes:
        s = time.time()
        y = df[outcome].to_numpy().astype(np.int8)
        x_t, x_c = int(y[t == 1].sum()), int(y[t == 0].sum())
        p_c = x_c / n_c
        unadj = proportion_effect(x_t, n_t, x_c, n_c, alpha=alpha)
        entry = {"unadjusted": unadj, "ancova": _relative(ancova(y, t, X, alpha=alpha), p_c)}
        if ml:
            g = cross_fit_proba(y, X, folds, seed=seed)
            entry["cupac"] = _relative(cupac(y, t, g, alpha=alpha), p_c)
            mu1 = cross_fit_proba(y, X, folds, mask=t == 1, seed=seed)
            mu0 = cross_fit_proba(y, X, folds, mask=t == 0, seed=seed)
            a = aipw(y, t, mu1, mu0, e, alpha=alpha)
            psi_y = a.pop("psi")
            entry["aipw"] = _relative(a, p_c)
        for key, est in entry.items():
            if key != "unadjusted":
                est["variance_ratio_vs_unadjusted"] = (est["se"] / unadj["se"]) ** 2
                est["shift_vs_unadjusted"] = est["effect"] - unadj["abs_effect"]
        res["effects"][outcome] = entry

        nc = {"wald": wald_late(counts_from_arrays(t, d, y), alpha=alpha)}
        if ml:
            nc["aipw"] = late_from_influence(psi_y, psi_d, alpha=alpha)
        res["noncompliance"][outcome] = nc

        res.setdefault("power", {})[outcome] = {
            "baseline_rate": p_c,
            "mde_at_current_n": mde(p_c, n, share, alpha=alpha),
            "sample_size_for_rel_lift": {str(r): sample_size(p_c, r, share, alpha=alpha) for r in REL_LIFTS},
        }
        timings[f"outcome_{outcome}"] = time.time() - s

    timings["total"] = time.time() - start
    res["timings_seconds"] = {k: round(v, 1) for k, v in timings.items()}
    return res
