"""
End-to-end analysis of a randomised experiment, driven by a DatasetSpec.

For every treated arm compared with control, in this order (results go into one
dictionary):

1. Data quality    rows, missing values, duplicate rows (overall and among
                   positive outcomes)
2. Design checks   sample ratio of all arms against the designed split (and the
                   documented split if the dataset card states a different one);
                   covariate balance per comparison (SMD per feature, balance
                   within the primary outcome's strata, and the cross-fitted
                   propensity model's ROC AUC, which is 0.5 under randomisation)
3. Effects         every outcome: unadjusted (difference in proportions or in
                   means, with relative lift); regression adjustment (ANCOVA);
                   CUPAC; doubly robust AIPW. Holm-adjusted p-values across all
                   (arm, outcome) comparisons, per estimator.
4. Non-compliance  if the dataset records exposure: effect of assignment (ITT)
                   vs effect of exposure (LATE, Wald and AIPW-based)
5. Power           minimum detectable effect at this sample size, and (binary
                   outcomes) the sample size a follow-up test would need

The machine-learning steps (propensity, CUPAC, AIPW) are cross-fitted and can be
switched off with ml=False.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.experiment.adjustment import aipw, ancova, cross_fit_predict, cupac, make_folds
from src.experiment.balance import balance_summary, smd_table
from src.experiment.datasets import ARM, DatasetSpec, feature_matrix
from src.experiment.effects import mean_effect, proportion_effect
from src.experiment.multiple import holm
from src.experiment.noncompliance import counts_from_arrays, late_from_influence, wald_late
from src.experiment.power import mde, mde_continuous, sample_size
from src.experiment.srm import srm_test_multi

REL_LIFTS = (0.01, 0.02, 0.05, 0.10)
ESTIMATORS = ("unadjusted", "ancova", "cupac", "aipw")


def load(spec: DatasetSpec, path) -> pd.DataFrame:
    return spec.loader(Path(path))


def data_quality(df: pd.DataFrame, spec: DatasetSpec) -> Dict:
    dup = df.duplicated()
    out = {
        "rows": int(len(df)),
        "columns": int(df.shape[1] - 1),
        "missing_cells": int(df.drop(columns=[ARM]).isna().sum().sum()),
        "columns_with_missing": int(df.drop(columns=[ARM]).isna().any().sum()),
        "duplicate_rows": int(dup.sum()),
        "duplicate_share": float(dup.mean()),
    }
    if spec.outcomes[spec.primary_outcome] == "binary":
        pos = df[spec.primary_outcome].to_numpy() == 1
        out["duplicate_share_among_positive_primary"] = float(dup[pos].mean()) if pos.any() else None
        out["duplicate_share_among_negative_primary"] = float(dup[~pos].mean()) if (~pos).any() else None
    return out


def _relative(effect: Dict, base: float) -> Dict:
    """Relative lift of an adjusted estimate, scaled by the control mean (its uncertainty ignored)."""
    out = dict(effect)
    out["rel_lift"] = effect["effect"] / base if base else None
    out["rel_lift_ci"] = [c / base for c in effect["ci"]] if base else None
    return out


def _balance(X: np.ndarray, t: np.ndarray, names, keep_rows: bool = True) -> Dict:
    rows = smd_table(X, t, names)
    return {"summary": balance_summary(rows), "features": rows if keep_rows else None}


def run(df: pd.DataFrame, spec: DatasetSpec, ml: bool = True, n_folds: int = 3, seed: int = 42,
        alpha: float = 0.05) -> Dict:
    start = time.time()
    timings: Dict[str, float] = {}

    # Balance is checked on every covariate; adjustment uses the adjustment set, which
    # leaves out covariates the spec marks as possibly affected by earlier assignment.
    X_all, names = feature_matrix(df, spec)
    if spec.suspect_features:
        X_adj_all, adj_names = feature_matrix(df, spec, exclude_suspect=True)
    else:
        X_adj_all, adj_names = X_all, names
    arm = df[ARM].to_numpy()
    counts = {a: int((arm == a).sum()) for a in spec.design_shares}

    res: Dict = {
        "dataset": spec.name,
        "title": spec.title,
        "source": spec.source,
        "notes": list(spec.notes),
        "n": int(len(df)),
        "arm_counts": counts,
        "n_features": len(names),
        "n_adjustment_features": len(adj_names),
        "suspect_features": list(spec.suspect_features),
        "ml": ml,
        "n_folds": n_folds,
        "seed": seed,
        "alpha": alpha,
    }
    res["data_quality"] = data_quality(df, spec)
    res["srm"] = {"design": srm_test_multi(counts, spec.design_shares, alpha=0.001)}
    if spec.documented_shares:
        res["srm"]["documented"] = srm_test_multi(counts, spec.documented_shares, alpha=0.001)
    timings["checks"] = time.time() - start

    comparisons: Dict[str, Dict] = {}
    p_values: Dict[str, Dict] = defaultdict(dict)

    for a in spec.arms:
        s = time.time()
        m = (arm == a) | (arm == spec.control)
        X = X_all if m.all() else X_all[m]
        XA = X_adj_all if m.all() else X_adj_all[m]
        t = (arm[m] == a).astype(np.int8)
        n_t, n_c = int(t.sum()), int(len(t) - t.sum())
        share = n_t / len(t)
        comp: Dict = {"arm": a, "control": spec.control, "n_treated": n_t, "n_control": n_c}

        comp["balance"] = _balance(X, t, names)
        if spec.outcomes[spec.primary_outcome] == "binary":
            y_primary = df[spec.primary_outcome].to_numpy()[m]
            comp["balance"]["by_primary_outcome"] = {
                str(v): {"n": int((y_primary == v).sum()),
                         **_balance(X[y_primary == v], t[y_primary == v], names, keep_rows=False)}
                for v in (0, 1)
            }

        folds = make_folds(len(t), n_folds, seed) if ml else None
        e = psi_d = None
        if ml:
            from sklearn.metrics import roc_auc_score

            if spec.suspect_features:
                e_all = cross_fit_predict(t, X, folds, seed=seed, kind="binary")
                comp["balance"]["propensity_auc_all_covariates"] = float(roc_auc_score(t, e_all))
            e = cross_fit_predict(t, XA, folds, seed=seed, kind="binary")
            comp["balance"]["propensity_auc"] = float(roc_auc_score(t, e))
            if spec.exposure_col:
                d = df[spec.exposure_col].to_numpy()[m].astype(np.int8)
                mu1_d = cross_fit_predict(d, XA, folds, mask=t == 1, seed=seed, kind="binary")
                mu0_d = cross_fit_predict(d, XA, folds, mask=t == 0, seed=seed, kind="binary")
                psi_d = aipw(d, t, mu1_d, mu0_d, e)["psi"]

        comp["effects"], comp["noncompliance"], comp["power"] = {}, {}, {}
        for outcome, kind in spec.outcomes.items():
            y = df[outcome].to_numpy()[m]
            if kind == "binary":
                y = y.astype(np.int8)
                x_t, x_c = int(y[t == 1].sum()), int(y[t == 0].sum())
                unadj = proportion_effect(x_t, n_t, x_c, n_c, alpha=alpha)
                base = unadj["rate_control"]
            else:
                y = y.astype(np.float64)
                unadj = mean_effect(y[t == 1], y[t == 0], alpha=alpha)
                base = unadj["mean_control"]
            entry = {"kind": kind, "unadjusted": unadj, "ancova": _relative(ancova(y, t, XA, alpha=alpha), base)}
            if spec.suspect_features:
                sens = _relative(ancova(y, t, X, alpha=alpha), base)
                sens["covariates"] = "all, including suspect features"
                entry["sensitivity_ancova_all_covariates"] = sens
            psi_y = None
            if ml:
                g = cross_fit_predict(y, XA, folds, seed=seed, kind=kind)
                entry["cupac"] = _relative(cupac(y, t, g, alpha=alpha), base)
                mu1 = cross_fit_predict(y, XA, folds, mask=t == 1, seed=seed, kind=kind)
                mu0 = cross_fit_predict(y, XA, folds, mask=t == 0, seed=seed, kind=kind)
                est = aipw(y, t, mu1, mu0, e, alpha=alpha)
                psi_y = est.pop("psi")
                entry["aipw"] = _relative(est, base)
            for key, est in entry.items():
                if key == "kind" or key == "unadjusted":
                    continue
                est["variance_ratio_vs_unadjusted"] = (est["se"] / unadj["se"]) ** 2
                est["shift_vs_unadjusted"] = est["effect"] - unadj["abs_effect"]
            for key in ESTIMATORS:  # the sensitivity estimate is a robustness check, not in the Holm family
                if key in entry:
                    p_values[key][(a, outcome)] = entry[key]["p_value"]
            comp["effects"][outcome] = entry

            if spec.exposure_col:
                d = df[spec.exposure_col].to_numpy()[m]
                nc = {}
                if kind == "binary":
                    nc["wald"] = wald_late(counts_from_arrays(t, d, y), alpha=alpha)
                if ml and psi_y is not None:
                    nc["aipw"] = late_from_influence(psi_y, psi_d, alpha=alpha)
                comp["noncompliance"][outcome] = nc

            if kind == "binary":
                comp["power"][outcome] = {
                    "baseline": base,
                    "mde_at_current_n": mde(base, len(t), share, alpha=alpha),
                    "sample_size_for_rel_lift": {str(r): sample_size(base, r, share, alpha=alpha) for r in REL_LIFTS},
                }
            else:
                comp["power"][outcome] = {
                    "baseline": base,
                    "mde_at_current_n": mde_continuous(float(y[t == 0].std(ddof=1)), base, len(t), share, alpha=alpha),
                }
        comparisons[a] = comp
        timings[f"arm:{a}"] = time.time() - s

    for est_name, pv in p_values.items():
        adjusted = holm(pv)
        for (a, outcome), p_adj in adjusted.items():
            comparisons[a]["effects"][outcome][est_name]["p_holm"] = p_adj

    res["comparisons"] = comparisons
    res["holm_family_size"] = len(spec.arms) * len(spec.outcomes)
    timings["total"] = time.time() - start
    res["timings_seconds"] = {k: round(v, 1) for k, v in timings.items()}
    return res
