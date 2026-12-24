"""
Fit every learner on the training users and judge its ranking on the test users.

For each model: AUUC, Qini and uplift in the top 10 / 20 / 30 %, with Poisson-bootstrap
95 % intervals and the interval of its difference from the response model; observed
uplift in each tenth of its ranking; and, for the best uplift model, how the users it
ranks highest differ from those it ranks lowest ("for whom").

With `ipw`, a propensity model fitted on the training users weights the test users so
that treated and control look alike before treatment; the weighted numbers are a
sensitivity check for experiments whose arms differ (Part A: Lenta, Criteo).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from src.uplift import learners as L
from src.uplift import metrics as M
from src.uplift.data import UpliftData

KS = (0.1, 0.2, 0.3)


def _rate_ci(y, t) -> Dict:
    """Average effect on the test users (treated rate − control rate) with a normal 95 % interval."""
    pt, pc = y[t == 1].mean(), y[t == 0].mean()
    se = np.sqrt(pt * (1 - pt) / (t == 1).sum() + pc * (1 - pc) / (t == 0).sum())
    return {"treated_rate": float(pt), "control_rate": float(pc), "effect": float(pt - pc),
            "ci": [float(pt - pc - 1.96 * se), float(pt - pc + 1.96 * se)]}


def curve_points(y, t, score, n_points: int = 200) -> Dict[str, list]:
    """The Qini curve at about n_points evenly spaced cut-offs (for charts)."""
    x, q = M.qini_curve(M.rank(y, t, score))
    keep = np.unique(np.r_[0, np.searchsorted(x, np.linspace(0, x[-1], n_points)), len(x) - 1].clip(0, len(x) - 1))
    return {"x": x[keep].tolist(), "y": q[keep].tolist()}


def profile(X: np.ndarray, names: List[str], score: np.ndarray, top: int = 10) -> List[Dict]:
    """Features that differ most between the top and bottom tenth of a ranking (standardised difference)."""
    order = np.argsort(score, kind="mergesort")[::-1]
    k = max(len(score) // 10, 1)
    hi, lo = X[order[:k]], X[order[-k:]]
    sd = X.std(axis=0)
    rows = []
    for j, name in enumerate(names):
        if sd[j] == 0:
            continue
        rows.append({"feature": name, "top_10pct_mean": float(hi[:, j].mean()), "bottom_10pct_mean": float(lo[:, j].mean()),
                     "all_mean": float(X[:, j].mean()), "std_diff": float((hi[:, j].mean() - lo[:, j].mean()) / sd[j])})
    return sorted(rows, key=lambda r: -abs(r["std_diff"]))[:top]


def ipw_weights(data: UpliftData, train: np.ndarray, test: np.ndarray, seed: int) -> Dict:
    from sklearn.metrics import roc_auc_score

    model = L.classifier(len(train), seed).fit(data.X[train], data.t[train])
    e = np.clip(model.predict_proba(data.X[test])[:, 1], 0.01, 0.99)
    t = data.t[test]
    return {"weights": t / e + (1 - t) / (1 - e), "auc": float(roc_auc_score(t, e))}


def run(data: UpliftData, train: np.ndarray, test: np.ndarray, learners: Optional[List[str]] = None,
        seed: int = 0, n_boot: int = 500, ipw: bool = False) -> Dict:
    X_tr, t_tr, y_tr = data.X[train], data.t[train].astype(int), data.y[train].astype(int)
    X_te, t_te, y_te = data.X[test], data.t[test].astype(int), data.y[test].astype(int)

    scores, fit_seconds = {}, {}
    for name in learners or list(L.LEARNERS):
        start = time.time()
        model = L.LEARNERS[name](seed=seed).fit(X_tr, t_tr, y_tr)
        scores[name] = model.predict(X_te)
        fit_seconds[name] = round(time.time() - start, 1)

    out: Dict = {
        "dataset": data.name, "arm": data.arm, "outcome": data.outcome,
        "n_train": int(len(train)), "n_test": int(len(test)), "n_features": int(data.X.shape[1]),
        "treated_share_test": float(t_te.mean()), "test_effect": _rate_ci(y_te, t_te),
        "fit_seconds": fit_seconds, "bootstrap_draws": n_boot,
        "models": {name: M.summary(y_te, t_te, s, KS) for name, s in scores.items()},
    }
    ci = M.bootstrap(y_te, t_te, scores, n=n_boot, seed=seed, ks=KS, against="response" if "response" in scores else None)
    for name in scores:
        out["models"][name]["ci"] = ci[name]
        out["models"][name]["deciles"] = M.deciles(M.rank(y_te, t_te, scores[name]))
    out["curves"] = {name: curve_points(y_te, t_te, s) for name, s in scores.items()}

    uplift_models = [n for n in scores if n != "response"]
    best = max(uplift_models, key=lambda n: out["models"][n]["qini"]) if uplift_models else None
    out["best_uplift_model"] = best
    if best:
        out["profile"] = {"model": best, "rows": profile(X_te, data.features, scores[best])}

    if data.true_uplift is not None:
        from scipy.stats import spearmanr

        truth = data.true_uplift[test]
        out["truth"] = {"qini": M.qini(y_te, t_te, truth),
                        "spearman": {n: float(spearmanr(s, truth)[0]) for n, s in scores.items()}}

    if ipw:
        w = ipw_weights(data, train, test, seed)
        weighted = {name: M.summary(y_te, t_te, s, KS, w=w["weights"]) for name, s in scores.items()}
        wci = M.bootstrap(y_te, t_te, scores, n=max(n_boot // 2, 50), seed=seed + 1, ks=KS, base_w=w["weights"],
                          against="response" if "response" in scores else None)
        for name in scores:
            weighted[name]["ci"] = wci[name]
        out["ipw"] = {"propensity_auc": w["auc"], "models": weighted}
    return out
