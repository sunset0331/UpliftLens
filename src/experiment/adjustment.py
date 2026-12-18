"""
Covariate-adjusted treatment-effect estimators.

Pre-treatment covariates X serve two purposes in an experiment:

1. Precision. When groups are balanced, adjusting for X removes outcome
   variance that X explains and narrows the interval (CUPED; Deng et al., 2013).
2. Bias correction. When groups are NOT balanced on X (a broken randomisation,
   or, as in the Criteo file, non-uniform sub-sampling), the unadjusted
   difference in means mixes the treatment effect with the X difference.
   Adjustment removes the part of that bias X can explain.

Estimators, all with heteroskedasticity-robust standard errors:

  ancova   OLS of Y on [1, T, X - mean(X)]; the coefficient on T. This is the
           regression form of CUPED that stays valid when T and X are correlated.
  cupac    the same with a single covariate g(X): a cross-fitted gradient-boosting
           prediction of Y from X (CUPAC; DoorDash, 2020). Captures non-linear signal.
  aipw     augmented inverse-propensity weighting (doubly robust). Combines
           cross-fitted outcome models mu_1(X), mu_0(X) and a propensity model e(X);
           consistent if either the outcome models or the propensity model is right.
           Its per-unit influence values psi are returned so ratios (e.g. LATE) can
           reuse them.

Cross-fitting: every unit's predictions come from models trained on the other
folds, so no model is evaluated on data it was fit to.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

Folds = List[Tuple[np.ndarray, np.ndarray]]


def _ci(est: float, se: float, alpha: float) -> List[float]:
    z = stats.norm.ppf(1 - alpha / 2)
    return [est - z * se, est + z * se]


def _p(est: float, se: float) -> float:
    return float(2 * stats.norm.sf(abs(est / se))) if se > 0 else float("nan")


# ── Regression adjustment ────────────────────────────────────────────────────

def ancova(y, t, X, alpha: float = 0.05, chunk: int = 1_000_000) -> Dict:
    """Coefficient on T from OLS of Y on [1, T, X_centred], HC1 robust standard error.

    Built from chunked cross-products, so memory stays O(chunk * k) for any n.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    x_mean = X.mean(axis=0)
    p = k + 2

    def design(lo: int, hi: int) -> np.ndarray:
        return np.column_stack([np.ones(hi - lo), t[lo:hi], X[lo:hi] - x_mean])

    ztz = np.zeros((p, p))
    zty = np.zeros(p)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        z = design(lo, hi)
        ztz += z.T @ z
        zty += z.T @ y[lo:hi]
    # Pseudo-inverse: covariates may be collinear (e.g. derived features). The treatment
    # coefficient is still identified because treatment is not a combination of covariates.
    bread = np.linalg.pinv(ztz)
    beta = bread @ zty

    meat = np.zeros((p, p))
    ss_res = 0.0
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        z = design(lo, hi)
        e = y[lo:hi] - z @ beta
        ss_res += float(e @ e)
        meat += (z * (e ** 2)[:, None]).T @ z
    rank = int(np.linalg.matrix_rank(ztz))
    cov = bread @ meat @ bread * n / (n - rank)
    se = float(math.sqrt(cov[1, 1]))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "effect": float(beta[1]),
        "se": se,
        "ci": _ci(float(beta[1]), se, alpha),
        "p_value": _p(float(beta[1]), se),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        "n_covariates": k,
        "design_rank": rank,
    }


# ── Cross-fitting helpers ────────────────────────────────────────────────────

def make_folds(n: int, n_folds: int = 3, seed: int = 42) -> Folds:
    rng = np.random.default_rng(seed)
    fold_id = rng.integers(0, n_folds, size=n)
    return [(np.flatnonzero(fold_id != f), np.flatnonzero(fold_id == f)) for f in range(n_folds)]


def _classifier(seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    # Large leaves and L2 shrinkage: outcomes are rare (0.3 % conversion), and the
    # control arm is small, so small leaves would give noisy predictions that inflate
    # the variance of the doubly robust estimate.
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=500, l2_regularization=1.0,
                                          early_stopping=False, random_state=seed)


def _regressor(seed: int):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=500, l2_regularization=1.0,
                                         early_stopping=False, random_state=seed)


def cross_fit_predict(y, X, folds: Folds, mask: Optional[np.ndarray] = None, seed: int = 42,
                      kind: str = "binary") -> np.ndarray:
    """Out-of-fold predictions of y from X for every unit.

    kind="binary" predicts P(y=1 | X) with a classifier; kind="continuous"
    predicts E[y | X] with a regressor. With `mask`, each fold's model is
    trained only on masked training units (e.g. treated units for mu_1) but
    still predicts for all held-out units. If the training outcome is constant,
    that constant is predicted.
    """
    if kind not in ("binary", "continuous"):
        raise ValueError("kind must be 'binary' or 'continuous'")
    y = np.asarray(y).astype(np.int8 if kind == "binary" else np.float64)
    X = np.asarray(X, dtype=np.float32)
    out = np.empty(len(y), dtype=float)
    for train, test in folds:
        if mask is not None:
            train = train[mask[train]]
        y_train = y[train]
        if y_train.min() == y_train.max():
            out[test] = float(y_train[0])
            continue
        if kind == "binary":
            model = _classifier(seed)
            model.fit(X[train], y_train)
            out[test] = model.predict_proba(X[test])[:, 1]
        else:
            model = _regressor(seed)
            model.fit(X[train], y_train)
            out[test] = model.predict(X[test])
    return out


def cross_fit_proba(y, X, folds: Folds, mask: Optional[np.ndarray] = None, seed: int = 42) -> np.ndarray:
    """Out-of-fold P(y=1 | X); see cross_fit_predict."""
    return cross_fit_predict(y, X, folds, mask=mask, seed=seed, kind="binary")


# ── CUPAC ────────────────────────────────────────────────────────────────────

def cupac(y, t, g, alpha: float = 0.05) -> Dict:
    """ANCOVA on a single machine-learned covariate g(X) (cross-fitted, treatment-blind)."""
    out = ancova(y, t, np.asarray(g, dtype=float)[:, None], alpha=alpha)
    out["method"] = "CUPAC"
    return out


# ── AIPW (doubly robust) ─────────────────────────────────────────────────────

def aipw(y, t, mu1, mu0, e, alpha: float = 0.05, clip: float = 0.01) -> Dict:
    """Doubly robust ATE from cross-fitted outcome predictions and propensities."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    e = np.clip(np.asarray(e, dtype=float), clip, 1 - clip)
    psi = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    est = float(psi.mean())
    se = float(psi.std(ddof=1) / math.sqrt(len(psi)))
    return {
        "effect": est,
        "se": se,
        "ci": _ci(est, se, alpha),
        "p_value": _p(est, se),
        "propensity_clip": clip,
        "share_clipped": float(((e <= clip) | (e >= 1 - clip)).mean()),
        "psi": psi,
    }
