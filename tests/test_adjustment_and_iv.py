"""Tests for the covariate-adjusted estimators and the non-compliance (IV) estimates.

Each test builds data with a known true effect.
"""

import numpy as np
import pytest

from src.experiment.adjustment import aipw, ancova, cross_fit_proba, cupac, make_folds
from src.experiment.effects import mean_difference
from src.experiment.noncompliance import counts_from_arrays, late_from_influence, wald_late


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def test_ancova_is_unbiased_and_more_precise_under_randomisation():
    rng = np.random.default_rng(3)
    n, tau = 60_000, 0.2
    X = rng.normal(size=(n, 3))
    t = (rng.random(n) < 0.85).astype(float)
    y = 0.5 + tau * t + X @ np.array([1.0, 0.5, 0.0]) + rng.normal(size=n)
    adj = ancova(y, t, X)
    raw = mean_difference(y[t == 1], y[t == 0])
    assert abs(adj["effect"] - tau) < 4 * adj["se"]
    assert adj["se"] < 0.8 * raw["se"]  # X explains ~55 % of the variance


def test_ancova_removes_bias_from_covariate_imbalance():
    rng = np.random.default_rng(4)
    n, tau = 60_000, 0.2
    x = rng.normal(size=n)
    t = (rng.random(n) < _sigmoid(1.5 + x)).astype(float)  # treated units have higher x
    y = tau * t + 2.0 * x + rng.normal(size=n)
    raw = mean_difference(y[t == 1], y[t == 0])
    adj = ancova(y, t, x)
    assert raw["effect"] - tau > 10 * raw["se"]  # naive difference is badly biased
    assert abs(adj["effect"] - tau) < 4 * adj["se"]


def test_make_folds_partition():
    folds = make_folds(1000, 3, seed=0)
    test_ids = np.concatenate([te for _, te in folds])
    assert sorted(test_ids.tolist()) == list(range(1000))
    for tr, te in folds:
        assert not set(tr) & set(te)


def test_cross_fit_single_class_predicts_constant():
    X = np.random.default_rng(5).normal(size=(300, 2))
    y = np.zeros(300, dtype=int)
    preds = cross_fit_proba(y, X, make_folds(300, 3, seed=0))
    assert np.all(preds == 0.0)


def test_aipw_recovers_effect_under_nonlinear_confounding():
    rng = np.random.default_rng(6)
    n, tau = 40_000, 0.10
    X = rng.normal(size=(n, 2))
    e_true = _sigmoid(2.0 * X[:, 0])
    t = (rng.random(n) < e_true).astype(int)
    p = 0.05 + tau * t + 0.2 * (X[:, 0] > 0.5)
    y = (rng.random(n) < p).astype(int)
    folds = make_folds(n, 3, seed=0)
    e = cross_fit_proba(t, X, folds)
    mu1 = cross_fit_proba(y, X, folds, mask=t == 1)
    mu0 = cross_fit_proba(y, X, folds, mask=t == 0)
    res = aipw(y, t, mu1, mu0, e)
    raw = mean_difference(y[t == 1], y[t == 0])
    assert raw["effect"] - tau > 10 * raw["se"]
    assert abs(res["effect"] - tau) < 4 * res["se"]
    g = cross_fit_proba(y, X, folds)
    assert abs(cupac(y, t, g)["effect"] - tau) < abs(raw["effect"] - tau)


def _compliance_data(seed: int, n: int = 300_000):
    rng = np.random.default_rng(seed)
    z = (rng.random(n) < 0.85).astype(int)
    complier = rng.random(n) < 0.3
    d = z * complier
    base = np.where(complier, 0.05, 0.02)  # compliers differ from never-takers
    y = (rng.random(n) < base + 0.2 * d).astype(int)
    return z, d, y


def test_wald_recovers_late_while_naive_comparison_is_biased():
    z, d, y = _compliance_data(7)
    res = wald_late(counts_from_arrays(z, d, y))
    assert res["one_sided"]
    assert res["compliance_rate"] == pytest.approx(0.3, abs=0.01)
    assert abs(res["late"] - 0.2) < 4 * res["late_se"]
    # Exposed users are compliers (5 % baseline + 20 pts); unexposed treated users are
    # never-takers (2 % baseline). The naive gap is therefore 0.25 - 0.02 = 0.23, not 0.20.
    assert res["naive_exposed_vs_unexposed"] == pytest.approx(0.23, abs=0.006)


def test_influence_late_matches_wald_without_covariates():
    z, d, y = _compliance_data(8)
    p = z.mean()
    psi_y = z * y / p - (1 - z) * y / (1 - p)
    psi_d = z * d / p - (1 - z) * d / (1 - p)
    infl = late_from_influence(psi_y, psi_d)
    wald = wald_late(counts_from_arrays(z, d, y))
    assert infl["late"] == pytest.approx(wald["late"], rel=1e-9)
    assert infl["late_se"] == pytest.approx(wald["late_se"], rel=0.05)


def test_counts_from_arrays():
    c = counts_from_arrays([1, 1, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 1, 0, 0])
    assert c[1][1][1] == 1 and c[1][1][0] == 1 and c[1][0][0] == 1
    assert c[0][0][1] == 1 and c[0][0][0] == 1


def test_ancova_handles_collinear_covariates():
    rng = np.random.default_rng(12)
    n, tau = 20_000, 0.3
    x = rng.normal(size=n)
    t = (rng.random(n) < 0.75).astype(float)
    y = tau * t + x + rng.normal(size=n)
    base = ancova(y, t, x[:, None])
    collinear = ancova(y, t, np.column_stack([x, x, 2 * x]))  # rank-deficient design
    assert collinear["effect"] == pytest.approx(base["effect"], rel=1e-8)
    assert collinear["se"] == pytest.approx(base["se"], rel=1e-3)
    assert collinear["design_rank"] == 3  # intercept, treatment, one covariate direction
