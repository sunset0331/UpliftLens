"""Tests for continuous outcomes: mean effects, continuous cross-fitting and MDE."""

import math

import numpy as np
import pytest

from src.experiment.adjustment import aipw, cross_fit_predict, make_folds
from src.experiment.effects import mean_effect
from src.experiment.power import mde_continuous


def _spend(rng, n, buy_rate):
    """Zero-inflated, heavy-tailed spend: most users spend nothing."""
    buys = rng.random(n) < buy_rate
    return np.where(buys, rng.lognormal(4.3, 0.8, n), 0.0)


def test_mean_effect_hand_computed():
    a, b = np.array([0.0, 10.0, 20.0]), np.array([0.0, 0.0, 10.0])
    res = mean_effect(a, b)
    assert res["abs_effect"] == pytest.approx(10.0 - 10.0 / 3)
    assert res["rel_lift"] == pytest.approx(2.0)


def test_mean_effect_interval_coverage_on_skewed_spend():
    rng = np.random.default_rng(10)
    n, sims, hits_abs, hits_rel = 20_000, 600, 0, 0
    mean_c = 0.01 * math.exp(4.3 + 0.8 ** 2 / 2)
    mean_t = 0.015 * math.exp(4.3 + 0.8 ** 2 / 2)
    for _ in range(sims):
        r = mean_effect(_spend(rng, n, 0.015), _spend(rng, n, 0.01))
        hits_abs += r["ci"][0] <= mean_t - mean_c <= r["ci"][1]
        hits_rel += r["rel_lift_ci"][0] <= mean_t / mean_c - 1 <= r["rel_lift_ci"][1]
    assert 0.92 <= hits_abs / sims <= 0.98
    assert 0.92 <= hits_rel / sims <= 0.98


def test_cross_fit_regressor_and_aipw_on_a_continuous_outcome():
    rng = np.random.default_rng(11)
    n, tau = 30_000, 2.0
    X = rng.normal(size=(n, 2))
    t = (rng.random(n) < 1 / (1 + np.exp(-1.5 * X[:, 0]))).astype(int)
    y = tau * t + 5.0 * (X[:, 0] > 0) + rng.normal(size=n)
    folds = make_folds(n, 3, seed=0)
    e = cross_fit_predict(t, X, folds, kind="binary")
    mu1 = cross_fit_predict(y, X, folds, mask=t == 1, kind="continuous")
    mu0 = cross_fit_predict(y, X, folds, mask=t == 0, kind="continuous")
    res = aipw(y, t, mu1, mu0, e)
    naive = y[t == 1].mean() - y[t == 0].mean()
    assert naive - tau > 1.0
    assert abs(res["effect"] - tau) < 4 * res["se"]


def test_cross_fit_rejects_unknown_kind():
    with pytest.raises(ValueError):
        cross_fit_predict([0, 1], np.zeros((2, 1)), make_folds(2, 2), kind="count")


def test_mde_continuous_formula():
    res = mde_continuous(sd=10.0, mean_baseline=5.0, n_total=40_000, treated_share=0.5)
    expected = (1.959964 + 0.841621) * 10.0 * math.sqrt(1 / 20_000 + 1 / 20_000)
    assert res["abs_mde"] == pytest.approx(expected, rel=1e-5)
    assert res["rel_mde"] == pytest.approx(expected / 5.0, rel=1e-5)
