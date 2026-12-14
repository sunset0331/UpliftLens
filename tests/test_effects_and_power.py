"""Tests for the treatment-effect intervals and the power calculations."""

import math

import numpy as np
import pytest

from src.experiment.effects import mean_difference, proportion_effect
from src.experiment.power import achieved_power, mde, sample_size


def test_proportion_effect_hand_computed():
    res = proportion_effect(60, 1000, 50, 1000)
    assert res["abs_effect"] == pytest.approx(0.01)
    assert res["se"] == pytest.approx(math.sqrt(0.06 * 0.94 / 1000 + 0.05 * 0.95 / 1000))
    assert res["rel_lift"] == pytest.approx(0.2)
    lo, hi = res["rel_lift_ci"]
    assert lo < 0.2 < hi


def test_interval_coverage_is_close_to_nominal():
    rng = np.random.default_rng(1)
    p_c, p_t, n = 0.05, 0.06, 4000
    true_abs, true_rel = p_t - p_c, p_t / p_c - 1
    sims = 2000
    x_t = rng.binomial(n, p_t, size=sims)
    x_c = rng.binomial(n, p_c, size=sims)
    abs_hits = rel_hits = 0
    for a, b in zip(x_t, x_c):
        r = proportion_effect(int(a), n, int(b), n)
        abs_hits += r["ci"][0] <= true_abs <= r["ci"][1]
        rel_hits += r["rel_lift_ci"][0] <= true_rel <= r["rel_lift_ci"][1]
    # 95 % nominal; with 2000 simulations the Monte Carlo SE is ~0.5 %.
    assert 0.93 <= abs_hits / sims <= 0.97
    assert 0.93 <= rel_hits / sims <= 0.97


def test_mean_difference_matches_welch():
    rng = np.random.default_rng(2)
    a, b = rng.normal(1.0, 2.0, 5000), rng.normal(0.8, 1.0, 3000)
    res = mean_difference(a, b)
    assert res["effect"] == pytest.approx(a.mean() - b.mean())
    assert res["se"] == pytest.approx(math.sqrt(a.var(ddof=1) / 5000 + b.var(ddof=1) / 3000))


def test_sample_size_textbook_value():
    # 10 % -> 12 % (20 % relative), 50/50 split, alpha 0.05, power 0.8, baseline variance:
    # N = (1.95996 + 0.84162)^2 * 0.09 * 4 / 0.02^2 = 7063.99 -> 7064.
    res = sample_size(0.10, 0.20, 0.5)
    assert res["n_total"] == 7064
    assert res["n_treated"] == res["n_control"] == 3532


def test_power_functions_are_consistent():
    plan = sample_size(0.0382, 0.05, 0.85)
    back = mde(0.0382, plan["n_total"], 0.85)
    assert back["rel_mde"] == pytest.approx(0.05, rel=0.01)
    assert achieved_power(0.0382, plan["abs_mde"], plan["n_total"], 0.85) == pytest.approx(0.80, abs=0.01)
