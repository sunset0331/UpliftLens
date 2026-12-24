"""Uplift metrics: agreement with scikit-uplift, hand-checked cases and the bootstrap."""

import numpy as np
import pytest

from src.uplift import metrics as m

sklift = pytest.importorskip("sklift.metrics")


def _data(n=3000, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.2 + 0.1 * t * (x > 0)).astype(int)  # treatment helps only when x > 0
    score = np.round(x, 1) if ties else x
    return y, t, score


@pytest.mark.parametrize("ties", [False, True])
def test_scores_match_scikit_uplift(ties):
    y, t, s = _data(ties=ties)
    assert m.auuc(y, t, s) == pytest.approx(sklift.uplift_auc_score(y, s, t), abs=1e-12)
    assert m.qini(y, t, s) == pytest.approx(sklift.qini_auc_score(y, s, t), abs=1e-12)
    r = m.rank(y, t, s)
    for k in (0.1, 0.3, 0.5):
        assert m.uplift_at_k(r, k) == pytest.approx(sklift.uplift_at_k(y, s, t, strategy="overall", k=k), abs=1e-12)


def test_curves_match_scikit_uplift():
    y, t, s = _data(ties=True)
    for ours, theirs in ((m.uplift_curve, sklift.uplift_curve), (m.qini_curve, sklift.qini_curve)):
        x1, v1 = ours(m.rank(y, t, s))
        x2, v2 = theirs(y, s, t)
        np.testing.assert_allclose(x1, x2)
        np.testing.assert_allclose(v1, v2, atol=1e-9)


def test_a_ranking_on_the_true_effect_beats_its_reverse():
    y, t, s = _data(n=20000)
    assert m.qini(y, t, s) > 0.05 > -0.05 > m.qini(y, t, -s)
    assert m.uplift_at_k(m.rank(y, t, s), 0.3) > 0.05


def test_constant_score_is_random_targeting():
    y, t, _ = _data()
    assert m.qini(y, t, np.zeros(len(y))) == pytest.approx(0.0, abs=1e-12)
    assert m.auuc(y, t, np.zeros(len(y))) == pytest.approx(0.0, abs=1e-12)


def test_unit_weights_change_nothing():
    y, t, s = _data(ties=True)
    w = np.ones(len(y))
    assert m.qini(y, t, s, w) == pytest.approx(m.qini(y, t, s))
    assert m.uplift_at_k(m.rank(y, t, s), 0.2, w) == pytest.approx(m.uplift_at_k(m.rank(y, t, s), 0.2), abs=1e-3)


def test_deciles_partition_the_users_and_find_the_effect():
    y, t, s = _data(n=20000)
    rows = m.deciles(m.rank(y, t, s))
    assert sum(r["n"] for r in rows) == len(y) and len(rows) == 10
    assert np.mean([r["uplift"] for r in rows[:5]]) > 0.07 > 0.03 > abs(np.mean([r["uplift"] for r in rows[5:]]))


def test_bootstrap_brackets_the_estimate_and_compares_models():
    y, t, s = _data(n=5000)
    noise = np.random.default_rng(1).normal(size=len(y))
    ci = m.bootstrap(y, t, {"good": s, "noise": noise}, n=200, against="noise")
    lo, hi = ci["good"]["qini"]
    assert lo < m.qini(y, t, s) < hi
    assert ci["good"]["qini_minus_noise"][0] > 0  # clearly better than a random score
    assert "qini_minus_noise" not in ci["noise"]
