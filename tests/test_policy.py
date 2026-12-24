"""Part C policy maths on hand-made tenths with answers worked out by hand."""

import pytest

from src.uplift import policy as P


def tenth(n=100, uplift=0.05, predicted=0.05, se=0.01, treated=50):
    return {"n": n, "uplift": uplift, "mean_score": predicted, "se": se, "treated": treated}


def test_net_value_is_extra_visits_minus_contact_costs():
    tenths = [tenth(uplift=0.10, se=0.02), tenth(uplift=0.02, se=0.03)]
    value, se = P.net_value(tenths, [True, False], cost=0.05)
    assert value == pytest.approx((0.10 - 0.05) * 100)   # 5 extra visits net of costs
    assert se == pytest.approx(100 * 0.02)               # only the contacted tenth adds uncertainty


def test_choice_uses_the_prediction_not_the_outcome():
    # Observed uplift is high, but the model predicted low: the rule must not peek.
    assert P.choose_tenths([tenth(uplift=0.30, predicted=0.01)], cost=0.05) == [False]
    assert P.choose_tenths([tenth(uplift=0.00, predicted=0.09)], cost=0.05) == [True]


def test_unbalanced_tenths_are_left_out():
    tenths = [tenth(n=10_000, treated=5_000), tenth(n=10_000, treated=9_000)]  # 50 % vs 90 % treated
    assert P.balanced(tenths, treated_share=0.5) == [True, False]


def _results(tenths):
    models = {name: {"deciles": tenths} for name in P.UPLIFT_LEARNERS}
    return {"test_effect": {"effect": 0.05}, "treated_share_test": 0.5, "models": models}


def test_yardstick_is_the_better_of_everyone_and_nobody():
    # Two tenths: one the campaign moves a lot (and the model knows), one not at all.
    tenths = [tenth(uplift=0.10, predicted=0.10), tenth(uplift=0.00, predicted=0.00)]
    res = P.evaluate(_results(tenths), costs=[0.01, 0.20])
    cheap, dear = res["models"]["x_learner"]["rows"]
    # Cheap contacts: everyone is the better blanket; skipping the dead tenth saves 100 x 0.01.
    assert cheap["best_blanket"] == "everyone" and cheap["share_contacted"] == 0.5
    assert cheap["gain_vs_best_blanket"] == pytest.approx(1000 * (100 * 0.01) / 200)
    # Dear contacts: nobody is the better blanket, and the model contacts nobody either.
    assert dear["best_blanket"] == "nobody" and dear["share_contacted"] == 0
    assert dear["gain_vs_best_blanket"] == 0