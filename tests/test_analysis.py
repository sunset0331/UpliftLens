"""End-to-end test of the spec-driven analysis on a small synthetic experiment."""

import numpy as np
import pandas as pd
import pytest

from src.experiment.analysis import run
from src.experiment.datasets import ARM, DatasetSpec


def _frame(seed: int = 0, n: int = 30_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    arm = rng.choice(["A", "B", "ctrl"], size=n, p=[0.4, 0.4, 0.2])
    x1 = rng.normal(size=n)
    x2 = np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n))
    city = rng.choice(["x", "y", "z"], size=n)
    lift = np.select([arm == "A", arm == "B"], [0.05, 0.02], 0.0)
    visit = (rng.random(n) < 0.10 + lift + 0.03 * (x1 > 0)).astype(int)
    spend = np.where(visit == 1, rng.gamma(2.0, 20.0, n), 0.0)
    exposed = np.where(arm == "ctrl", 0, (rng.random(n) < 0.5).astype(int))
    return pd.DataFrame({ARM: arm, "x1": x1, "x2": x2, "city": city, "visit": visit, "spend": spend, "exposed": exposed})


SPEC = DatasetSpec(
    name="synthetic",
    title="Synthetic three-arm test",
    control="ctrl",
    arms=("A", "B"),
    design_shares={"A": 0.4, "B": 0.4, "ctrl": 0.2},
    outcomes={"visit": "binary", "spend": "continuous"},
    primary_outcome="visit",
    numeric_features=("x1", "x2"),
    categorical_features=("city",),
    exposure_col="exposed",
    loader=lambda p: None,
)


@pytest.fixture(scope="module")
def result():
    return run(_frame(), SPEC, ml=True, n_folds=2)


def test_structure(result):
    assert set(result["comparisons"]) == {"A", "B"}
    assert result["holm_family_size"] == 4
    assert not result["srm"]["design"]["srm_detected"]
    comp = result["comparisons"]["A"]
    assert set(comp["effects"]) == {"visit", "spend"}
    for est in ("unadjusted", "ancova", "cupac", "aipw"):
        assert "p_holm" in comp["effects"]["visit"][est]
    assert "wald" in comp["noncompliance"]["visit"]
    assert "wald" not in comp["noncompliance"]["spend"]  # Wald needs a binary outcome
    assert "sample_size_for_rel_lift" in comp["power"]["visit"]
    assert "sample_size_for_rel_lift" not in comp["power"]["spend"]
    assert "x2__missing" in [r["feature"] for r in comp["balance"]["features"]]


def test_effects_recover_the_designed_lifts(result):
    for arm, lift in (("A", 0.05), ("B", 0.02)):
        for est in ("unadjusted", "ancova", "aipw"):
            e = result["comparisons"][arm]["effects"]["visit"][est]
            eff = e.get("abs_effect", e.get("effect"))
            assert abs(eff - lift) < 4 * e["se"], (arm, est, eff)


def test_balance_is_clean_under_randomisation(result):
    for comp in result["comparisons"].values():
        assert comp["balance"]["summary"]["n_systematic"] == 0
        assert abs(comp["balance"]["propensity_auc"] - 0.5) < 0.03


def test_quick_mode_skips_ml_steps():
    res = run(_frame(1, 5000), SPEC, ml=False)
    effects = res["comparisons"]["A"]["effects"]["visit"]
    assert "aipw" not in effects and "cupac" not in effects
    assert "propensity_auc" not in res["comparisons"]["A"]["balance"]


SUSPECT_SPEC = DatasetSpec(
    name="synthetic_suspect",
    title="Synthetic test with a covariate shifted by earlier assignment",
    control="ctrl",
    arms=("A",),
    design_shares={"A": 0.8, "ctrl": 0.2},
    outcomes={"visit": "binary"},
    primary_outcome="visit",
    numeric_features=("x1", "history"),
    suspect_features=("history",),
    loader=lambda p: None,
)


def test_suspect_covariate_is_checked_but_not_used_for_adjustment():
    rng = np.random.default_rng(3)
    n = 40_000
    arm = rng.choice(["A", "ctrl"], size=n, p=[0.8, 0.2])
    x1 = rng.normal(size=n)
    history = rng.normal(size=n) + 0.3 * (arm == "A")  # shifted by earlier assignment
    visit = (rng.random(n) < 0.10 + 0.04 * (arm == "A") + 0.05 * (x1 > 0)).astype(int)
    df = pd.DataFrame({ARM: arm, "x1": x1, "history": history, "visit": visit})
    res = run(df, SUSPECT_SPEC, ml=False)
    assert res["suspect_features"] == ["history"]
    assert res["n_adjustment_features"] == res["n_features"] - 1
    comp = res["comparisons"]["A"]
    worst = comp["balance"]["summary"]["worst_feature"]
    assert worst == "history"  # the balance check still sees it
    eff = comp["effects"]["visit"]
    assert abs(eff["ancova"]["effect"] - 0.04) < 4 * eff["ancova"]["se"]
    assert "sensitivity_ancova_all_covariates" in eff
    assert "p_holm" not in eff["sensitivity_ancova_all_covariates"]
