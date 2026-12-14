"""Tests for the design checks: sample ratio mismatch and covariate balance."""

import numpy as np
import pytest

from src.experiment.balance import balance_summary, smd_table
from src.experiment.srm import srm_test


def test_srm_passes_on_the_designed_split():
    res = srm_test(850_000, 150_000, 0.85)
    assert res["p_value"] > 0.5
    assert not res["srm_detected"]


def test_srm_flags_a_small_deviation_at_scale():
    # 85.0000 % observed against a design of 84.6 % on ~14M units is far outside chance.
    res = srm_test(11_882_655, 2_096_937, 0.846)
    assert res["srm_detected"]
    assert res["p_value"] < 1e-100


def test_srm_rejects_invalid_share():
    with pytest.raises(ValueError):
        srm_test(10, 10, 1.0)


def test_smd_is_near_zero_for_random_assignment_and_detects_a_shift():
    rng = np.random.default_rng(0)
    n = 200_000
    t = rng.random(n) < 0.85
    x_balanced = rng.normal(size=n)
    x_shifted = rng.normal(size=n) + 0.1 * t
    rows = smd_table(np.column_stack([x_balanced, x_shifted]), t, ["balanced", "shifted"])
    assert abs(rows[0]["smd"]) < 0.02 and abs(rows[0]["z"]) < 4
    assert rows[1]["smd"] == pytest.approx(0.1, abs=0.01)
    summary = balance_summary(rows, practical_threshold=0.05)
    assert summary["worst_feature"] == "shifted"
    assert summary["n_systematic"] == 1
    assert summary["n_over_practical_threshold"] == 1
