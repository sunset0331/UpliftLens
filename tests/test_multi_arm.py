"""Tests for the multi-arm sample ratio test and the Holm correction."""

import numpy as np
import pytest

from src.experiment.multiple import holm
from src.experiment.srm import srm_test, srm_test_multi


def test_multi_arm_srm_matches_two_arm_version():
    two = srm_test(850_000, 150_000, 0.85)
    multi = srm_test_multi({"t": 850_000, "c": 150_000}, {"t": 0.85, "c": 0.15})
    assert multi["chi2"] == pytest.approx(two["chi2"])
    assert multi["p_value"] == pytest.approx(two["p_value"])


def test_multi_arm_srm_on_hillstrom_split_and_a_broken_split():
    ok = srm_test_multi({"m": 21307, "w": 21387, "c": 21306}, {"m": 1 / 3, "w": 1 / 3, "c": 1 / 3})
    assert ok["dof"] == 2 and not ok["srm_detected"]
    bad = srm_test_multi({"m": 22000, "w": 21000, "c": 21000}, {"m": 1 / 3, "w": 1 / 3, "c": 1 / 3})
    assert bad["srm_detected"]


def test_multi_arm_srm_validates_inputs():
    with pytest.raises(ValueError):
        srm_test_multi({"a": 1, "b": 1}, {"a": 0.5, "c": 0.5})
    with pytest.raises(ValueError):
        srm_test_multi({"a": 1, "b": 1}, {"a": 0.5, "b": 0.6})


def test_holm_textbook_example():
    # Classic example: p = 0.01, 0.04, 0.03, 0.005 with m = 4.
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adj["d"] == pytest.approx(0.02)   # 4 * 0.005
    assert adj["a"] == pytest.approx(0.03)   # 3 * 0.01
    assert adj["c"] == pytest.approx(0.06)   # 2 * 0.03
    assert adj["b"] == pytest.approx(0.06)   # max(0.06, 1 * 0.04): monotone


def test_holm_controls_family_wise_error_by_simulation():
    rng = np.random.default_rng(0)
    sims, m, false_any = 4000, 6, 0
    for _ in range(sims):
        p = rng.random(m)  # all nulls true
        adj = holm(dict(enumerate(p)))
        false_any += any(v < 0.05 for v in adj.values())
    assert false_any / sims <= 0.06
