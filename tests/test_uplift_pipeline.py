"""Uplift data preparation, the held-out evaluation and its report."""

import numpy as np
import pandas as pd
import pytest

from src.experiment.datasets import ARM, HILLSTROM, LENTA
from src.uplift import data as D
from src.uplift import evaluate, report
from src.uplift.simulate import simulate


def _hillstrom(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"recency": rng.integers(1, 13, n), "history": rng.gamma(2, 100, n),
                       "mens": rng.integers(0, 2, n), "womens": rng.integers(0, 2, n), "newbie": rng.integers(0, 2, n),
                       "zip_code": rng.choice(["Urban", "Surburban", "Rural"], n),
                       "channel": rng.choice(["Web", "Phone", "Multichannel"], n),
                       "visit": rng.integers(0, 2, n), "conversion": 0, "spend": 0.0})
    df[ARM] = rng.choice(["Mens E-Mail", "Womens E-Mail", "No E-Mail"], n)
    return df


def test_one_arm_against_control_with_a_binary_outcome():
    df = _hillstrom()
    data = D.from_spec(df, HILLSTROM, arm="Womens E-Mail")
    assert len(data.y) == df[ARM].isin(["Womens E-Mail", "No E-Mail"]).sum()
    assert data.t.sum() == (df[ARM] == "Womens E-Mail").sum()
    assert "channel=Web" in data.features or "channel=Phone" in data.features
    with pytest.raises(ValueError):
        D.from_spec(df, HILLSTROM, outcome="spend")
    with pytest.raises(ValueError):
        D.from_spec(df, HILLSTROM, arm="No E-Mail")


def test_suspect_features_are_left_out():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"response_sms": rng.random(200), "response_viber": rng.random(200), "age": rng.random(200),
                       "gender": rng.choice(["M", "F"], 200), "response_att": rng.integers(0, 2, 200)})
    df[ARM] = rng.choice(["test", "control"], 200)
    names = D.from_spec(df, LENTA).features
    assert "age" in names and not {"response_sms", "response_viber"} & set(names)


def test_split_is_disjoint_complete_and_keeps_the_proportions():
    data = D.from_simulation(simulate(n=5000, seed=3))
    train, test = D.split(data, test_size=0.3, seed=7)
    assert len(np.intersect1d(train, test)) == 0 and len(train) + len(test) == 5000
    assert abs(len(test) / 5000 - 0.3) < 0.001
    for k in range(4):
        cell = 2 * data.t + data.y == k
        assert abs(cell[test].mean() - cell[train].mean()) < 0.005


@pytest.fixture(scope="module")
def result():
    data = D.from_simulation(simulate(n=8000, seed=4))
    train, test = D.split(data, seed=7)
    return evaluate.run(data, train, test, seed=0, n_boot=30, ipw=True)


def test_evaluation_reports_every_model_with_intervals(result):
    assert set(result["models"]) == {"response", "s_learner", "t_learner", "x_learner", "dr_learner"}
    for name, m in result["models"].items():
        lo, hi = m["ci"]["qini"]
        assert lo <= hi and len(m["deciles"]) == 10, name
        assert ("qini_minus_response" in m["ci"]) == (name != "response")
    assert result["best_uplift_model"] != "response"
    assert result["profile"]["rows"][0]["feature"] in {"x2", "x3"}  # the features that drive the true uplift
    assert set(result["truth"]["spearman"]) == set(result["models"])
    assert 0.3 < result["ipw"]["propensity_auc"] < 0.7  # randomised: treated and control look alike


def test_report_and_charts_render(result, tmp_path):
    text = report.markdown(result)
    assert "| X-learner |" in text and "For whom" in text and "Sensitivity" in text
    flagged = [line for line in text.splitlines() if line.startswith("| ") and "⚠" in line]
    assert "Treated share" in text and flagged == []  # a randomised simulation keeps every tenth balanced
    paths = report.charts(result, tmp_path)
    assert [p.name for p in paths] == ["qini_curves.png", "uplift_by_decile.png"]
    assert all(p.stat().st_size > 10_000 for p in paths)
