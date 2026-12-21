"""Learners on a simulated experiment where each user's true uplift is known."""

import numpy as np
import pytest
from scipy.stats import spearmanr

from src.uplift import learners as L
from src.uplift import metrics as m
from src.uplift.simulate import simulate


@pytest.fixture(scope="module")
def fitted():
    df = simulate(n=30_000, seed=1)
    X = df[[f"x{i}" for i in range(6)]].to_numpy()
    train, test = np.arange(20_000), np.arange(20_000, 30_000)
    models = L.fit_all(X[train], df.treatment.values[train], df.y.values[train], seed=0)
    scores = {name: model.predict(X[test].astype(np.float32)) for name, model in models.items()}
    return df.iloc[test], scores


def test_uplift_learners_recover_the_true_ranking(fitted):
    test, scores = fitted
    rho = {name: spearmanr(s, test.true_uplift.values)[0] for name, s in scores.items()}
    for name in ("s_learner", "t_learner", "x_learner", "dr_learner"):
        assert rho[name] > 0.55, (name, rho)
        # The response model learns baseline + uplift, so it captures the uplift only partly.
        assert rho[name] > rho["response"] + 0.15, (name, rho)


def test_x_and_dr_learners_target_better_than_the_response_model(fitted):
    test, scores = fitted
    y, t = test.y.values, test.treatment.values
    q = {name: m.qini(y, t, s) for name, s in scores.items()}
    assert min(q["x_learner"], q["dr_learner"]) > q["response"], q
    assert q["x_learner"] < m.qini(y, t, test.true_uplift.values) + 0.01  # nothing beats the truth by much


def test_effects_are_on_the_probability_scale(fitted):
    test, scores = fitted
    for name in ("s_learner", "t_learner", "x_learner", "dr_learner"):
        assert -1 <= scores[name].min() and scores[name].max() <= 1, name
    assert abs(np.mean(scores["dr_learner"]) - test.true_uplift.mean()) < 0.03


def test_a_constant_outcome_does_not_break_fitting():
    X = np.random.default_rng(0).normal(size=(400, 3))
    t = np.r_[np.ones(200), np.zeros(200)].astype(int)
    y = np.zeros(400, dtype=int)
    for model in L.fit_all(X, t, y).values():
        assert np.allclose(model.predict(X.astype(np.float32)), 0)
