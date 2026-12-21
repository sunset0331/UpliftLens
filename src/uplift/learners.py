"""
Uplift learners: ways to estimate each user's treatment effect from experiment data.

All of them use the same gradient-boosted trees (scikit-learn's HistGradientBoosting),
so differences between them come from the strategy, not the base model.

  response   P(y | x, treated) only: who responds when treated. This is what a
             campaign usually targets, and it is a baseline, not an uplift model:
             it ranks users who would have responded anyway ("sure things") first.
  S-learner  one model of y on (x, t); uplift = f(x, 1) − f(x, 0). Trees can ignore
             t when its effect is small, which shrinks every estimate towards zero.
  T-learner  separate models for treated and control; uplift = μ1(x) − μ0(x). The two
             models' errors do not cancel, so the difference is noisy.
  X-learner  imputes each user's effect from the other arm's model (treated: y − μ0(x);
             control: μ1(x) − y), fits a model to each, and averages them weighted by
             the propensity (Künzel et al., 2019). Suited to unequal arm sizes.
  DR-learner regresses the doubly robust (AIPW) pseudo-outcome
             μ1 − μ0 + t(y − μ1)/e − (1 − t)(y − μ0)/(1 − e) on x (Kennedy, 2023):
             the per-user version of Part A's AIPW estimate.

The nuisance models of the X- and DR-learners (μ0, μ1) are cross-fitted: each user's
imputed effect uses models that did not see that user, so the second stage does not
learn the first stage's overfitting. In a randomised experiment the propensity e is
the treated share; `propensity` can override it per user.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.experiment.adjustment import make_folds


def _leaf(n: int) -> int:
    # Leaves of at least 0.1 % of the data (100 to 2,000 users): responses are rare and
    # effects small, so small leaves would mostly fit noise.
    return int(np.clip(n // 1000, 100, 2000))


def classifier(n: int, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=_leaf(n), l2_regularization=1.0, early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=20, random_state=seed)


def regressor(n: int, seed: int):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=_leaf(n), l2_regularization=1.0, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=20, random_state=seed)


def _proba(X, y, seed):
    """A fitted P(y=1 | X) function; a constant one if y never varies."""
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return lambda Z: np.full(len(Z), float(y[0]))
    model = classifier(len(y), seed).fit(X, y)
    return lambda Z: model.predict_proba(Z)[:, 1]


def _cross_fit_mu(X, t, y, n_folds: int, seed: int):
    """Out-of-fold μ0(x) and μ1(x) for every training user."""
    mu0, mu1 = np.empty(len(y)), np.empty(len(y))
    for train, held in make_folds(len(y), n_folds, seed):
        tr_t, tr_c = train[t[train] == 1], train[t[train] == 0]
        mu1[held] = _proba(X[tr_t], y[tr_t], seed)(X[held])
        mu0[held] = _proba(X[tr_c], y[tr_c], seed)(X[held])
    return mu0, mu1


class Learner:
    name = ""

    def __init__(self, seed: int = 0, n_folds: int = 3):
        self.seed, self.n_folds = seed, n_folds

    def fit(self, X, t, y, propensity: Optional[np.ndarray] = None) -> "Learner":
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError


class Response(Learner):
    name = "response"

    def fit(self, X, t, y, propensity=None):
        self._p = _proba(X[t == 1], y[t == 1], self.seed)
        return self

    def predict(self, X):
        return self._p(X)


class SLearner(Learner):
    name = "s_learner"

    def fit(self, X, t, y, propensity=None):
        self._p = _proba(np.column_stack([X, t]), y, self.seed)
        return self

    def predict(self, X):
        ones, zeros = np.ones((len(X), 1)), np.zeros((len(X), 1))
        return self._p(np.hstack([X, ones])) - self._p(np.hstack([X, zeros]))


class TLearner(Learner):
    name = "t_learner"

    def fit(self, X, t, y, propensity=None):
        self._mu1 = _proba(X[t == 1], y[t == 1], self.seed)
        self._mu0 = _proba(X[t == 0], y[t == 0], self.seed)
        return self

    def predict(self, X):
        return self._mu1(X) - self._mu0(X)


def _propensity(t, propensity):
    e = np.full(len(t), t.mean()) if propensity is None else np.asarray(propensity, dtype=float)
    return np.clip(e, 0.01, 0.99)


class XLearner(Learner):
    name = "x_learner"

    def fit(self, X, t, y, propensity=None):
        mu0, mu1 = _cross_fit_mu(X, t, y, self.n_folds, self.seed)
        treated, control = t == 1, t == 0
        self._tau1 = regressor(int(treated.sum()), self.seed).fit(X[treated], y[treated] - mu0[treated])
        self._tau0 = regressor(int(control.sum()), self.seed).fit(X[control], mu1[control] - y[control])
        self._e = float(_propensity(t, propensity).mean())
        return self

    def predict(self, X, propensity: Optional[np.ndarray] = None):
        e = self._e if propensity is None else np.clip(propensity, 0.01, 0.99)
        return e * self._tau0.predict(X) + (1 - e) * self._tau1.predict(X)


class DRLearner(Learner):
    name = "dr_learner"

    def fit(self, X, t, y, propensity=None):
        mu0, mu1 = _cross_fit_mu(X, t, y, self.n_folds, self.seed)
        e = _propensity(t, propensity)
        pseudo = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
        self._tau = regressor(len(y), self.seed).fit(X, pseudo)
        return self

    def predict(self, X):
        return self._tau.predict(X)


LEARNERS = {cls.name: cls for cls in (Response, SLearner, TLearner, XLearner, DRLearner)}


def fit_all(X, t, y, names=None, seed: int = 0, propensity=None) -> Dict[str, Learner]:
    t, y = np.asarray(t).astype(int), np.asarray(y).astype(int)
    X = np.asarray(X, dtype=np.float32)
    return {n: LEARNERS[n](seed=seed).fit(X, t, y, propensity) for n in (names or LEARNERS)}
