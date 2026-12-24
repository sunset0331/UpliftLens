"""
Metrics for an uplift ranking, computed on held-out experiment data.

An uplift model gives every user a score; a good score puts the users the campaign
persuades first. Nobody's own uplift is observed (a user is either treated or not),
so the metrics compare treated and control users *within* the top of the ranking:

  uplift curve   (treated response rate − control response rate) × users targeted,
                 at every cut-off of the ranking: the extra responses from targeting
                 that many users, if the rates hold.
  Qini curve     treated responses − control responses × (treated / control count):
                 the same idea, scaled to the treated group's size (Radcliffe, 2007).
  AUUC / Qini    area between the model's curve and random targeting, divided by the
  coefficient    same area for a perfect ranking, so 0 is random and 1 is perfect.
  uplift@k       treated rate − control rate among the top k share of all users.

The definitions are those of scikit-uplift (`uplift_auc_score`, `qini_auc_score`,
`uplift_at_k` with strategy="overall"), and the tests check that the numbers agree.
Curves are evaluated only where the score changes, so the order of tied users does
not matter.

Every function takes optional per-user weights. Two uses:
  - Poisson bootstrap: weights drawn from Poisson(1) resample users without re-sorting,
    so a confidence interval on millions of users costs one sort;
  - inverse propensity weights, when treated and control users differ before treatment
    (Lenta and Criteo in Part A): t/e(x) + (1 − t)/(1 − e(x)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence

import numpy as np


@dataclass
class Ranked:
    """Users sorted by score (highest first), with their outcome, arm and weight."""

    y: np.ndarray
    t: np.ndarray
    score: np.ndarray
    order: np.ndarray       # original index of each sorted position
    ends: np.ndarray        # last sorted position of each group of tied scores


def rank(y, t, score) -> Ranked:
    y, t, score = (np.asarray(a) for a in (y, t, score))
    order = np.argsort(score, kind="mergesort")[::-1]
    s = score[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    return Ranked(y=y[order].astype(float), t=t[order].astype(float), score=s, order=order, ends=ends)


def _sums(r: Ranked, w: Optional[np.ndarray]):
    """Cumulative (weighted) counts and responses at each tie-group end."""
    w = np.ones(len(r.y)) if w is None else np.asarray(w, dtype=float)[r.order]
    n_all = np.cumsum(w)[r.ends]
    n_t = np.cumsum(w * r.t)[r.ends]
    y_t = np.cumsum(w * r.t * r.y)[r.ends]
    y_c = np.cumsum(w * (1 - r.t) * r.y)[r.ends]
    return n_all, n_t, n_all - n_t, y_t, y_c


def _div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def uplift_curve(r: Ranked, w=None):
    n_all, n_t, n_c, y_t, y_c = _sums(r, w)
    return np.r_[0.0, n_all], np.r_[0.0, (_div(y_t, n_t) - _div(y_c, n_c)) * n_all]


def qini_curve(r: Ranked, w=None):
    n_all, n_t, n_c, y_t, y_c = _sums(r, w)
    return np.r_[0.0, n_all], np.r_[0.0, y_t - y_c * _div(n_t, n_c)]


def _area_above_random(x, y) -> float:
    return float(np.trapezoid(y, x) - 0.5 * x[-1] * y[-1])


def _perfect_uplift_scores(y, t):
    """scikit-uplift's ideal ranking for the uplift curve."""
    control_responders = np.sum((y == 1) & (t == 0))
    treated_non_responders = np.sum((y == 0) & (t == 1))
    summand = y if control_responders > treated_non_responders else t
    return 2 * (y == t) + summand


def auuc(y, t, score, w=None, perfect: Optional[float] = None) -> float:
    """Area under the uplift curve above random, as a share of the perfect ranking's."""
    y, t = np.asarray(y), np.asarray(t)
    if perfect is None:
        perfect = _area_above_random(*uplift_curve(rank(y, t, _perfect_uplift_scores(y, t)), w))
    return _area_above_random(*uplift_curve(rank(y, t, score), w)) / perfect


def qini(y, t, score, w=None, perfect: Optional[float] = None) -> float:
    """Qini coefficient: area under the Qini curve above random, as a share of the perfect ranking's.

    The perfect ranking puts treated responders first and control responders last
    (scikit-uplift's negative_effect=True).
    """
    y, t = np.asarray(y), np.asarray(t)
    if perfect is None:
        perfect = _area_above_random(*qini_curve(rank(y, t, y * t - y * (1 - t)), w))
    return _area_above_random(*qini_curve(rank(y, t, score), w)) / perfect


def uplift_at_k(r: Ranked, k: float, w=None) -> float:
    """Treated rate minus control rate among the top k share of users (by weight)."""
    if w is None:
        w = np.ones(len(r.y))
        top = np.arange(len(r.y)) < int(len(r.y) * k)  # scikit-uplift: the first int(n * k) users
    else:
        w = np.asarray(w, dtype=float)[r.order]
        cum = np.cumsum(w)
        top = cum <= k * cum[-1] + 1e-9
    wt, wc = (w * r.t)[top], (w * (1 - r.t))[top]
    return float(_div(np.sum(wt * r.y[top]), np.sum(wt)) - _div(np.sum(wc * r.y[top]), np.sum(wc)))


def deciles(r: Ranked, n_bins: int = 10, w=None) -> list:
    """Observed uplift in each tenth of the ranking (highest scores first), with its standard error."""
    w = np.ones(len(r.y)) if w is None else np.asarray(w, dtype=float)[r.order]
    rows = []
    for b, idx in enumerate(np.array_split(np.arange(len(r.y)), n_bins), start=1):
        tt, cc = r.t[idx] == 1, r.t[idx] == 0
        wt, wc = w[idx][tt], w[idx][cc]
        pt = float(np.sum(wt * r.y[idx][tt]) / np.sum(wt)) if np.sum(wt) else float("nan")
        pc = float(np.sum(wc * r.y[idx][cc]) / np.sum(wc)) if np.sum(wc) else float("nan")
        se = float(np.sqrt(pt * (1 - pt) / max(tt.sum(), 1) + pc * (1 - pc) / max(cc.sum(), 1)))
        rows.append({"decile": b, "n": int(len(idx)), "treated": int(tt.sum()), "control": int(cc.sum()),
                     "mean_score": float(np.mean(r.score[idx])), "treated_rate": pt, "control_rate": pc,
                     "uplift": pt - pc, "se": se})
    return rows


def summary(y, t, score, ks: Sequence[float] = (0.1, 0.2, 0.3), w=None) -> Dict[str, float]:
    r = rank(y, t, score)
    out = {"auuc": auuc(y, t, score, w), "qini": qini(y, t, score, w)}
    out.update({f"uplift_at_{int(round(100 * k))}": uplift_at_k(r, k, w) for k in ks})
    return out


def bootstrap(y, t, scores: Dict[str, np.ndarray], n: int = 500, seed: int = 0,
              ks: Iterable[float] = (0.1, 0.2, 0.3), base_w: Optional[np.ndarray] = None,
              against: Optional[str] = None) -> Dict[str, Dict[str, list]]:
    """Poisson-bootstrap 95 % intervals for every model's metrics.

    Each draw reweights all users at once, so the models are compared on the same
    resample; with `against`, the interval of each model's difference from that model
    (e.g. the response model) is returned too.
    """
    y, t = np.asarray(y), np.asarray(t)
    ks = tuple(ks)
    ranked = {m: rank(y, t, s) for m, s in scores.items()}
    perfect_q = rank(y, t, y * t - y * (1 - t))
    perfect_u = rank(y, t, _perfect_uplift_scores(y, t))
    rng = np.random.default_rng(seed)
    draws: Dict[str, Dict[str, list]] = {m: {} for m in scores}
    for _ in range(n):
        w = rng.poisson(1.0, size=len(y)).astype(float)
        if base_w is not None:
            w = w * base_w
        pq = _area_above_random(*qini_curve(perfect_q, w))
        pu = _area_above_random(*uplift_curve(perfect_u, w))
        for m, r in ranked.items():
            vals = {"auuc": _area_above_random(*uplift_curve(r, w)) / pu,
                    "qini": _area_above_random(*qini_curve(r, w)) / pq}
            vals.update({f"uplift_at_{int(round(100 * k))}": uplift_at_k(r, k, w) for k in ks})
            for key, v in vals.items():
                draws[m].setdefault(key, []).append(v)
    out: Dict[str, Dict[str, list]] = {}
    for m, d in draws.items():
        out[m] = {key: _interval(v) for key, v in d.items()}
        if against and m != against:
            out[m].update({f"{key}_minus_{against}": _interval(np.subtract(v, draws[against][key]))
                           for key, v in d.items()})
    return out


def _interval(values) -> list:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]
