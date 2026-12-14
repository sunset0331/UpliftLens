"""
Average treatment effect for a binary outcome in a randomised experiment.

Works from sufficient statistics (successes and trials per arm), so it scales
to any number of rows.

  absolute effect   p_t - p_c, Wald interval with unpooled standard error
  test              two-proportion z-test with the pooled standard error under H0
  relative lift     p_t / p_c - 1, interval from the delta method on log(p_t / p_c)

The delta-method interval for the ratio uses
    Var(log p_hat) ~= (1 - p) / x
for x successes, which is accurate when each arm has many successes.
"""

from __future__ import annotations

import math
from typing import Dict

from scipy import stats


def proportion_effect(x_t: int, n_t: int, x_c: int, n_c: int, alpha: float = 0.05) -> Dict:
    if min(n_t, n_c) <= 0:
        raise ValueError("each arm needs at least one unit")
    p_t, p_c = x_t / n_t, x_c / n_c
    diff = p_t - p_c
    z = stats.norm.ppf(1 - alpha / 2)

    se = math.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    pooled = (x_t + x_c) / (n_t + n_c)
    se0 = math.sqrt(pooled * (1 - pooled) * (1 / n_t + 1 / n_c))
    z_stat = diff / se0 if se0 > 0 else float("nan")
    p_value = float(2 * stats.norm.sf(abs(z_stat))) if se0 > 0 else float("nan")

    out = {
        "n_treated": int(n_t),
        "n_control": int(n_c),
        "successes_treated": int(x_t),
        "successes_control": int(x_c),
        "rate_treated": p_t,
        "rate_control": p_c,
        "abs_effect": diff,
        "se": se,
        "ci": [diff - z * se, diff + z * se],
        "z": z_stat,
        "p_value": p_value,
        "alpha": alpha,
    }
    if x_t > 0 and x_c > 0:
        log_rr = math.log(p_t / p_c)
        se_log = math.sqrt((1 - p_t) / x_t + (1 - p_c) / x_c)
        out["rel_lift"] = p_t / p_c - 1
        out["rel_lift_ci"] = [math.exp(log_rr - z * se_log) - 1, math.exp(log_rr + z * se_log) - 1]
    else:
        out["rel_lift"] = None
        out["rel_lift_ci"] = None
    return out


def mean_difference(y_t, y_c, alpha: float = 0.05) -> Dict:
    """Difference in means of two continuous samples, Welch standard error."""
    import numpy as np

    y_t, y_c = np.asarray(y_t, dtype=float), np.asarray(y_c, dtype=float)
    diff = float(y_t.mean() - y_c.mean())
    se = float(math.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c)))
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "effect": diff,
        "se": se,
        "ci": [diff - z * se, diff + z * se],
        "p_value": float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else float("nan"),
    }


def mean_effect(y_t, y_c, alpha: float = 0.05) -> Dict:
    """Effect on a continuous outcome (e.g. spend): difference in means and relative lift.

    Welch standard error for the difference; the relative lift mean_t / mean_c - 1
    has a delta-method interval on log(mean_t / mean_c) with
        Var(log mean) ~= s^2 / (n * mean^2),
    which needs positive means and is accurate when each arm has many units.
    Skewed outcomes (most users spend 0) are fine for the mean at large n.
    """
    import numpy as np

    y_t, y_c = np.asarray(y_t, dtype=float), np.asarray(y_c, dtype=float)
    base = mean_difference(y_t, y_c, alpha=alpha)
    m_t, m_c = float(y_t.mean()), float(y_c.mean())
    out = {
        "n_treated": int(len(y_t)),
        "n_control": int(len(y_c)),
        "mean_treated": m_t,
        "mean_control": m_c,
        "abs_effect": base["effect"],
        "se": base["se"],
        "ci": base["ci"],
        "p_value": base["p_value"],
        "alpha": alpha,
    }
    if m_t > 0 and m_c > 0:
        z = stats.norm.ppf(1 - alpha / 2)
        se_log = math.sqrt(y_t.var(ddof=1) / (len(y_t) * m_t ** 2) + y_c.var(ddof=1) / (len(y_c) * m_c ** 2))
        log_rr = math.log(m_t / m_c)
        out["rel_lift"] = m_t / m_c - 1
        out["rel_lift_ci"] = [math.exp(log_rr - z * se_log) - 1, math.exp(log_rr + z * se_log) - 1]
    else:
        out["rel_lift"] = None
        out["rel_lift_ci"] = None
    return out
