"""
Power analysis for a two-proportion test with unequal allocation.

Normal approximation, two-sided test at level alpha. With a share s_t of units
in treatment and s_c = 1 - s_t in control, the standard error of the difference
for N total units and baseline rate p is

    SE = sqrt(p (1 - p) (1 / (N s_t) + 1 / (N s_c)))

The minimum detectable effect (absolute) at power 1 - beta is
    MDE = (z_{1-alpha/2} + z_{1-beta}) * SE
and the total sample size needed for a target MDE follows by solving for N.
Using the baseline variance for both arms is the standard planning
approximation; it is accurate when the effect is small relative to p.
"""

from __future__ import annotations

import math
from typing import Dict

from scipy import stats


def _z_sum(alpha: float, power: float) -> float:
    return stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)


def mde(p_baseline: float, n_total: int, treated_share: float, alpha: float = 0.05, power: float = 0.8) -> Dict:
    se = math.sqrt(p_baseline * (1 - p_baseline) * (1 / (n_total * treated_share) + 1 / (n_total * (1 - treated_share))))
    abs_mde = _z_sum(alpha, power) * se
    return {"abs_mde": abs_mde, "rel_mde": abs_mde / p_baseline, "se": se, "n_total": n_total,
            "treated_share": treated_share, "alpha": alpha, "power": power}


def sample_size(p_baseline: float, rel_mde: float, treated_share: float, alpha: float = 0.05, power: float = 0.8) -> Dict:
    abs_mde = rel_mde * p_baseline
    k = 1 / treated_share + 1 / (1 - treated_share)
    n_total = math.ceil(_z_sum(alpha, power) ** 2 * p_baseline * (1 - p_baseline) * k / abs_mde ** 2)
    return {"n_total": n_total, "n_treated": math.ceil(n_total * treated_share),
            "n_control": math.ceil(n_total * (1 - treated_share)), "abs_mde": abs_mde, "rel_mde": rel_mde,
            "treated_share": treated_share, "alpha": alpha, "power": power}


def achieved_power(p_baseline: float, abs_effect: float, n_total: int, treated_share: float, alpha: float = 0.05) -> float:
    se = math.sqrt(p_baseline * (1 - p_baseline) * (1 / (n_total * treated_share) + 1 / (n_total * (1 - treated_share))))
    z = stats.norm.ppf(1 - alpha / 2)
    shift = abs(abs_effect) / se
    return float(stats.norm.sf(z - shift) + stats.norm.cdf(-z - shift))


def mde_continuous(sd: float, mean_baseline: float, n_total: int, treated_share: float,
                   alpha: float = 0.05, power: float = 0.8) -> Dict:
    """Minimum detectable difference in means for a continuous outcome with standard deviation sd."""
    se = sd * math.sqrt(1 / (n_total * treated_share) + 1 / (n_total * (1 - treated_share)))
    abs_mde = _z_sum(alpha, power) * se
    return {"abs_mde": abs_mde, "rel_mde": abs_mde / mean_baseline if mean_baseline else None, "se": se,
            "n_total": n_total, "treated_share": treated_share, "alpha": alpha, "power": power}
