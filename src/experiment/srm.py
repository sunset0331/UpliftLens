"""
Sample ratio mismatch (SRM) check.

If units were randomised with probability p to treatment, the treated count is
Binomial(n, p). A chi-square goodness-of-fit test compares the observed split
with the designed one. A very small p-value means the assignment or the data
pipeline is broken (lost logs, bot filtering applied to one arm, ...), and no
effect estimate from the experiment should be trusted until it is explained.

The alarm threshold is p < 0.001, as is common in industry experimentation
platforms; with millions of units the test is very sensitive.
"""

from __future__ import annotations

from typing import Dict

from scipy import stats

SRM_ALPHA = 0.001


def srm_test(n_treated: int, n_control: int, expected_treated_share: float, alpha: float = SRM_ALPHA) -> Dict:
    if not 0 < expected_treated_share < 1:
        raise ValueError("expected_treated_share must be in (0, 1)")
    n = n_treated + n_control
    if n == 0:
        raise ValueError("no units")
    exp_t = n * expected_treated_share
    exp_c = n - exp_t
    chi2 = (n_treated - exp_t) ** 2 / exp_t + (n_control - exp_c) ** 2 / exp_c
    p_value = float(stats.chi2.sf(chi2, df=1))
    return {
        "n_treated": int(n_treated),
        "n_control": int(n_control),
        "observed_treated_share": n_treated / n,
        "expected_treated_share": expected_treated_share,
        "chi2": float(chi2),
        "p_value": p_value,
        "alpha": alpha,
        "srm_detected": p_value < alpha,
    }


def srm_test_multi(observed: Dict[str, int], expected_shares: Dict[str, float], alpha: float = SRM_ALPHA) -> Dict:
    """Sample ratio test for any number of arms: chi-square goodness of fit, k - 1 degrees of freedom."""
    if set(observed) != set(expected_shares):
        raise ValueError("observed and expected_shares must name the same arms")
    total_share = sum(expected_shares.values())
    if abs(total_share - 1) > 1e-6:
        raise ValueError("expected_shares must sum to 1")
    n = sum(observed.values())
    chi2 = sum((observed[a] - n * expected_shares[a]) ** 2 / (n * expected_shares[a]) for a in observed)
    dof = len(observed) - 1
    p_value = float(stats.chi2.sf(chi2, df=dof))
    return {
        "observed": {a: int(v) for a, v in observed.items()},
        "observed_shares": {a: v / n for a, v in observed.items()},
        "expected_shares": dict(expected_shares),
        "chi2": float(chi2),
        "dof": dof,
        "p_value": p_value,
        "alpha": alpha,
        "srm_detected": p_value < alpha,
    }
