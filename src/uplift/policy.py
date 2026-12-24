"""
Part C: is targeting worth it, and when?

A contact costs c, measured in units of the value of one extra visit
(c = cost of one contact / value of one extra visit). Contacting n users whose
observed uplift is u earns n * (u - c): the extra visits, minus the contacts' cost.
"""

from __future__ import annotations

import math
from typing import Dict, List


def net_value(tenths: List[Dict], chosen: List[bool], cost: float):
    """Extra visits minus contact costs for the chosen tenths, with its standard error."""
    value = sum((t["uplift"] - cost) * t["n"] for t, pick in zip(tenths, chosen) if pick)
    se = math.sqrt(sum((t["n"] * t["se"]) ** 2 for t, pick in zip(tenths, chosen) if pick))
    return value, se


def choose_tenths(tenths: List[Dict], cost: float) -> List[bool]:
    """Contact a tenth only if the model PREDICTS its uplift is above the cost.

    Uses the model's own estimate (mean_score), never the test outcomes, so the
    decision is made the way it would be made before running the campaign.
    """
    return [t["mean_score"] > cost for t in tenths]


UPLIFT_LEARNERS = ("s_learner", "t_learner", "x_learner", "dr_learner")


def balanced(tenths: List[Dict], treated_share: float) -> List[bool]:
    """Tenths whose treated share is close to the test set's (Part B's warning-flag rule).

    A tenth far from it compares customers who differed before treatment, so its
    uplift is not an effect of the campaign and must not count for or against a policy.
    """
    keep = []
    for t in tenths:
        share = t["treated"] / t["n"]
        se = math.sqrt(treated_share * (1 - treated_share) / t["n"])
        keep.append(abs(share - treated_share) <= max(0.05, 4 * se))
    return keep


def evaluate(results: Dict, costs: List[float]) -> Dict:
    """Net value per 1,000 customers of each policy at each cost.

    - everyone: the whole test set's uplift minus the cost of contacting everyone
    - each uplift learner: contact the tenths it predicts are worth it (balanced tenths only),
      and its gain over contacting everyone = minus the value of the tenths it leaves out
    - nobody: 0 by definition
    """
    effect = results["test_effect"]["effect"]
    out = {"costs": list(costs), "everyone": [1000 * (effect - c) for c in costs], "models": {}}
    for name in UPLIFT_LEARNERS:
        all_tenths = results["models"][name]["deciles"]
        tenths = [t for t, ok in zip(all_tenths, balanced(all_tenths, results["treated_share_test"])) if ok]
        per_1000 = 1000 / sum(t["n"] for t in tenths)
        n_all = sum(t["n"] for t in all_tenths)
        rows = []
        for c in costs:
            chosen = choose_tenths(tenths, c)
            value, se = net_value(tenths, chosen, c)
            left_out, se_out = net_value(tenths, [not pick for pick in chosen], c)
            everyone_value = value + left_out          # contacting every balanced tenth
            # The fair yardstick: the better of contacting everyone and contacting nobody.
            # Choosing that baseline looks at the outcomes, so it favours the baseline, not the model.
            if everyone_value >= 0:
                best, gain, gain_se = "everyone", -left_out, se_out
            else:
                best, gain, gain_se = "nobody", value, se
            rows.append({"cost": c,
                         "share_contacted": sum(t["n"] for t, pick in zip(tenths, chosen) if pick) / n_all,
                         "value": value * per_1000, "se": se * per_1000,
                         "gain_vs_everyone": -left_out * per_1000, "gain_se": se_out * per_1000,
                         "best_blanket": best,
                         "gain_vs_best_blanket": gain * per_1000, "gain_best_se": gain_se * per_1000})
        out["models"][name] = {"tenths_used": len(tenths), "rows": rows}
    return out