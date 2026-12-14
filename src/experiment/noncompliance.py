"""
Non-compliance: effect of being assigned vs effect of actually being exposed.

Treatment Z is randomised, but exposure D (did the user actually see an ad) is
not: only some assigned users are exposed, and exposed users differ from
unexposed ones. Three quantities:

  ITT    E[Y | Z=1] - E[Y | Z=0]             effect of assignment (what the campaign achieved)
  ITT_D  E[D | Z=1] - E[D | Z=0]             first stage: how much assignment moves exposure
  LATE   ITT / ITT_D                          Wald / instrumental-variable estimate: effect of
                                              exposure on the users assignment gets exposed

With one-sided non-compliance (control users can never be exposed), LATE is
the effect of treatment on the treated who were exposed (Bloom, 1984).

The naive comparison of exposed users with unexposed or control users is
biased by selection: who gets exposed is not random. It is reported only to
show the size of that bias.

Standard error of the ratio by the delta method:
    Var(LATE) ~= [Var(ITT) + LATE^2 Var(ITT_D) - 2 LATE Cov(ITT, ITT_D)] / ITT_D^2
with Cov(ITT, ITT_D) = Cov_1(Y, D) / n_1 + Cov_0(Y, D) / n_0 from the within-arm
Y-by-D counts.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
from scipy import stats


def counts_from_arrays(z, d, y) -> Dict[int, Dict[int, Dict[int, int]]]:
    """counts[z][d][y] for binary z, d, y."""
    z, d, y = (np.asarray(a).astype(np.int8) for a in (z, d, y))
    idx = z * 4 + d * 2 + y
    c = np.bincount(idx, minlength=8)
    return {zz: {dd: {yy: int(c[zz * 4 + dd * 2 + yy]) for yy in (0, 1)} for dd in (0, 1)} for zz in (0, 1)}


def _arm_moments(arm: Dict[int, Dict[int, int]]) -> Dict:
    n = sum(arm[d][y] for d in (0, 1) for y in (0, 1))
    if n == 0:
        raise ValueError("an arm has no units")
    ey = (arm[0][1] + arm[1][1]) / n
    ed = (arm[1][0] + arm[1][1]) / n
    eyd = arm[1][1] / n
    return {"n": n, "ey": ey, "ed": ed, "var_y": ey * (1 - ey), "var_d": ed * (1 - ed), "cov_yd": eyd - ey * ed}


def wald_late(counts: Dict[int, Dict[int, Dict[int, int]]], alpha: float = 0.05) -> Dict:
    m1, m0 = _arm_moments(counts[1]), _arm_moments(counts[0])
    itt = m1["ey"] - m0["ey"]
    itt_d = m1["ed"] - m0["ed"]
    var_itt = m1["var_y"] / m1["n"] + m0["var_y"] / m0["n"]
    var_itt_d = m1["var_d"] / m1["n"] + m0["var_d"] / m0["n"]
    cov = m1["cov_yd"] / m1["n"] + m0["cov_yd"] / m0["n"]
    z = stats.norm.ppf(1 - alpha / 2)

    out = {
        "itt": itt,
        "itt_se": math.sqrt(var_itt),
        "itt_ci": [itt - z * math.sqrt(var_itt), itt + z * math.sqrt(var_itt)],
        "compliance_rate": itt_d,
        "exposure_rate_treated": m1["ed"],
        "exposure_rate_control": m0["ed"],
        "one_sided": counts[0][1][0] + counts[0][1][1] == 0,
    }
    if itt_d <= 0:
        out.update({"late": None, "late_se": None, "late_ci": None})
        return out
    late = itt / itt_d
    var_late = (var_itt + late ** 2 * var_itt_d - 2 * late * cov) / itt_d ** 2
    se_late = math.sqrt(max(var_late, 0.0))
    out.update({"late": late, "late_se": se_late, "late_ci": [late - z * se_late, late + z * se_late]})

    out["naive_note"] = "selection-biased; shown only for contrast"
    # Naive, selection-biased comparisons (for contrast only).
    t = counts[1]
    exposed_n = t[1][0] + t[1][1]
    unexposed_n = t[0][0] + t[0][1]
    if exposed_n > 0:
        rate_exposed = t[1][1] / exposed_n
        out["naive_exposed_vs_control"] = rate_exposed - m0["ey"]
        if unexposed_n > 0:
            out["naive_exposed_vs_unexposed"] = rate_exposed - t[0][1] / unexposed_n
    return out


def late_from_influence(psi_y, psi_d, alpha: float = 0.05) -> Dict:
    """Covariate-adjusted Wald estimate from per-unit influence values.

    psi_y and psi_d are the AIPW influence values for the effect of assignment
    on the outcome and on exposure. LATE = mean(psi_y) / mean(psi_d), and its
    influence value is (psi_y - LATE * psi_d) / mean(psi_d).
    """
    psi_y = np.asarray(psi_y, dtype=float)
    psi_d = np.asarray(psi_d, dtype=float)
    itt, itt_d = float(psi_y.mean()), float(psi_d.mean())
    if itt_d <= 0:
        return {"late": None, "late_se": None, "late_ci": None, "itt": itt, "compliance_rate": itt_d}
    late = itt / itt_d
    psi_late = (psi_y - late * psi_d) / itt_d
    se = float(psi_late.std(ddof=1) / math.sqrt(len(psi_late)))
    z = stats.norm.ppf(1 - alpha / 2)
    return {"late": late, "late_se": se, "late_ci": [late - z * se, late + z * se],
            "itt": itt, "compliance_rate": itt_d}
