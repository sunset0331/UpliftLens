"""
Multiple-comparison correction.

Testing several (arm, outcome) pairs at alpha = 0.05 each inflates the chance of
at least one false positive. Holm's step-down procedure (Holm, 1979) controls
that family-wise error rate at alpha under any dependence between the tests and
is uniformly more powerful than Bonferroni.

Holm-adjusted p-values: sort p ascending, p_adj(i) = max_{j<=i} min(1, (m - j + 1) p(j)).
A hypothesis is rejected at level alpha when its adjusted p-value is below alpha.
"""

from __future__ import annotations

from typing import Dict, Hashable, Mapping


def holm(p_values: Mapping[Hashable, float]) -> Dict[Hashable, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[Hashable, float] = {}
    running = 0.0
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[key] = running
    return adjusted
