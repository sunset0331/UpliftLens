"""
A simulated experiment in which every user's true uplift is known.

Real experiments never reveal one user's effect, so this is where the learners are
checked against the truth before their rankings of real users are trusted. It is
built to separate the two questions a campaign can ask:

  - who responds anyway: the baseline response depends on x0 and x1;
  - whom the campaign changes: the uplift depends on x2 (up to +15 points) and is
    negative for users with x3 > 1 ("sleeping dogs", −5 points).

A response model fitted on treated users learns baseline + uplift, so it captures the
uplift only partly and is dominated by who responds anyway; an uplift model should
learn the uplift alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def true_uplift(X: np.ndarray) -> np.ndarray:
    return 0.15 / (1 + np.exp(-3 * X[:, 2])) - 0.05 * (X[:, 3] > 1)


def simulate(n: int = 40_000, seed: int = 0, treated_share: float = 0.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    base = 1 / (1 + np.exp(-(-1.5 + 0.8 * X[:, 0] + 0.5 * X[:, 1])))
    t = (rng.random(n) < treated_share).astype(int)
    p = np.clip(base + t * true_uplift(X), 0, 1)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["treatment"] = t
    df["y"] = (rng.random(n) < p).astype(int)
    df["true_uplift"] = true_uplift(X)
    return df
