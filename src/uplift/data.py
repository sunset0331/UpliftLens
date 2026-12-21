"""
Uplift data: one treated arm against control, one binary outcome, and a held-out split.

Features are Part A's pre-treatment feature matrix with the suspect features left out
(Lenta's responses to earlier campaigns, which may reflect earlier assignment rather
than who the customer is). Missing values are filled with column means over all rows;
that uses no outcome or arm, so nothing about the test users' responses leaks.

The split is stratified by arm and outcome, so both sides keep the experiment's
proportions. Models see only the training rows; every reported number comes from
the test rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.experiment.datasets import ARM, DatasetSpec, feature_matrix


@dataclass
class UpliftData:
    name: str
    arm: str
    outcome: str
    X: np.ndarray
    t: np.ndarray
    y: np.ndarray
    features: List[str]
    true_uplift: Optional[np.ndarray] = None  # only for simulated data


def from_spec(df: pd.DataFrame, spec: DatasetSpec, arm: Optional[str] = None,
              outcome: Optional[str] = None) -> UpliftData:
    arm = arm or spec.arms[0]
    outcome = outcome or spec.primary_outcome
    if arm not in spec.arms:
        raise ValueError(f"{arm!r} is not a treated arm of {spec.name}: {spec.arms}")
    if spec.outcomes.get(outcome) != "binary":
        raise ValueError(f"uplift ranking needs a binary outcome; {outcome!r} is {spec.outcomes.get(outcome)}")
    sub = df[df[ARM].isin([arm, spec.control])].reset_index(drop=True)
    X, names = feature_matrix(sub, spec, exclude_suspect=True)
    return UpliftData(name=spec.name, arm=arm, outcome=outcome, X=X.astype(np.float32),
                      t=(sub[ARM].to_numpy() == arm).astype(np.int8),
                      y=sub[outcome].to_numpy().astype(np.int8), features=names)


def from_simulation(df: pd.DataFrame) -> UpliftData:
    cols = [c for c in df.columns if c.startswith("x")]
    return UpliftData(name="simulated", arm="treatment", outcome="y", X=df[cols].to_numpy(np.float32),
                      t=df["treatment"].to_numpy(np.int8), y=df["y"].to_numpy(np.int8), features=cols,
                      true_uplift=df["true_uplift"].to_numpy())


def split(data: UpliftData, test_size: float = 0.3, seed: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(data.y))
    train, test = train_test_split(idx, test_size=test_size, random_state=seed, stratify=2 * data.t + data.y)
    return np.sort(train), np.sort(test)
