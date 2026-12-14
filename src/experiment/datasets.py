"""
Experiment datasets: one spec per dataset, and a common feature-matrix builder.

Each DatasetSpec says which column holds the arm, which arm is control, the
designed share of every arm, the outcomes and their type, the pre-treatment
features, and (if recorded) whether a treated unit was actually exposed.
The analysis reads only the spec, so a new experiment needs a spec, not new code.

Datasets (all real randomised experiments):

  criteo     Criteo Uplift v2.1. 13,979,592 users, ads vs no ads (85/15), visit and
             conversion, plus exposure. Features are randomly projected and the file
             was sub-sampled non-uniformly for privacy (dataset card).
  hillstrom  MineThatData e-mail challenge (Kevin Hillstrom, 2008). 64,000 customers,
             men's e-mail / women's e-mail / no e-mail (1/3 each), visit, conversion
             and spend over two weeks; readable features.
  lenta      Lenta (Russian retailer) SMS campaign, BigTarget hackathon (2020).
             687,029 customers, SMS vs none (75/25), response; 191 purchase-history
             features, many with missing values.

Hillstrom and Lenta are the scikit-uplift releases (github.com/maks-sh/
scikit-uplift-data), verified against the library's published MD5 hashes by
scripts/download_data.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ARM = "arm"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    control: str
    arms: Tuple[str, ...]                      # treated arms, each compared with control
    design_shares: Dict[str, float]            # designed share of every arm (incl. control)
    outcomes: Dict[str, str]                   # outcome column -> "binary" | "continuous"
    primary_outcome: str
    numeric_features: Tuple[str, ...]
    loader: Callable[[Path], pd.DataFrame]     # raw file -> frame with an ARM column
    categorical_features: Tuple[str, ...] = ()
    exposure_col: Optional[str] = None
    # Recorded before the test but possibly changed by earlier assignment (e.g. responses
    # to previous campaigns when control is a long-running holdout). Kept in the balance
    # check, left out of the adjustment set, and used only in a sensitivity estimate.
    suspect_features: Tuple[str, ...] = ()
    documented_shares: Optional[Dict[str, float]] = None
    source: str = ""
    notes: Tuple[str, ...] = field(default_factory=tuple)


def _read(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, engine="pyarrow")


def _load_criteo(path: Path) -> pd.DataFrame:
    df = _read(path)
    df[ARM] = np.where(df["treatment"].to_numpy() == 1, "treatment", "control")
    return df


def _load_hillstrom(path: Path) -> pd.DataFrame:
    df = _read(path)
    df[ARM] = df["segment"].astype(str)
    return df


def _load_lenta(path: Path) -> pd.DataFrame:
    df = _read(path)
    df[ARM] = df["group"].astype(str)
    return df


CRITEO = DatasetSpec(
    name="criteo",
    title="Criteo Uplift v2.1 (display ads)",
    control="control",
    arms=("treatment",),
    design_shares={"treatment": 0.85, "control": 0.15},
    documented_shares={"treatment": 0.846, "control": 0.154},
    outcomes={"visit": "binary", "conversion": "binary"},
    primary_outcome="visit",
    numeric_features=tuple(f"f{i}" for i in range(12)),
    exposure_col="exposure",
    loader=_load_criteo,
    source="https://ailab.criteo.com/criteo-uplift-prediction-dataset/ (Kaggle: arashnic/uplift-modeling)",
    notes=(
        "Features are randomly projected; their meaning is unknown.",
        "The file was sub-sampled non-uniformly for privacy, so its effect sizes are not Criteo's true incrementality.",
    ),
)

HILLSTROM = DatasetSpec(
    name="hillstrom",
    title="Hillstrom MineThatData e-mail campaign",
    control="No E-Mail",
    arms=("Mens E-Mail", "Womens E-Mail"),
    design_shares={"Mens E-Mail": 1 / 3, "Womens E-Mail": 1 / 3, "No E-Mail": 1 / 3},
    outcomes={"visit": "binary", "conversion": "binary", "spend": "continuous"},
    primary_outcome="visit",
    numeric_features=("recency", "history", "mens", "womens", "newbie"),
    categorical_features=("zip_code", "channel"),
    loader=_load_hillstrom,
    source="https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html",
    notes=(
        "history_segment is a binned copy of history and is not used as a feature.",
        "zip_code spells 'Surburban' as in the original file.",
    ),
)

LENTA = DatasetSpec(
    name="lenta",
    title="Lenta SMS campaign (BigTarget hackathon)",
    control="control",
    arms=("test",),
    design_shares={"test": 0.75, "control": 0.25},
    outcomes={"response_att": "binary"},
    primary_outcome="response_att",
    numeric_features=(),  # filled from the file: every numeric column except the outcome
    categorical_features=("gender",),
    suspect_features=("response_sms", "response_viber"),
    loader=_load_lenta,
    source="https://github.com/maks-sh/scikit-uplift-data (lenta-v1)",
    notes=(
        "153 of 195 columns have missing values (up to 72 %); handled with mean imputation plus indicators.",
        "response_sms and response_viber (share of responses to previous SMS / Viber campaigns) are the most "
        "imbalanced covariates (test customers have fewer zero-response histories). They may reflect earlier "
        "campaign assignment, so they are excluded from the adjustment set and used only in a sensitivity estimate.",
    ),
)

SPECS = {s.name: s for s in (CRITEO, HILLSTROM, LENTA)}


def numeric_features(df: pd.DataFrame, spec: DatasetSpec) -> List[str]:
    if spec.numeric_features:
        return list(spec.numeric_features)
    excluded = set(spec.outcomes) | {ARM, spec.exposure_col} | set(spec.categorical_features)
    return [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]


def feature_matrix(df: pd.DataFrame, spec: DatasetSpec, exclude_suspect: bool = False) -> Tuple[np.ndarray, List[str]]:
    """Pre-treatment covariates as a dense float matrix with no missing values.

    - numeric columns: missing values filled with the column mean, plus a
      `<col>__missing` indicator for every column that has any missing value
      (valid for adjustment in an experiment because covariates are pre-treatment);
    - categorical columns: one-hot, first level dropped, missing as its own level.
    Constant and duplicate columns are dropped. With exclude_suspect, the spec's
    suspect_features are left out (the adjustment set).
    """
    blocks: List[np.ndarray] = []
    names: List[str] = []
    skip = set(spec.suspect_features) if exclude_suspect else set()
    for col in numeric_features(df, spec):
        if col in skip:
            continue
        x = df[col].to_numpy(dtype=np.float64)
        miss = np.isnan(x)
        if miss.any():
            x = np.where(miss, np.nanmean(x) if (~miss).any() else 0.0, x)
            blocks.append(miss.astype(np.float64)[:, None])
            names.append(f"{col}__missing")
        blocks.append(x[:, None])
        names.append(col)
    for col in spec.categorical_features:
        cat = df[col].astype("object").where(df[col].notna(), "__missing__").astype(str)
        dummies = pd.get_dummies(cat, prefix=col, prefix_sep="=", drop_first=True, dtype=np.float64)
        blocks.append(dummies.to_numpy())
        names.extend(dummies.columns)
    X = np.hstack(blocks) if blocks else np.empty((len(df), 0))
    keep = X.std(axis=0) > 0
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    return _drop_duplicate_columns(X, names)


def _drop_duplicate_columns(X: np.ndarray, names: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Remove columns identical to an earlier one (e.g. missing-value indicators of
    columns that are always missing together), which would make the design singular."""
    seen: Dict[int, List[int]] = {}
    keep: List[int] = []
    for j in range(X.shape[1]):
        col = np.ascontiguousarray(X[:, j])
        h = hash(col.tobytes())
        if any(np.array_equal(col, X[:, i]) for i in seen.get(h, [])):
            continue
        seen.setdefault(h, []).append(j)
        keep.append(j)
    return X[:, keep], [names[j] for j in keep]
