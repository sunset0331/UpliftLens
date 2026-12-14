"""Tests for the dataset specs and the feature-matrix builder."""

import numpy as np
import pandas as pd
import pytest

from src.experiment.datasets import ARM, CRITEO, HILLSTROM, LENTA, SPECS, feature_matrix, numeric_features


@pytest.mark.parametrize("spec", list(SPECS.values()), ids=list(SPECS))
def test_spec_is_consistent(spec):
    assert set(spec.design_shares) == set(spec.arms) | {spec.control}
    assert sum(spec.design_shares.values()) == pytest.approx(1.0)
    assert spec.primary_outcome in spec.outcomes
    assert set(spec.outcomes.values()) <= {"binary", "continuous"}


def test_loaders_add_the_arm_column(tmp_path):
    crit = pd.DataFrame({f"f{i}": [0.1, 0.2] for i in range(12)} | {"treatment": [1, 0], "visit": [0, 1],
                                                                     "conversion": [0, 0], "exposure": [1, 0]})
    crit.to_csv(tmp_path / "c.csv", index=False)
    assert CRITEO.loader(tmp_path / "c.csv")[ARM].tolist() == ["treatment", "control"]

    hill = pd.DataFrame({"segment": ["Mens E-Mail", "No E-Mail"], "visit": [1, 0]})
    hill.to_csv(tmp_path / "h.csv", index=False)
    assert HILLSTROM.loader(tmp_path / "h.csv")[ARM].tolist() == ["Mens E-Mail", "No E-Mail"]


def test_numeric_features_for_lenta_exclude_outcome_arm_and_categoricals():
    df = pd.DataFrame({"age": [30.0, 40.0], "spend_g1": [1.0, np.nan], "gender": ["M", "F"],
                       "group": ["test", "control"], "response_att": [0, 1], ARM: ["test", "control"]})
    assert numeric_features(df, LENTA) == ["age", "spend_g1"]


def test_feature_matrix_imputes_adds_indicators_and_one_hot():
    df = pd.DataFrame({
        "recency": [1.0, 2.0, 3.0, 4.0],
        "history": [10.0, np.nan, 30.0, np.nan],
        "mens": [1, 1, 1, 1],                      # constant: dropped
        "womens": [0, 1, 0, 1],
        "newbie": [1, 0, 0, 1],
        "zip_code": ["Urban", "Rural", None, "Urban"],
        "channel": ["Web", "Phone", "Web", "Web"],
    })
    X, names = feature_matrix(df, HILLSTROM)
    assert not np.isnan(X).any()
    assert "mens" not in names
    hist = X[:, names.index("history")]
    assert hist.tolist() == [10.0, 20.0, 30.0, 20.0]  # missing -> column mean
    assert X[:, names.index("history__missing")].tolist() == [0, 1, 0, 1]
    zip_cols = [n for n in names if n.startswith("zip_code=")]
    assert len(zip_cols) == 2  # 3 levels incl. missing, first dropped
    assert "zip_code=__missing__" in zip_cols
    assert X.shape == (4, len(names))
