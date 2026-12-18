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
    # Six rows with deliberately distinct columns (with fewer rows, 0/1 columns can
    # coincide and are then, correctly, removed as duplicates).
    df = pd.DataFrame({
        "recency": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "history": [10.0, np.nan, 30.0, np.nan, 50.0, 60.0],
        "mens": [1, 1, 1, 1, 1, 1],                  # constant: dropped
        "womens": [0, 1, 1, 0, 1, 0],
        "newbie": [1, 1, 0, 0, 0, 1],
        "zip_code": ["Urban", "Rural", None, "Urban", "Rural", "Urban"],
        "channel": ["Web", "Phone", "Web", "Web", "Phone", "Web"],
    })
    X, names = feature_matrix(df, HILLSTROM)
    assert not np.isnan(X).any()
    assert "mens" not in names
    assert X[:, names.index("history")].tolist() == [10.0, 37.5, 30.0, 37.5, 50.0, 60.0]  # missing -> mean
    assert X[:, names.index("history__missing")].tolist() == [0, 1, 0, 1, 0, 0]
    zip_cols = [n for n in names if n.startswith("zip_code=")]
    assert sorted(zip_cols) == ["zip_code=Urban", "zip_code=__missing__"]  # 3 levels, first dropped
    assert names.count("womens") == 1 and names.count("newbie") == 1
    assert X.shape == (6, len(names))


def test_feature_matrix_drops_duplicate_columns():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan], "b": [5.0, np.nan, 7.0, np.nan],
                       "gender": ["M", "F", "M", "F"], "response_att": [0, 1, 0, 1], ARM: ["test"] * 4})
    X, names = feature_matrix(df, LENTA)
    assert names.count("a__missing") == 1 and "b__missing" not in names  # identical indicator dropped
    assert X.shape[1] == len(names)


def test_feature_matrix_can_exclude_suspect_features():
    df = pd.DataFrame({"age": [30.0, 40.0, 50.0], "response_sms": [0.1, 0.9, np.nan],
                       "gender": ["M", "F", "M"], "response_att": [0, 1, 0], ARM: ["test", "control", "test"]})
    _, all_names = feature_matrix(df, LENTA)
    _, adj_names = feature_matrix(df, LENTA, exclude_suspect=True)
    assert "response_sms" in all_names and "response_sms__missing" in all_names
    assert not any(n.startswith("response_sms") for n in adj_names)
    assert "age" in adj_names
