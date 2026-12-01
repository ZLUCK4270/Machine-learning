"""Tests for data loading, schema validation, anti-leakage, and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from src.config import (
    CATEGORICAL_FEATURES,
    CLASS_LABELS,
    FEATURE_COLUMNS,
    FINAL_GRADE_COL,
    NUMERIC_FEATURES,
    RAW_DATA_MAT,
    RAW_DATA_POR,
    TARGET_COL,
)
from src.data_prep import (
    audit_dataset,
    build_preprocessor,
    grade_to_performance_level,
    load_raw_dataset,
    prepare_features_and_target,
    split_dataset,
)


def test_load_raw_dataset_por_and_mat():
    df_por = load_raw_dataset(RAW_DATA_POR)
    df_mat = load_raw_dataset(RAW_DATA_MAT)

    assert df_por.shape == (649, 33)
    assert df_mat.shape == (395, 33)
    assert set(FEATURE_COLUMNS + [FINAL_GRADE_COL]).issubset(df_por.columns)


@pytest.mark.parametrize(
    ("grade", "expected"),
    [
        (0, "Bajo"),
        (9, "Bajo"),
        (10, "Medio"),
        (13, "Medio"),
        (14, "Alto"),
        (20, "Alto"),
    ],
)
def test_grade_to_performance_level_boundaries(grade, expected):
    assert grade_to_performance_level(grade) == expected


@pytest.mark.parametrize("invalid_grade", [np.nan, -1, 21])
def test_grade_to_performance_level_rejects_invalid(invalid_grade):
    with pytest.raises(ValueError):
        grade_to_performance_level(invalid_grade)


def test_prepare_features_prevents_data_leakage():
    df = load_raw_dataset(RAW_DATA_POR)
    X, y = prepare_features_and_target(df)

    assert FINAL_GRADE_COL not in X.columns
    assert TARGET_COL not in X.columns
    assert list(X.columns) == FEATURE_COLUMNS
    assert set(y.unique()) == set(CLASS_LABELS)

    X_early, _ = prepare_features_and_target(df, excluded_features=["G1", "G2"])
    assert "G1" not in X_early.columns
    assert "G2" not in X_early.columns
    assert len(X_early.columns) == len(FEATURE_COLUMNS) - 2


def test_audit_dataset_metrics():
    df = load_raw_dataset(RAW_DATA_POR)
    audit = audit_dataset(df)

    assert audit["rows"] == 649
    assert audit["total_nulls"] == 0
    assert audit["duplicate_rows"] == 0
    assert sum(audit["target_counts"].values()) == 649


def test_split_dataset_stratified_and_disjoint(tmp_path, monkeypatch):
    df = load_raw_dataset(RAW_DATA_POR)
    X, y = prepare_features_and_target(df)

    holdout_file = tmp_path / "test_holdout.csv"
    monkeypatch.setattr("src.data_prep.PROCESSED_DIR", tmp_path)
    monkeypatch.setattr("src.data_prep.TEST_HOLDOUT_CSV_PATH", holdout_file)

    X_train, X_test, y_train, y_test = split_dataset(X, y, save_holdout=True)

    assert len(X_train) + len(X_test) == len(X)
    assert len(X_test) == 130
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert holdout_file.exists()

    saved = pd.read_csv(holdout_file)
    assert FINAL_GRADE_COL not in saved.columns
    assert TARGET_COL in saved.columns

    for label in CLASS_LABELS:
        train_prop = (y_train == label).mean()
        test_prop = (y_test == label).mean()
        assert abs(train_prop - test_prop) < 0.02


def test_preprocessor_handles_missing_and_unseen_categories():
    df = load_raw_dataset(RAW_DATA_POR)
    X, _ = prepare_features_and_target(df)
    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    preprocessor.fit(X)

    edge_row = X.iloc[[0]].copy()
    edge_row["absences"] = np.nan
    edge_row["Mjob"] = "unseen_category"

    transformed = preprocessor.transform(edge_row)
    assert not np.isnan(transformed).any()
    assert transformed.shape[0] == 1
