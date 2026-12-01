"""Data loading, auditing, anti-leakage target construction, and preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CLASS_LABELS,
    FINAL_GRADE_COL,
    LOW_GRADE_UPPER_BOUND,
    MID_GRADE_UPPER_BOUND,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DATA_POR,
    TARGET_COL,
    TEST_HOLDOUT_CSV_PATH,
    TEST_SIZE,
)


def grade_to_performance_level(grade: float | int) -> str:
    """Map a numeric final grade (0-20 scale) to Bajo, Medio, or Alto."""
    if pd.isna(grade):
        raise ValueError("Final grade G3 cannot be NaN when deriving target label.")
    numeric_grade = float(grade)
    if numeric_grade < 0 or numeric_grade > 20:
        raise ValueError(f"Final grade {numeric_grade} is outside expected [0, 20] range.")
    if numeric_grade <= LOW_GRADE_UPPER_BOUND:
        return "Bajo"
    if numeric_grade <= MID_GRADE_UPPER_BOUND:
        return "Medio"
    return "Alto"


def load_raw_dataset(path: Path = RAW_DATA_POR) -> pd.DataFrame:
    """Load the semicolon-delimited student dataset and validate required schema."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df = pd.read_csv(csv_path, sep=";")
    expected_cols = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [FINAL_GRADE_COL])
    missing_cols = sorted(expected_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    cleaned = df.copy()
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].astype("string").str.strip()
    for col in NUMERIC_FEATURES + [FINAL_GRADE_COL]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    return cleaned


def add_performance_target(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the categorical target column derived from G3."""
    if FINAL_GRADE_COL not in df.columns:
        raise ValueError(f"Cannot derive '{TARGET_COL}' without '{FINAL_GRADE_COL}'.")
    labeled = df.copy()
    labeled[TARGET_COL] = labeled[FINAL_GRADE_COL].apply(grade_to_performance_level)
    return labeled


def audit_dataset(df: pd.DataFrame) -> dict:
    """Compute data-quality and distribution metrics for documentation and checks."""
    labeled = add_performance_target(df) if TARGET_COL not in df.columns else df.copy()
    null_counts = {col: int(cnt) for col, cnt in labeled.isnull().sum().items()}
    class_counts = {
        label: int((labeled[TARGET_COL] == label).sum())
        for label in CLASS_LABELS
    }
    total_rows = len(labeled)
    class_pct = {
        label: round((count / total_rows) * 100, 2) if total_rows else 0.0
        for label, count in class_counts.items()
    }
    return {
        "rows": int(total_rows),
        "columns": int(labeled.shape[1]),
        "total_nulls": int(sum(null_counts.values())),
        "nulls_by_column": null_counts,
        "duplicate_rows": int(df.duplicated().sum()),
        "target_counts": class_counts,
        "target_percentages": class_pct,
        "g3_stats": {
            "min": float(labeled[FINAL_GRADE_COL].min()),
            "max": float(labeled[FINAL_GRADE_COL].max()),
            "mean": round(float(labeled[FINAL_GRADE_COL].mean()), 2),
            "median": float(labeled[FINAL_GRADE_COL].median()),
            "std": round(float(labeled[FINAL_GRADE_COL].std()), 2),
        },
    }


def prepare_features_and_target(
    df: pd.DataFrame,
    excluded_features: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build feature matrix X without G3 (anti-leakage) and target series y."""
    labeled = add_performance_target(df)
    excluded = set(excluded_features or [])
    excluded.update({FINAL_GRADE_COL, TARGET_COL})

    feature_cols = [
        col for col in (NUMERIC_FEATURES + CATEGORICAL_FEATURES) if col not in excluded
    ]
    X = labeled[feature_cols].copy()
    y = labeled[TARGET_COL].copy()

    assert FINAL_GRADE_COL not in X.columns, "Data leakage detected: G3 in features!"
    assert TARGET_COL not in X.columns, "Data leakage detected: target in features!"
    return X, y


def get_engineered_numeric_columns(numeric_cols: list[str] | None = None) -> list[str]:
    """Return raw numeric columns plus engineered numeric features."""
    base = list(numeric_cols) if numeric_cols is not None else list(NUMERIC_FEATURES)
    engineered = ["total_alcohol", "parent_edu_avg", "absences_log"]
    if "G1" in base and "G2" in base:
        engineered.extend(["grade_avg", "grade_trend"])
    return base + engineered


class AcademicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain feature engineering transformer safe for leakage-free Pipelines."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        """Record whether partial period grades are available in the input schema."""
        self.has_partial_grades_ = "G1" in X.columns and "G2" in X.columns
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of X enriched with derived academic and behavioral features."""
        df = X.copy()
        dalc = pd.to_numeric(df["Dalc"], errors="coerce")
        walc = pd.to_numeric(df["Walc"], errors="coerce")
        medu = pd.to_numeric(df["Medu"], errors="coerce")
        fedu = pd.to_numeric(df["Fedu"], errors="coerce")
        absences = pd.to_numeric(df["absences"], errors="coerce").clip(lower=0)

        df["total_alcohol"] = dalc + walc
        df["parent_edu_avg"] = (medu + fedu) / 2.0
        df["absences_log"] = np.log1p(absences)

        if getattr(self, "has_partial_grades_", "G1" in df.columns and "G2" in df.columns):
            g1 = pd.to_numeric(df["G1"], errors="coerce")
            g2 = pd.to_numeric(df["G2"], errors="coerce")
            df["grade_avg"] = (g1 + g2) / 2.0
            df["grade_trend"] = g2 - g1

        return df


def build_preprocessor(
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Create a leakage-safe preprocessing ColumnTransformer."""
    num_cols = list(numeric_cols) if numeric_cols is not None else list(NUMERIC_FEATURES)
    cat_cols = (
        list(categorical_cols)
        if categorical_cols is not None
        else list(CATEGORICAL_FEATURES)
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_holdout: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split; optionally persists unseen holdout CSV."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    if save_holdout:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        holdout = X_test.copy()
        holdout[TARGET_COL] = y_test.values
        holdout.to_csv(TEST_HOLDOUT_CSV_PATH, index=False)

    return X_train, X_test, y_train, y_test
