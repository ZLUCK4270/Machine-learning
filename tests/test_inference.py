"""Tests for single-student inference, batch scoring, edge cases, and anti-leakage."""

import numpy as np
import pandas as pd
import pytest

from src.config import (
    CLASS_LABELS,
    DEFAULT_STUDENT_RECORD,
    FEATURE_COLUMNS,
    FINAL_GRADE_COL,
    TARGET_COL,
    TEST_HOLDOUT_CSV_PATH,
)
from src.inference import (
    build_student_dataframe,
    load_trained_model,
    predict_batch,
    predict_student,
)


def test_build_student_dataframe_strips_leakage_columns():
    payload = {
        **DEFAULT_STUDENT_RECORD,
        FINAL_GRADE_COL: 20,
        TARGET_COL: "Alto",
    }
    df = build_student_dataframe(payload)
    assert list(df.columns) == FEATURE_COLUMNS
    assert FINAL_GRADE_COL not in df.columns
    assert TARGET_COL not in df.columns


def test_predict_student_on_unseen_holdout_records():
    model = load_trained_model()
    holdout = pd.read_csv(TEST_HOLDOUT_CSV_PATH)

    for _, row in holdout.head(15).iterrows():
        payload = row[FEATURE_COLUMNS].to_dict()
        result = predict_student(payload, model=model)

        assert result["predicted_level"] in CLASS_LABELS
        probs = result["probabilities"]
        assert set(probs.keys()) == set(CLASS_LABELS)
        assert all(0.0 <= p <= 1.0 for p in probs.values())
        assert abs(sum(probs.values()) - 1.0) < 0.01
        assert len(result["recommendations"]) >= 1


def test_predict_student_risk_vs_high_profiles():
    model = load_trained_model()

    at_risk = {
        **DEFAULT_STUDENT_RECORD,
        "G1": 6,
        "G2": 6,
        "failures": 2,
        "absences": 18,
        "studytime": 1,
        "higher": "no",
    }
    res_risk = predict_student(at_risk, model=model)
    assert res_risk["predicted_level"] == "Bajo"
    assert any("ausencias" in rec.lower() for rec in res_risk["recommendations"])
    assert any("reprobaciones" in rec.lower() for rec in res_risk["recommendations"])

    high_perf = {
        **DEFAULT_STUDENT_RECORD,
        "G1": 17,
        "G2": 18,
        "failures": 0,
        "absences": 0,
        "studytime": 4,
        "higher": "yes",
    }
    res_high = predict_student(high_perf, model=model)
    assert res_high["predicted_level"] == "Alto"


def test_predict_student_handles_missing_optional_values():
    model = load_trained_model()
    partial_input = {
        "G1": 12,
        "G2": 12,
        "absences": np.nan,
        "Mjob": "unknown_job",
    }
    result = predict_student(partial_input, model=model)
    assert result["predicted_level"] in CLASS_LABELS


def test_predict_batch_scores_holdout_and_validates_schema():
    model = load_trained_model()
    holdout = pd.read_csv(TEST_HOLDOUT_CSV_PATH)

    scored = predict_batch(holdout, model=model)
    assert len(scored) == len(holdout)
    assert "predicho_nivel" in scored.columns
    assert {"prob_Bajo", "prob_Medio", "prob_Alto", "confianza"}.issubset(scored.columns)
    assert set(scored["predicho_nivel"]).issubset(set(CLASS_LABELS))

    broken_df = holdout.drop(columns=["G1"])
    with pytest.raises(ValueError, match="Missing required feature columns"):
        predict_batch(broken_df, model=model)
