"""Tests for feature engineering, drift monitoring, PII-free logging, and fairness."""

import json

import pandas as pd

from src.config import (
    DRIFT_BASELINE_PATH,
    FAIRNESS_JSON_PATH,
    RAW_DATA_POR,
    SENSITIVE_ATTRIBUTES,
    TEST_HOLDOUT_CSV_PATH,
)
from src.data_prep import (
    AcademicFeatureEngineer,
    load_raw_dataset,
    prepare_features_and_target,
)
from src.monitoring import detect_batch_drift, log_prediction_event


def test_academic_feature_engineer_full_and_early_warning():
    raw_df = load_raw_dataset(RAW_DATA_POR)
    X_full, _ = prepare_features_and_target(raw_df)
    eng_full = AcademicFeatureEngineer()
    transformed_full = eng_full.fit_transform(X_full)

    for col in ("total_alcohol", "parent_edu_avg", "absences_log", "grade_avg", "grade_trend"):
        assert col in transformed_full.columns

    X_early, _ = prepare_features_and_target(raw_df, excluded_features=["G1", "G2"])
    eng_early = AcademicFeatureEngineer()
    transformed_early = eng_early.fit_transform(X_early)

    for col in ("total_alcohol", "parent_edu_avg", "absences_log"):
        assert col in transformed_early.columns
    assert "grade_avg" not in transformed_early.columns
    assert "grade_trend" not in transformed_early.columns


def test_detect_batch_drift_ok_and_shifted():
    holdout = pd.read_csv(TEST_HOLDOUT_CSV_PATH)
    res_ok = detect_batch_drift(holdout, baseline_path=DRIFT_BASELINE_PATH)
    assert res_ok["status"] in {"OK", "WARNING"}

    shifted = holdout.copy()
    shifted["G1"] = 2
    shifted["G2"] = 2
    shifted["absences"] = 40
    res_drift = detect_batch_drift(shifted, baseline_path=DRIFT_BASELINE_PATH)
    assert res_drift["status"] == "DRIFT_DETECTED"
    assert "G1" in res_drift["drifted_features"]
    assert "G2" in res_drift["drifted_features"]


def test_log_prediction_event_writes_pii_free_jsonl(tmp_path):
    log_file = tmp_path / "prediction_logs.jsonl"
    event = log_prediction_event(
        mode="individual",
        n_records=1,
        predicted_counts={"Bajo": 1},
        model_name="LogisticRegression",
        log_path=log_file,
    )
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["mode"] == "individual"
    assert parsed["predicted_counts"] == {"Bajo": 1}
    assert set(parsed.keys()) == {
        "timestamp_utc",
        "mode",
        "n_records",
        "predicted_counts",
        "model_name",
    }
    assert event["model_name"] == "LogisticRegression"


def test_fairness_and_errors_report_structure():
    assert FAIRNESS_JSON_PATH.exists()
    report = json.loads(FAIRNESS_JSON_PATH.read_text(encoding="utf-8"))

    for attr in SENSITIVE_ATTRIBUTES:
        assert attr in report["subgroups"]
        assert "max_recall_bajo_gap" in report["subgroups"][attr]

    assert "false_negatives_bajo" in report
    assert report["go_no_go"]["status"] in {"GO", "CONDITIONAL_GO", "NO_GO"}
