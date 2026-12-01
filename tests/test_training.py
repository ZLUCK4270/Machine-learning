"""Tests for EDA generation, multi-model training, evaluation metrics, and artifacts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    CLASS_LABELS,
    COMPARISON_CSV_PATH,
    DRIFT_BASELINE_PATH,
    EDA_JSON_PATH,
    EVALUATION_JSON_PATH,
    FAIRNESS_JSON_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    TEST_HOLDOUT_CSV_PATH,
    UNSEEN_DEMO_CSV_PATH,
)
from src.eda import run_eda
from src.train import train_and_evaluate


def test_eda_generates_summary_and_all_figures():
    summary = run_eda()

    assert EDA_JSON_PATH.exists()
    assert summary["audit"]["rows"] == 649
    assert "outlier_analysis" in summary
    assert len(summary["categorical_chi2_tests"]) >= 5
    assert "secondary_dataset_mat_eda" in summary
    assert len(summary["figures"]) == 4
    for fig_path in summary["figures"]:
        path = Path(fig_path)
        assert path.exists()
        assert path.stat().st_size > 1000


def test_train_and_evaluate_compares_five_models_and_persists_artifacts(tmp_path, monkeypatch):
    temp_registry = tmp_path / "registry.json"
    monkeypatch.setattr("src.train.MODEL_REGISTRY_PATH", temp_registry)

    summary = train_and_evaluate()

    assert BEST_MODEL_PATH.exists()
    assert MODEL_METADATA_PATH.exists()
    assert COMPARISON_CSV_PATH.exists()
    assert EVALUATION_JSON_PATH.exists()
    assert FAIRNESS_JSON_PATH.exists()
    assert DRIFT_BASELINE_PATH.exists()
    assert temp_registry.exists()
    assert UNSEEN_DEMO_CSV_PATH.exists()
    assert TEST_HOLDOUT_CSV_PATH.exists()

    # 5 tuned classifiers compared
    assert len(summary["models"]) == 5
    assert summary["best_model_name"] in summary["models"]
    assert summary["train_rows"] == 519
    assert summary["test_rows"] == 130
    assert summary["go_no_go"]["status"] in {"GO", "CONDITIONAL_GO", "NO_GO"}

    for model_name, metrics in summary["models"].items():
        for key in (
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "recall_bajo",
            "roc_auc_ovr",
            "pr_auc_bajo",
            "brier_bajo",
            "pedagogical_cost",
            "best_params",
            "confusion_matrix",
        ):
            assert key in metrics, f"{key} missing in {model_name}"
        cm = np.array(metrics["confusion_matrix"])
        assert cm.shape == (3, 3)
        assert int(cm.sum()) == 130

    # Supplementary experiments populated
    assert len(summary["early_warning_without_g1_g2"]) == 5
    assert summary["secondary_dataset_mat"] is not None
    assert summary["secondary_dataset_mat"]["audit"]["rows"] == 395

    # Evaluation charts created (including ROC/PR)
    for fig_name in (
        "05_comparacion_modelos.png",
        "06_matrices_confusion.png",
        "07_importancia_caracteristicas.png",
        "08_curvas_roc_pr.png",
    ):
        assert (FIGURES_DIR / fig_name).exists()


def test_persisted_model_matches_recorded_test_metrics():
    model = joblib.load(BEST_MODEL_PATH)
    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    holdout = pd.read_csv(TEST_HOLDOUT_CSV_PATH)
    X_test = holdout[metadata["feature_columns"]]
    y_test = holdout[metadata["target_col"]]

    preds = model.predict(X_test)
    accuracy = float((preds == y_test.values).mean())
    assert abs(accuracy - metadata["best_model_metrics"]["accuracy"]) < 1e-3
    assert set(preds).issubset(set(CLASS_LABELS))
