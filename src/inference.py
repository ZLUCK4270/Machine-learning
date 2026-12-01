"""Model loading, single-student inference, batch scoring, and pedagogical guidance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    CLASS_LABELS,
    DEFAULT_STUDENT_RECORD,
    FEATURE_COLUMNS,
    FINAL_GRADE_COL,
    MODEL_METADATA_PATH,
    NUMERIC_FEATURES,
    TARGET_COL,
)
from src.monitoring import log_prediction_event


def load_trained_model(model_path: Path = BEST_MODEL_PATH) -> Pipeline:
    """Load the persisted Scikit-learn pipeline via joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.train` first."
        )
    return joblib.load(path)


def load_model_metadata(metadata_path: Path = MODEL_METADATA_PATH) -> dict:
    """Load persisted training metadata JSON if available."""
    path = Path(metadata_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_student_dataframe(student_data: dict[str, Any]) -> pd.DataFrame:
    """Normalize a single student payload into a single-row feature DataFrame."""
    merged = {**DEFAULT_STUDENT_RECORD, **student_data}
    # Never allow target or final grade columns into inference features
    merged.pop(FINAL_GRADE_COL, None)
    merged.pop(TARGET_COL, None)

    row = {col: merged.get(col) for col in FEATURE_COLUMNS}
    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("string").str.strip()
    return df


def build_pedagogical_recommendations(
    predicted_level: str,
    student_data: dict[str, Any],
) -> list[str]:
    """Generate non-punitive pedagogical support suggestions aligned to the prediction."""
    notes: list[str] = []
    if predicted_level == "Bajo":
        notes.append(
            "Priorizar tutoría académica temprana y diagnóstico individual de contenidos."
        )
        notes.append(
            "Coordinar entrevista de orientación con el estudiante y su tutor/familia para identificar barreras."
        )
    elif predicted_level == "Medio":
        notes.append(
            "Mantener seguimiento quincenal de evaluaciones parciales y hábitos de estudio."
        )
        notes.append(
            "Reforzar áreas con menor desempeño mediante talleres o ejercicios guiados."
        )
    else:
        notes.append(
            "Desempeño proyectado satisfactorio: fomentar retos académicos y participación activa."
        )

    absences = student_data.get("absences")
    if absences is not None and float(absences) >= 8:
        notes.append(
            "Se registran ausencias elevadas: verificar causas de inasistencia y plan de recuperación."
        )

    failures = student_data.get("failures")
    if failures is not None and float(failures) >= 1:
        notes.append(
            "Historial de reprobaciones previas: ofrecer acompañamiento continuo en conceptos base."
        )

    studytime = student_data.get("studytime")
    if studytime is not None and float(studytime) == 1:
        notes.append(
            "Tiempo de estudio semanal menor a 2 horas: sugerir planificación estructurada de estudio."
        )

    return notes


def predict_student(
    student_data: dict[str, Any],
    model: Pipeline | None = None,
    log_event: bool = False,
) -> dict[str, Any]:
    """Predict performance class and probabilities for a single student via Scikit-learn."""
    pipeline = model if model is not None else load_trained_model()
    input_df = build_student_dataframe(student_data)

    predicted_level = str(pipeline.predict(input_df)[0])
    proba_array = pipeline.predict_proba(input_df)[0]
    raw_probs = {
        str(cls): round(float(prob), 4)
        for cls, prob in zip(pipeline.classes_, proba_array)
    }
    ordered_probs = {label: raw_probs.get(label, 0.0) for label in CLASS_LABELS}
    confidence = round(float(np.max(proba_array)), 4)

    if log_event:
        model_name = type(pipeline.named_steps.get("classifier", pipeline)).__name__
        log_prediction_event(
            mode="individual",
            n_records=1,
            predicted_counts={predicted_level: 1},
            model_name=model_name,
        )

    return {
        "predicted_level": predicted_level,
        "probabilities": ordered_probs,
        "confidence": confidence,
        "recommendations": build_pedagogical_recommendations(predicted_level, student_data),
    }


def predict_batch(
    df: pd.DataFrame,
    model: Pipeline | None = None,
    log_event: bool = False,
) -> pd.DataFrame:
    """Predict performance level and probabilities for a DataFrame of students."""
    pipeline = model if model is not None else load_trained_model()

    missing_cols = sorted(set(FEATURE_COLUMNS) - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required feature columns for batch prediction: {missing_cols}")

    X_batch = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        X_batch[col] = pd.to_numeric(X_batch[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        X_batch[col] = X_batch[col].astype("string").str.strip()

    preds = pipeline.predict(X_batch)
    probs = pipeline.predict_proba(X_batch)
    class_to_idx = {str(cls): idx for idx, cls in enumerate(pipeline.classes_)}

    output = df.copy()
    output["predicho_nivel"] = preds
    for label in CLASS_LABELS:
        idx = class_to_idx.get(label)
        output[f"prob_{label}"] = np.round(probs[:, idx], 4) if idx is not None else 0.0
    output["confianza"] = np.round(np.max(probs, axis=1), 4)

    if log_event:
        counts = {label: int((preds == label).sum()) for label in CLASS_LABELS}
        model_name = type(pipeline.named_steps.get("classifier", pipeline)).__name__
        log_prediction_event(
            mode="batch",
            n_records=len(output),
            predicted_counts=counts,
            model_name=model_name,
        )

    return output
