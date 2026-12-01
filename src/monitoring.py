"""Production monitoring: data drift detection and privacy-safe prediction logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    DRIFT_BASELINE_PATH,
    NUMERIC_FEATURES,
    PREDICTION_LOG_PATH,
)

CRITICAL_DRIFT_FEATURES = {"G1", "G2", "absences", "failures"}


def compute_drift_baseline(X_train: pd.DataFrame) -> dict:
    """Compute reference feature distributions from the training split."""
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in NUMERIC_FEATURES:
        if col not in X_train.columns:
            continue
        series = pd.to_numeric(X_train[col], errors="coerce").dropna()
        if series.empty:
            continue
        numeric_stats[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(max(float(series.std(ddof=0)), 1e-6), 4),
            "median": round(float(series.median()), 4),
            "q25": round(float(series.quantile(0.25)), 4),
            "q75": round(float(series.quantile(0.75)), 4),
        }

    categorical_stats: dict[str, dict[str, float]] = {}
    for col in CATEGORICAL_FEATURES:
        if col not in X_train.columns:
            continue
        series = X_train[col].astype("string").str.strip().dropna()
        if series.empty:
            continue
        probs = series.value_counts(normalize=True)
        categorical_stats[col] = {str(k): round(float(v), 4) for k, v in probs.items()}

    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(X_train)),
        "numeric": numeric_stats,
        "categorical": categorical_stats,
    }


def save_drift_baseline(
    X_train: pd.DataFrame,
    path: Path | None = None,
) -> dict:
    """Persist training distribution baseline JSON for batch drift checks."""
    baseline = compute_drift_baseline(X_train)
    out_path = Path(path) if path is not None else DRIFT_BASELINE_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(baseline, fh, indent=2, ensure_ascii=False)
    return baseline


def detect_batch_drift(
    batch_df: pd.DataFrame,
    baseline_path: Path | None = None,
    z_threshold: float = 0.5,
    tvd_threshold: float = 0.20,
) -> dict:
    """Compare incoming batch feature distributions against the training baseline."""
    path = Path(baseline_path) if baseline_path is not None else DRIFT_BASELINE_PATH
    if not path.exists():
        return {
            "status": "UNAVAILABLE",
            "n_records": int(len(batch_df)),
            "drifted_features": [],
            "numeric_shifts": {},
            "categorical_tvd": {},
            "recommendation": "Ejecute `python -m src.train` para generar la línea base de drift.",
        }

    with open(path, "r", encoding="utf-8") as fh:
        baseline = json.load(fh)

    numeric_shifts: dict[str, float] = {}
    categorical_tvd: dict[str, float] = {}
    drifted_features: list[str] = []

    for col, ref in baseline.get("numeric", {}).items():
        if col not in batch_df.columns:
            continue
        series = pd.to_numeric(batch_df[col], errors="coerce").dropna()
        if series.empty:
            continue
        denom = max(float(ref["std"]), 1e-6)
        z_shift = abs(float(series.mean()) - float(ref["mean"])) / denom
        z_rounded = round(z_shift, 4)
        numeric_shifts[col] = z_rounded
        if z_rounded >= z_threshold:
            drifted_features.append(col)

    for col, ref_dist in baseline.get("categorical", {}).items():
        if col not in batch_df.columns:
            continue
        series = batch_df[col].astype("string").str.strip().dropna()
        if series.empty:
            continue
        batch_dist = series.value_counts(normalize=True).to_dict()
        keys = set(ref_dist.keys()) | {str(k) for k in batch_dist.keys()}
        tvd = 0.5 * sum(
            abs(float(batch_dist.get(k, 0.0)) - float(ref_dist.get(k, 0.0)))
            for k in keys
        )
        tvd_rounded = round(tvd, 4)
        categorical_tvd[col] = tvd_rounded
        if tvd_rounded >= tvd_threshold:
            drifted_features.append(col)

    has_critical = any(feat in CRITICAL_DRIFT_FEATURES for feat in drifted_features)
    if len(drifted_features) >= 3 or has_critical:
        status = "DRIFT_DETECTED"
        recommendation = (
            "Se detectó desplazamiento significativo respecto al entrenamiento. "
            "Revise la cohorte y programe recalibración/reentrenamiento cuando cierre el periodo."
        )
    elif len(drifted_features) >= 1:
        status = "WARNING"
        recommendation = (
            "Desplazamiento leve en variables secundarias. Monitoree los próximos lotes."
        )
    else:
        status = "OK"
        recommendation = "Distribución alineada con la línea base de entrenamiento."

    return {
        "status": status,
        "n_records": int(len(batch_df)),
        "drifted_features": sorted(drifted_features),
        "numeric_shifts": numeric_shifts,
        "categorical_tvd": categorical_tvd,
        "recommendation": recommendation,
    }


def log_prediction_event(
    mode: str,
    n_records: int,
    predicted_counts: dict[str, int],
    model_name: str,
    log_path: Path | None = None,
) -> dict:
    """Append an aggregated, PII-free inference telemetry event as JSONL."""
    event = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "n_records": int(n_records),
        "predicted_counts": {str(k): int(v) for k, v in predicted_counts.items()},
        "model_name": str(model_name),
    }
    out_path = Path(log_path) if log_path is not None else PREDICTION_LOG_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event
