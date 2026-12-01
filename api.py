"""Standalone Starlette REST API exposing the trained academic ML pipeline."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from src.config import (
    BEST_MODEL_PATH,
    CLASS_LABELS,
    EDA_JSON_PATH,
    EVALUATION_JSON_PATH,
    FAIRNESS_JSON_PATH,
    MODEL_METADATA_PATH,
    MODEL_REGISTRY_PATH,
    TARGET_COL,
    TEST_HOLDOUT_CSV_PATH,
)
from src.inference import (
    load_model_metadata,
    load_trained_model,
    predict_batch,
    predict_student,
)
from src.monitoring import detect_batch_drift

_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = load_trained_model(BEST_MODEL_PATH)
    return _MODEL


def _read_json_safe(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


async def health(request: Request) -> JSONResponse:
    """Return service readiness, active model name, and Go/No-Go status."""
    metadata = load_model_metadata(MODEL_METADATA_PATH)
    return JSONResponse(
        {
            "status": "ok",
            "model_loaded": BEST_MODEL_PATH.exists(),
            "model_name": metadata.get("best_model_name"),
            "go_no_go": metadata.get("go_no_go"),
        }
    )


async def dashboard(request: Request) -> JSONResponse:
    """Return consolidated metadata, evaluation, fairness, EDA, and registry JSONs."""
    return JSONResponse(
        {
            "metadata": _read_json_safe(MODEL_METADATA_PATH, {}),
            "evaluation": _read_json_safe(EVALUATION_JSON_PATH, {}),
            "fairness": _read_json_safe(FAIRNESS_JSON_PATH, {}),
            "eda": _read_json_safe(EDA_JSON_PATH, {}),
            "registry": _read_json_safe(MODEL_REGISTRY_PATH, []),
        }
    )


async def predict_single_endpoint(request: Request) -> JSONResponse:
    """Run real Scikit-learn predict() and predict_proba() for one student."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"detail": "Cuerpo JSON inválido."}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"detail": "Se esperaba un objeto JSON con atributos del estudiante."}, status_code=400)

    try:
        model = _get_model()
        result = predict_student(payload, model=model, log_event=True)
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    return JSONResponse(result)


async def predict_batch_endpoint(request: Request) -> JSONResponse:
    """Score a CSV upload or the unseen test holdout and run drift monitoring."""
    content_type = request.headers.get("content-type", "")
    batch_df: pd.DataFrame | None = None

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            sep = str(form.get("sep") or ",")
            if upload is None:
                return JSONResponse({"detail": "Falta el archivo CSV en 'file'."}, status_code=400)
            raw_bytes = await upload.read()
            text = raw_bytes.decode("utf-8-sig")
            batch_df = pd.read_csv(io.StringIO(text), sep=sep)
        else:
            body = await request.json()
            if isinstance(body, dict) and body.get("use_holdout"):
                if not TEST_HOLDOUT_CSV_PATH.exists():
                    return JSONResponse(
                        {"detail": "No se encontró test_holdout.csv."},
                        status_code=404,
                    )
                batch_df = pd.read_csv(TEST_HOLDOUT_CSV_PATH)
            elif isinstance(body, dict) and isinstance(body.get("records"), list):
                batch_df = pd.DataFrame(body["records"])
            else:
                return JSONResponse(
                    {"detail": "Envíe {'use_holdout': true}, {'records': [...]} o multipart/form-data."},
                    status_code=400,
                )

        model = _get_model()
        scored_df = predict_batch(batch_df, model=model, log_event=True)
        drift_report = detect_batch_drift(batch_df)
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"detail": f"Error procesando lote: {exc}"}, status_code=400)

    counts = {
        label: int((scored_df["predicho_nivel"] == label).sum())
        for label in CLASS_LABELS
    }
    accuracy_if_labeled = None
    if TARGET_COL in scored_df.columns:
        accuracy_if_labeled = round(
            float((scored_df["predicho_nivel"] == scored_df[TARGET_COL]).mean()),
            4,
        )

    records = json.loads(scored_df.to_json(orient="records"))
    return JSONResponse(
        {
            "total": int(len(scored_df)),
            "counts": counts,
            "accuracy_if_labeled": accuracy_if_labeled,
            "drift": drift_report,
            "records": records,
        }
    )


def create_app() -> Starlette:
    """Create Starlette application with CORS enabled for Vercel frontend."""
    raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
    origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]

    app = Starlette(
        debug=False,
        routes=[
            Route("/api/health", health, methods=["GET"]),
            Route("/api/dashboard", dashboard, methods=["GET"]),
            Route("/api/predict", predict_single_endpoint, methods=["POST"]),
            Route("/api/predict/batch", predict_batch_endpoint, methods=["POST"]),
        ],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
