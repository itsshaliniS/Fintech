import hmac
import logging
import os
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from src.prediction_types import PREDICTION_TYPES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("fintech.serving")


class PredictionRequest(BaseModel):
    features: dict[str, Any]


class BatchPredictionRequest(BaseModel):
    records: list[dict[str, Any]]


def _verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("FINTECH_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def _load_artifact(model_path: Path) -> dict[str, Any]:
    # Suppress legacy pickle notice when loading joblib files exported on older XGBoost.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        artifact = joblib.load(model_path)

    booster_file = artifact.get("booster_file")
    if booster_file:
        booster_path = PROJECT_ROOT / booster_file
        if booster_path.exists():
            clf = xgb.XGBClassifier()
            clf.load_model(booster_path)
            if "preprocessor" in artifact:
                artifact["model"] = clf
            elif hasattr(artifact.get("model"), "named_steps"):
                artifact["model"].named_steps["classifier"] = clf
    return artifact


def _extract_preprocessor_and_xgb(artifact: dict[str, Any]):
    model = artifact["model"]
    preprocessor = artifact.get("preprocessor")
    estimator = model

    if preprocessor is None and hasattr(model, "named_steps"):
        preprocessor = model.named_steps.get("preprocessor")
        estimator = model.named_steps.get("classifier", model)

    # Unwrap CalibratedClassifierCV to reach an underlying XGBoost estimator for TreeSHAP.
    if hasattr(estimator, "calibrated_classifiers_") and estimator.calibrated_classifiers_:
        estimator = estimator.calibrated_classifiers_[0].estimator

    return preprocessor, estimator


def _match_input_feature(encoded_name: str, input_features: list[str]) -> str:
    clean = encoded_name.split("__", 1)[-1]
    if clean in input_features:
        return clean
    matches = [f for f in input_features if clean.startswith(f"{f}_")]
    return max(matches, key=len) if matches else clean


def _compute_top_drivers(
    artifact: dict[str, Any],
    input_df: pd.DataFrame,
    input_features: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    try:
        preprocessor, estimator = _extract_preprocessor_and_xgb(artifact)
        if not hasattr(estimator, "get_booster"):
            return []

        transformed = preprocessor.transform(input_df) if preprocessor is not None else input_df
        booster = estimator.get_booster()
        contribs = booster.predict(xgb.DMatrix(transformed), pred_contribs=True)[0][:-1]

        if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
            encoded_names = list(preprocessor.get_feature_names_out())
        else:
            encoded_names = list(input_features)

        grouped: dict[str, float] = {}
        for enc_name, val in zip(encoded_names, contribs):
            orig = _match_input_feature(str(enc_name), input_features)
            grouped[orig] = grouped.get(orig, 0.0) + float(val)

        ranked = sorted(grouped.items(), key=lambda item: abs(item[1]), reverse=True)[:top_k]
        return [
            {
                "feature": name,
                "impact": round(val, 4),
                "direction": "increases_risk" if val >= 0 else "decreases_risk",
            }
            for name, val in ranked
        ]
    except Exception:
        return []


def _validate_and_align(
    records: list[dict[str, Any]],
    expected_features: list[str],
) -> pd.DataFrame:
    if not records:
        raise HTTPException(status_code=400, detail="At least one feature record is required.")

    expected_set = set(expected_features)
    for idx, rec in enumerate(records):
        keys = set(rec.keys())
        missing = sorted(expected_set - keys)
        unexpected = sorted(keys - expected_set)
        if missing or unexpected:
            raise HTTPException(
                status_code=400,
                detail={
                    "record_index": idx,
                    "missing_features": missing,
                    "unexpected_features": unexpected,
                },
            )

    return pd.DataFrame(records)[expected_features]


def _predict_probabilities(artifact: dict[str, Any], input_df: pd.DataFrame) -> np.ndarray:
    model = artifact["model"]
    preprocessor = artifact.get("preprocessor")
    data = preprocessor.transform(input_df) if preprocessor is not None else input_df
    return model.predict_proba(data)[:, 1]


def create_prediction_app(model_type: str) -> FastAPI:
    if model_type not in PREDICTION_TYPES:
        raise ValueError(f"Unsupported model type: {model_type}")

    config = PREDICTION_TYPES[model_type]
    artifact = _load_artifact(PROJECT_ROOT / config["model_path"])
    expected_features: list[str] = list(
        artifact.get("input_features") or artifact["feature_names"]
    )
    threshold = float(artifact["threshold"])
    model_name = str(artifact.get("model_name", "XGBoost"))
    prob_key = config["probability_key"]

    app = FastAPI(
        title=f"{config['label']} API",
        description=config["description"],
        version="2.0.0",
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        req_id = uuid.uuid4().hex[:8]
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "req_id=%s method=%s path=%s status=%s duration_ms=%.1f",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.get("/health")
    def health():
        return {
            "status": "healthy",
            "model_type": model_type,
            "model": model_name,
            "model_loaded": artifact.get("model") is not None,
            "threshold": threshold,
        }

    @app.get("/ready")
    def ready():
        if artifact.get("model") is None:
            raise HTTPException(status_code=503, detail="Model artifact is not loaded.")
        return {"status": "ready", "model_type": model_type}

    @app.post("/predict", dependencies=[Depends(_verify_api_key)])
    def predict(request: PredictionRequest):
        input_df = _validate_and_align([request.features], expected_features)
        try:
            probability = float(_predict_probabilities(artifact, input_df)[0])
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

        prediction = int(probability >= threshold)
        label = config["positive_label"] if prediction == 1 else config["negative_label"]
        return {
            prob_key: round(probability, 4),
            "threshold": threshold,
            "prediction": prediction,
            "classification": label,
            "top_drivers": _compute_top_drivers(artifact, input_df, expected_features),
        }

    @app.post("/predict-batch", dependencies=[Depends(_verify_api_key)])
    def predict_batch(request: BatchPredictionRequest):
        input_df = _validate_and_align(request.records, expected_features)
        try:
            probabilities = _predict_probabilities(artifact, input_df)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Batch inference failed: {exc}") from exc

        results = []
        for prob in probabilities:
            p = float(prob)
            pred = int(p >= threshold)
            results.append(
                {
                    prob_key: round(p, 4),
                    "threshold": threshold,
                    "prediction": pred,
                    "classification": (
                        config["positive_label"] if pred == 1 else config["negative_label"]
                    ),
                }
            )
        return {"count": len(results), "predictions": results}

    return app
