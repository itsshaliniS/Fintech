import json

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.training.common import (
    DATA_DIR,
    MODELS_DIR,
    build_preprocessor,
    evaluate_binary,
    select_best_threshold,
)


def train() -> None:
    raw_dir = DATA_DIR / "raw" / "ieee-fraud-detection"
    tx = pd.read_csv(raw_dir / "train_transaction.csv")
    identity = pd.read_csv(raw_dir / "train_identity.csv")

    high_missing = tx.columns[tx.isnull().mean() > 0.80].tolist()
    tx = tx.drop(columns=high_missing)

    df = tx.merge(identity, on="TransactionID", how="left", validate="one_to_one")
    # Chronological split avoids leaking future transaction and card patterns.
    df = df.sort_values("TransactionDT").reset_index(drop=True)

    X = df.drop(columns=["isFraud", "TransactionID"])
    y = df["isFraud"]

    split_idx = int(len(df) * 0.80)
    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()

    scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())
    base_xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(num_cols, cat_cols)),
            ("classifier", CalibratedClassifierCV(base_xgb, method="isotonic", cv=3)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_val)[:, 1]
    threshold = select_best_threshold(y_val, y_prob)
    metrics = evaluate_binary(y_val, y_prob, threshold)
    print(f"Fraud validation metrics (threshold={threshold}): {metrics}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": pipeline,
            "threshold": threshold,
            "model_name": "XGBoost (Calibrated)",
            "input_features": X.columns.tolist(),
            "feature_names": X.columns.tolist(),
            "metrics": metrics,
        },
        MODELS_DIR / "fraud_detection_model.joblib",
    )

    sample_features = json.loads(X_val.iloc[[0]].to_json(orient="records"))[0]
    (DATA_DIR / "sample_transaction.json").write_text(
        json.dumps({"features": sample_features}, indent=4), encoding="utf-8"
    )


if __name__ == "__main__":
    train()
