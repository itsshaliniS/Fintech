import json

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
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
    df = pd.read_csv(DATA_DIR / "raw" / "archive (10)" / "Churn_Modelling.csv")
    X = df.drop(columns=["RowNumber", "CustomerId", "Surname", "Exited"])
    y = df["Exited"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()

    scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())
    base_xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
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
    print(f"Churn validation metrics (threshold={threshold}): {metrics}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": pipeline,
            "threshold": threshold,
            "model_name": "XGBoost (Calibrated)",
            "feature_names": X.columns.tolist(),
            "target": "Exited",
            "positive_label": "Churn",
            "metrics": metrics,
        },
        MODELS_DIR / "customer_churn_model.joblib",
    )

    sample = X_val.iloc[0].to_dict()
    (DATA_DIR / "sample_customer.json").write_text(
        json.dumps(sample, indent=4), encoding="utf-8"
    )


if __name__ == "__main__":
    train()
