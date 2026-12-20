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


def _aggregate_auxiliary_tables(raw_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    bureau = pd.read_csv(raw_dir / "bureau.csv")
    bureau_agg = bureau.groupby("SK_ID_CURR").agg(
        BUREAU_LOAN_COUNT=("SK_ID_BUREAU", "count"),
        BUREAU_ACTIVE_COUNT=("CREDIT_ACTIVE", lambda s: (s == "Active").sum()),
        BUREAU_OVERDUE_SUM=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        BUREAU_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
    )

    prev = pd.read_csv(raw_dir / "previous_application.csv")
    prev_agg = prev.groupby("SK_ID_CURR").agg(
        PREV_APP_COUNT=("SK_ID_PREV", "count"),
        PREV_APPROVED_RATE=("NAME_CONTRACT_STATUS", lambda s: (s == "Approved").mean()),
        PREV_CREDIT_MEAN=("AMT_CREDIT", "mean"),
    )
    return bureau_agg, prev_agg


def train(include_relational: bool = True) -> None:
    raw_dir = DATA_DIR / "raw" / "home-credit-default-risk"
    df = pd.read_csv(raw_dir / "application_train.csv")

    if include_relational:
        bureau_agg, prev_agg = _aggregate_auxiliary_tables(raw_dir)
        df = df.merge(bureau_agg, on="SK_ID_CURR", how="left")
        df = df.merge(prev_agg, on="SK_ID_CURR", how="left")

    X = df.drop(columns=["TARGET", "SK_ID_CURR"])
    y = df["TARGET"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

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
    print(f"Credit risk validation metrics (threshold={threshold}): {metrics}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": pipeline,
            "threshold": threshold,
            "model_name": "XGBoost (Calibrated)",
            "feature_names": X.columns.tolist(),
            "target": "TARGET",
            "positive_class": "Payment Difficulties",
            "metrics": metrics,
        },
        MODELS_DIR / "credit_risk_model.joblib",
    )

    sample = json.loads(X_val.iloc[[0]].to_json(orient="records"))[0]
    (DATA_DIR / "sample_credit_applicant.json").write_text(
        json.dumps(sample, indent=4), encoding="utf-8"
    )


if __name__ == "__main__":
    train()
