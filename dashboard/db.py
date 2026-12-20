from sqlalchemy import func, select

from src.database.connection import SessionLocal
from src.database.models import Prediction, RiskReport, SinglePredictionRecord


def get_dashboard_metrics() -> dict[str, int]:
    db = SessionLocal()
    try:
        single_count = db.scalar(select(func.count(SinglePredictionRecord.id))) or 0
        report_count = db.scalar(select(func.count(RiskReport.id))) or 0
        fraud = (
            db.scalar(
                select(func.count(Prediction.id)).where(
                    Prediction.model_type == "fraud", Prediction.prediction == 1
                )
            )
            or 0
        )
        credit = (
            db.scalar(
                select(func.count(Prediction.id)).where(
                    Prediction.model_type == "credit_risk", Prediction.prediction == 1
                )
            )
            or 0
        )
        churn = (
            db.scalar(
                select(func.count(Prediction.id)).where(
                    Prediction.model_type == "churn", Prediction.prediction == 1
                )
            )
            or 0
        )
        return {
            "total_assessments": int(single_count + report_count),
            "fraud_detected": int(fraud),
            "credit_risk_cases": int(credit),
            "churn_predictions": int(churn),
        }
    finally:
        db.close()


def get_model_assessment_counts() -> dict[str, int]:
    db = SessionLocal()
    try:
        rows = db.execute(
            select(Prediction.model_type, func.count(Prediction.id)).group_by(
                Prediction.model_type
            )
        ).all()
        return {model_type: int(count) for model_type, count in rows}
    finally:
        db.close()


def get_prediction_history(limit: int = 100, model_type: str | None = None) -> dict:
    db = SessionLocal()
    try:
        single_query = select(
            SinglePredictionRecord.id,
            SinglePredictionRecord.created_at,
            SinglePredictionRecord.model_type,
            SinglePredictionRecord.result,
        )
        if model_type and model_type != "all":
            single_query = single_query.where(SinglePredictionRecord.model_type == model_type)
        single_predictions = db.execute(
            single_query.order_by(SinglePredictionRecord.created_at.desc()).limit(limit)
        ).all()

        combined_reports = db.execute(
            select(
                RiskReport.id,
                RiskReport.created_at,
                RiskReport.fraud_assessment,
                RiskReport.credit_risk_assessment,
                RiskReport.churn_assessment,
            )
            .order_by(RiskReport.created_at.desc())
            .limit(limit)
        ).all()

        return {
            "single_predictions": single_predictions,
            "combined_reports": combined_reports,
        }
    finally:
        db.close()
