from src.database.connection import SessionLocal
from src.database.models import (
    Customer,
    ModelMetadata,
    Prediction,
    RiskReport,
    SinglePredictionRecord,
    Transaction,
)
from src.prediction_types import PREDICTION_TYPES


def save_single_prediction(model_type: str, result: dict) -> None:
    if model_type not in PREDICTION_TYPES:
        raise ValueError(f"Unsupported prediction type: {model_type}")

    db = SessionLocal()
    try:
        db.add(SinglePredictionRecord(model_type=model_type, result=result))
        config = PREDICTION_TYPES[model_type]
        db.add(
            Prediction(
                model_type=model_type,
                probability=result[config["probability_key"]],
                threshold=result["threshold"],
                prediction=result["prediction"],
                classification=result["classification"],
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def save_risk_assessment(
    transaction_data,
    credit_applicant_data,
    customer_data,
    fraud_result,
    credit_result,
    churn_result,
):
    db = SessionLocal()
    try:
        credit_customer = Customer(customer_type="credit_applicant")
        bank_customer = Customer(customer_type="bank_customer")
        transaction = Transaction(transaction_data=transaction_data)
        db.add_all([credit_customer, bank_customer, transaction])
        db.flush()

        db.add_all(
            [
                Prediction(
                    transaction_id=transaction.id,
                    model_type="fraud",
                    probability=fraud_result["fraud_probability"],
                    threshold=fraud_result["threshold"],
                    prediction=fraud_result["prediction"],
                    classification=fraud_result["classification"],
                ),
                Prediction(
                    customer_id=credit_customer.id,
                    model_type="credit_risk",
                    probability=credit_result["risk_probability"],
                    threshold=credit_result["threshold"],
                    prediction=credit_result["prediction"],
                    classification=credit_result["classification"],
                ),
                Prediction(
                    customer_id=bank_customer.id,
                    model_type="churn",
                    probability=churn_result["churn_probability"],
                    threshold=churn_result["threshold"],
                    prediction=churn_result["prediction"],
                    classification=churn_result["classification"],
                ),
            ]
        )

        db.add(
            RiskReport(
                fraud_assessment=fraud_result,
                credit_risk_assessment=credit_result,
                churn_assessment=churn_result,
            )
        )

        db.add_all(
            [
                ModelMetadata(
                    model_type="fraud",
                    model_name=fraud_result.get("model_name", "XGBoost"),
                    model_version=fraud_result.get("model_version", "1.0"),
                    threshold=fraud_result["threshold"],
                ),
                ModelMetadata(
                    model_type="credit_risk",
                    model_name=credit_result.get("model_name", "XGBoost"),
                    model_version=credit_result.get("model_version", "1.0"),
                    threshold=credit_result["threshold"],
                ),
                ModelMetadata(
                    model_type="churn",
                    model_name=churn_result.get("model_name", "XGBoost"),
                    model_version=churn_result.get("model_version", "1.0"),
                    threshold=churn_result["threshold"],
                ),
            ]
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
