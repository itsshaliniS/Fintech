PREDICTION_TYPES = {
    "fraud": {
        "label": "Fraud detection",
        "tool_name": "predict_fraud",
        "description": "Detects whether a financial transaction may be fraudulent.",
        "probability_key": "fraud_probability",
        "positive_label": "Fraud",
        "negative_label": "Legitimate",
        "sample_path": "data/sample_transaction.json",
        "model_path": "models/fraud_detection_model.joblib",
        "api_env": "FRAUD_API_URL",
        "default_api_url": "http://127.0.0.1:8000",
    },
    "credit_risk": {
        "label": "Credit risk",
        "tool_name": "predict_credit_risk",
        "description": "Estimates whether a loan applicant may face payment difficulties.",
        "probability_key": "risk_probability",
        "positive_label": "Payment Difficulties",
        "negative_label": "No Payment Difficulties",
        "sample_path": "data/sample_credit_applicant.json",
        "model_path": "models/credit_risk_model.joblib",
        "api_env": "CREDIT_API_URL",
        "default_api_url": "http://127.0.0.1:8001",
    },
    "churn": {
        "label": "Customer churn",
        "tool_name": "predict_churn",
        "description": "Estimates whether a bank customer may leave the service.",
        "probability_key": "churn_probability",
        "positive_label": "Churn",
        "negative_label": "No Churn",
        "sample_path": "data/sample_customer.json",
        "model_path": "models/customer_churn_model.joblib",
        "api_env": "CHURN_API_URL",
        "default_api_url": "http://127.0.0.1:8002",
    },
}


def normalize_prediction_features(data: dict) -> dict:
    """Unwrap the optional features object used by the fraud sample file."""
    features = data.get("features")
    if len(data) == 1 and isinstance(features, dict):
        return features
    return data
