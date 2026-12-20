import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests
from sqlalchemy import create_engine, inspect

from src.agents.risk_agent import (
    OLLAMA_REQUEST_TIMEOUT,
    _exception_group_message,
    explain_prediction,
    select_prediction_tool,
)
from src.database.connection import Base
from src.database.models import Prediction, SinglePredictionRecord
from src.database.operations import save_single_prediction
from src.prediction_types import normalize_prediction_features


class PredictionRoutingTests(unittest.TestCase):
    def setUp(self):
        self.tools = [
            SimpleNamespace(name="predict_fraud", description="Predict fraud."),
            SimpleNamespace(name="predict_credit_risk", description="Predict credit risk."),
            SimpleNamespace(name="predict_churn", description="Predict churn."),
        ]

    @patch("src.agents.risk_agent.requests.post")
    def test_selector_uses_metadata_and_returns_matching_tool(self, post):
        response = Mock()
        response.json.return_value = {
            "message": {"content": json.dumps({"tool_name": "predict_churn"})}
        }
        post.return_value = response

        selected = select_prediction_tool(
            "churn",
            ["Age", "Balance", "CreditScore"],
            self.tools,
        )

        self.assertEqual(selected, "predict_churn")
        request_payload = post.call_args.kwargs["json"]
        prompt = json.loads(request_payload["messages"][1]["content"])
        self.assertEqual(prompt["feature_names"], ["Age", "Balance", "CreditScore"])
        self.assertNotIn("feature_values", prompt)

    @patch("src.agents.risk_agent.requests.post")
    def test_selector_rejects_mismatched_tool(self, post):
        response = Mock()
        response.json.return_value = {
            "message": {"content": json.dumps({"tool_name": "predict_fraud"})}
        }
        post.return_value = response

        with self.assertRaisesRegex(ValueError, "do not match"):
            select_prediction_tool("churn", ["Age", "Balance"], self.tools)

    @patch("src.agents.risk_agent.requests.post")
    def test_selector_reports_timeout(self, post):
        post.side_effect = requests.exceptions.ReadTimeout("timed out")

        with self.assertRaisesRegex(TimeoutError, "did not respond"):
            select_prediction_tool("churn", ["Age", "Balance"], self.tools)

        self.assertEqual(post.call_args.kwargs["timeout"], OLLAMA_REQUEST_TIMEOUT)

    @patch("src.agents.risk_agent.requests.post")
    def test_explain_prediction_sends_score_and_drivers_only(self, post):
        response = Mock()
        response.json.return_value = {"message": {"content": "Low churn risk."}}
        post.return_value = response

        summary = explain_prediction(
            "churn",
            {
                "churn_probability": 0.12,
                "threshold": 0.35,
                "prediction": 0,
                "classification": "No Churn",
                "top_drivers": [{"feature": "Age", "impact": -0.5}],
            },
        )
        self.assertEqual(summary, "Low churn risk.")
        body = json.loads(post.call_args.kwargs["json"]["messages"][1]["content"])
        self.assertIn("top_drivers", body)
        self.assertEqual(body["risk_probability_percent"], "12.00%")
        self.assertEqual(body["threshold_percent"], "35.0%")
        self.assertEqual(body["positive_event"], "Churn")

    def test_exception_group_message_includes_nested_error(self):
        error = ExceptionGroup(
            "outer",
            [ExceptionGroup("inner", [RuntimeError("prediction API returned 422")])],
        )
        self.assertEqual(
            _exception_group_message(error),
            "RuntimeError: prediction API returned 422",
        )

    def test_normalizes_wrapped_feature_object(self):
        features = {"Age": 36}
        self.assertEqual(normalize_prediction_features({"features": features}), features)

    def test_keeps_regular_feature_dict_unchanged(self):
        data = {"Age": 36, "Balance": 125.0}
        self.assertIs(normalize_prediction_features(data), data)

    def test_single_prediction_table_is_created(self):
        engine = create_engine("sqlite:///:memory:")
        try:
            Base.metadata.create_all(engine)
            self.assertIn("single_predictions", inspect(engine).get_table_names())
        finally:
            engine.dispose()

    @patch("src.database.operations.SessionLocal")
    def test_saves_single_result_and_prediction(self, session_local):
        db = session_local.return_value
        result = {
            "churn_probability": 0.4,
            "threshold": 0.5,
            "prediction": 0,
            "classification": "No Churn",
        }

        save_single_prediction("churn", result)

        records = [call.args[0] for call in db.add.call_args_list]
        self.assertIsInstance(records[0], SinglePredictionRecord)
        self.assertEqual(records[0].result, result)
        self.assertIsInstance(records[1], Prediction)
        self.assertEqual(records[1].model_type, "churn")
        self.assertEqual(records[1].probability, 0.4)
        db.commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
