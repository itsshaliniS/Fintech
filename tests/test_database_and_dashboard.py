import json
import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from dashboard.db import (
    get_dashboard_metrics,
    get_model_assessment_counts,
    get_prediction_history,
)
from src.database.connection import Base
from src.database.operations import save_single_prediction

APP_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


class DatabaseAndDashboardTests(unittest.TestCase):
    def test_metrics_and_history_queries_with_sqlite(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        try:
            with (
                patch("src.database.operations.SessionLocal", Session),
                patch("dashboard.db.SessionLocal", Session),
            ):
                save_single_prediction(
                    "fraud",
                    {
                        "fraud_probability": 0.91,
                        "threshold": 0.8,
                        "prediction": 1,
                        "classification": "Fraud",
                    },
                )
                save_single_prediction(
                    "churn",
                    {
                        "churn_probability": 0.15,
                        "threshold": 0.35,
                        "prediction": 0,
                        "classification": "No Churn",
                    },
                )

                metrics = get_dashboard_metrics()
                self.assertEqual(metrics["total_assessments"], 2)
                self.assertEqual(metrics["fraud_detected"], 1)
                self.assertEqual(metrics["churn_predictions"], 0)

                counts = get_model_assessment_counts()
                self.assertEqual(counts, {"fraud": 1, "churn": 1})

                fraud_only = get_prediction_history(model_type="fraud")
                self.assertEqual(len(fraud_only["single_predictions"]), 1)
        finally:
            engine.dispose()

    def test_streamlit_pages_render_and_run_prediction(self):
        st.cache_data.clear()
        mock_result = {
            "fraud_probability": 0.85,
            "threshold": 0.8,
            "prediction": 1,
            "classification": "Fraud",
            "top_drivers": [
                {"feature": "TransactionAmt", "impact": 0.42, "direction": "increases_risk"},
                {"feature": "card6", "impact": -0.15, "direction": "decreases_risk"},
            ],
        }

        with (
            patch(
                "dashboard.api.check_services_health",
                return_value=[
                    {
                        "Service": "Fraud detection API",
                        "Status": "Online",
                        "Endpoint": "http://127.0.0.1:8000",
                    }
                ],
            ),
            patch(
                "dashboard.db.get_dashboard_metrics",
                return_value={
                    "total_assessments": 3,
                    "fraud_detected": 1,
                    "credit_risk_cases": 1,
                    "churn_predictions": 0,
                },
            ),
            patch(
                "dashboard.db.get_model_assessment_counts",
                return_value={"fraud": 2, "credit_risk": 1},
            ),
            patch(
                "dashboard.db.get_prediction_history",
                return_value={"single_predictions": [], "combined_reports": []},
            ),
            patch(
                "dashboard.api.predict_selected_model",
                return_value=mock_result,
            ),
        ):
            at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.metric[0].value, "3")

            at.radio(key="navigation").set_value("Run prediction").run()
            self.assertFalse(at.exception)

            load_btn = [b for b in at.button if "Load sample" in b.label][0]
            load_btn.click().run()
            self.assertFalse(at.exception)
            self.assertIn("loaded_sample", at.session_state)

            run_btn = [b for b in at.button if b.label == "Run prediction"][0]
            run_btn.click().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.success)
            gauge_spec = json.loads(at.get("echarts_chart")[0].spec)
            self.assertNotIn("markLine", gauge_spec["series"][0])

            at.radio(key="navigation").set_value("Prediction history").run()
            self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
