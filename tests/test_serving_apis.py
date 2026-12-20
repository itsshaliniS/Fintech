import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.churn_api.main import app as churn_app
from src.credit_api.main import app as credit_app
from src.fraud_api.main import app as fraud_app
from src.prediction_types import PREDICTION_TYPES, normalize_prediction_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ServingAPITests(unittest.TestCase):
    APPS = {
        "fraud": fraud_app,
        "credit_risk": credit_app,
        "churn": churn_app,
    }

    def _load_sample(self, model_type: str) -> dict:
        path = PROJECT_ROOT / PREDICTION_TYPES[model_type]["sample_path"]
        return normalize_prediction_features(json.loads(path.read_text(encoding="utf-8")))

    def test_health_and_ready_endpoints(self):
        for model_type, app in self.APPS.items():
            client = TestClient(app)
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["model_type"], model_type)
            self.assertTrue(health.json()["model_loaded"])
            self.assertIn("X-Request-ID", health.headers)

            ready = client.get("/ready")
            self.assertEqual(ready.status_code, 200)
            self.assertEqual(ready.json()["status"], "ready")

    def test_predict_and_batch_for_all_models(self):
        for model_type, app in self.APPS.items():
            client = TestClient(app)
            sample = self._load_sample(model_type)
            prob_key = PREDICTION_TYPES[model_type]["probability_key"]

            resp = client.post("/predict", json={"features": sample})
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            body = resp.json()
            self.assertIn(prob_key, body)
            self.assertIn(body["prediction"], (0, 1))
            self.assertIsInstance(body["top_drivers"], list)
            self.assertGreater(len(body["top_drivers"]), 0)

            batch = client.post("/predict-batch", json={"records": [sample, sample]})
            self.assertEqual(batch.status_code, 200, msg=batch.text)
            self.assertEqual(batch.json()["count"], 2)

    def test_rejects_missing_and_unexpected_features(self):
        client = TestClient(churn_app)
        sample = self._load_sample("churn")
        sample.pop("Age")
        sample["UnknownCol"] = 123

        resp = client.post("/predict", json={"features": sample})
        self.assertEqual(resp.status_code, 400)
        detail = resp.json()["detail"]
        self.assertIn("Age", detail["missing_features"])
        self.assertIn("UnknownCol", detail["unexpected_features"])

    def test_enforces_optional_api_key(self):
        client = TestClient(churn_app)
        sample = self._load_sample("churn")

        with patch.dict(os.environ, {"FINTECH_API_KEY": "secret-token"}):
            unauth = client.post("/predict", json={"features": sample})
            self.assertEqual(unauth.status_code, 401)

            auth = client.post(
                "/predict",
                json={"features": sample},
                headers={"X-API-Key": "secret-token"},
            )
            self.assertEqual(auth.status_code, 200)


if __name__ == "__main__":
    unittest.main()
