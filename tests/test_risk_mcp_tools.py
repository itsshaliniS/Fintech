import unittest
from unittest.mock import AsyncMock, patch

from src.risk_mcp.server import (
    predict_batch,
    predict_churn,
    predict_credit_risk,
    predict_fraud,
)


class RiskMCPToolTests(unittest.IsolatedAsyncioTestCase):
    @patch("src.risk_mcp.server._call_prediction_api", new_callable=AsyncMock)
    async def test_fraud_tool_forwards_features(self, call_api):
        features = {"TransactionAmt": 10.0}
        await predict_fraud(features)
        call_api.assert_awaited_once_with(
            "http://127.0.0.1:8000/predict",
            {"features": features},
        )

    @patch("src.risk_mcp.server._call_prediction_api", new_callable=AsyncMock)
    async def test_credit_tool_forwards_features(self, call_api):
        features = {"AMT_CREDIT": 500.0}
        await predict_credit_risk(features)
        call_api.assert_awaited_once_with(
            "http://127.0.0.1:8001/predict",
            {"features": features},
        )

    @patch("src.risk_mcp.server._call_prediction_api", new_callable=AsyncMock)
    async def test_churn_tool_forwards_features(self, call_api):
        features = {"Age": 36}
        await predict_churn(features)
        call_api.assert_awaited_once_with(
            "http://127.0.0.1:8002/predict",
            {"features": features},
        )

    @patch("src.risk_mcp.server._call_prediction_api", new_callable=AsyncMock)
    async def test_batch_tool_forwards_records(self, call_api):
        records = [{"Age": 36}, {"Age": 42}]
        await predict_batch("churn", records)
        call_api.assert_awaited_once_with(
            "http://127.0.0.1:8002/predict-batch",
            {"records": records},
        )


if __name__ == "__main__":
    unittest.main()
