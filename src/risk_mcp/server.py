import os

import httpx
from mcp.server.fastmcp import FastMCP

from src.prediction_types import PREDICTION_TYPES

mcp = FastMCP(
    "FinTech Risk Prediction MCP Server",
    host=os.getenv("MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("MCP_PORT", "9000")),
)


def _api_base(model_type: str) -> str:
    cfg = PREDICTION_TYPES[model_type]
    return os.getenv(cfg["api_env"], cfg["default_api_url"]).rstrip("/")


async def _call_prediction_api(url: str, payload: dict) -> dict:
    headers = {}
    api_key = os.getenv("FINTECH_API_KEY", "").strip()
    if api_key:
        headers["X-API-Key"] = api_key

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise RuntimeError(f"Prediction API request failed: {error}") from error
        return response.json()


@mcp.tool()
async def predict_fraud(features: dict) -> dict:
    """Predict transaction fraud from transaction features."""
    return await _call_prediction_api(f"{_api_base('fraud')}/predict", {"features": features})


@mcp.tool()
async def predict_credit_risk(features: dict) -> dict:
    """Predict credit risk from loan applicant features."""
    return await _call_prediction_api(
        f"{_api_base('credit_risk')}/predict", {"features": features}
    )


@mcp.tool()
async def predict_churn(features: dict) -> dict:
    """Predict customer churn from customer features."""
    return await _call_prediction_api(f"{_api_base('churn')}/predict", {"features": features})


@mcp.tool()
async def predict_batch(prediction_type: str, records: list[dict]) -> dict:
    """Score multiple feature records for a given prediction type."""
    if prediction_type not in PREDICTION_TYPES:
        raise ValueError(f"Unsupported prediction type: {prediction_type}")
    return await _call_prediction_api(
        f"{_api_base(prediction_type)}/predict-batch", {"records": records}
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
