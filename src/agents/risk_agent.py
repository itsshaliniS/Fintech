import asyncio
import json
import os
from typing import Any

import requests
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from src.prediction_types import PREDICTION_TYPES

MCP_SERVER_URL = os.getenv("RISK_MCP_URL", "http://127.0.0.1:9000/mcp")
OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://127.0.0.1:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_REQUEST_TIMEOUT = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "30"))


def select_prediction_tool(
    prediction_type: str,
    feature_names: list[str],
    tools: list[Any],
) -> str:
    """Ask local Ollama to match natural language or metadata to an MCP tool."""
    if prediction_type not in PREDICTION_TYPES:
        raise ValueError(f"Unsupported prediction type: {prediction_type}")

    available_tools = [
        {"name": tool.name, "description": tool.description or ""}
        for tool in tools
    ]
    if not available_tools:
        raise RuntimeError("The MCP server exposes no prediction tools.")

    expected_tool = PREDICTION_TYPES[prediction_type]["tool_name"]
    available_names = {tool["name"] for tool in available_tools}
    if expected_tool not in available_names:
        raise RuntimeError(f"The MCP server does not expose '{expected_tool}'.")

    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": OLLAMA_MODEL,
                "stream": False,
                "format": {
                    "type": "object",
                    "properties": {
                        "tool_name": {
                            "type": "string",
                            "enum": [tool["name"] for tool in available_tools],
                        }
                    },
                    "required": ["tool_name"],
                    "additionalProperties": False,
                },
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Choose exactly one MCP tool matching the prediction type "
                            "and feature names. Return JSON only."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "prediction_type": prediction_type,
                                "prediction_description": PREDICTION_TYPES[prediction_type][
                                    "description"
                                ],
                                "feature_names": feature_names,
                                "available_tools": available_tools,
                            }
                        ),
                    },
                ],
                "options": {"temperature": 0},
            },
            timeout=OLLAMA_REQUEST_TIMEOUT,
        )
    except requests.exceptions.Timeout as error:
        raise TimeoutError(
            f"Ollama did not respond within {OLLAMA_REQUEST_TIMEOUT} seconds."
        ) from error

    response.raise_for_status()
    selected_tool = json.loads(response.json()["message"]["content"])["tool_name"]

    if selected_tool not in available_names:
        raise ValueError(f"Ollama selected an unavailable MCP tool: {selected_tool}")
    if selected_tool != expected_tool:
        raise ValueError(
            f"Feature names do not match '{prediction_type}'. "
            f"Expected '{expected_tool}', got '{selected_tool}'."
        )
    return selected_tool


def explain_prediction(prediction_type: str, result: dict) -> str:
    """Summarize model output and top SHAP drivers using local Ollama."""
    if prediction_type not in PREDICTION_TYPES:
        raise ValueError(f"Unsupported prediction type: {prediction_type}")

    cfg = PREDICTION_TYPES[prediction_type]
    prob = float(result.get(cfg["probability_key"], 0.0))
    threshold = float(result.get("threshold", 0.5))
    drivers = result.get("top_drivers", [])

    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a concise financial risk analyst. In the input, "
                    "'risk_probability_percent' is always the predicted likelihood "
                    "of 'positive_event' (Fraud, Payment Difficulties, or Churn), "
                    "never the safe/negative class. Write 2-3 clear sentences "
                    "stating that probability, comparing it with 'threshold_percent', "
                    "noting the resulting classification, and citing the top drivers. "
                    "Use the exact percentage strings provided."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "model_type": cfg["label"],
                        "positive_event": cfg["positive_label"],
                        "risk_probability_percent": f"{prob:.2%}",
                        "threshold_percent": f"{threshold:.1%}",
                        "classification": result.get("classification"),
                        "top_drivers": drivers,
                    }
                ),
            },
        ],
        "options": {"temperature": 0.2},
    }
    response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=OLLAMA_REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def _exception_group_message(error: ExceptionGroup) -> str:
    messages = []
    for nested in error.exceptions:
        if isinstance(nested, ExceptionGroup):
            messages.append(_exception_group_message(nested))
        else:
            messages.append(f"{type(nested).__name__}: {nested}")
    return "; ".join(messages)


async def run_model_tool(
    prediction_type: str,
    features: dict,
    use_llm_router: bool = False,
) -> dict:
    if prediction_type not in PREDICTION_TYPES:
        raise ValueError(f"Unsupported prediction type: {prediction_type}")

    expected_tool = PREDICTION_TYPES[prediction_type]["tool_name"]

    try:
        async with streamable_http_client(MCP_SERVER_URL) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tool_name = expected_tool

                if use_llm_router:
                    available_tools = await session.list_tools()
                    tool_name = await asyncio.to_thread(
                        select_prediction_tool,
                        prediction_type,
                        sorted(features.keys()),
                        available_tools.tools,
                    )

                result = await session.call_tool(tool_name, {"features": features})
                if result.isError:
                    details = [
                        item.text for item in result.content if hasattr(item, "text")
                    ]
                    raise RuntimeError(
                        f"MCP tool '{tool_name}' failed: "
                        f"{'; '.join(details) or 'no error details returned'}"
                    )

                for item in result.content:
                    if hasattr(item, "text"):
                        return json.loads(item.text)

                raise ValueError(f"MCP tool '{tool_name}' returned no prediction.")
    except ExceptionGroup as error:
        raise RuntimeError(f"Prediction failed: {_exception_group_message(error)}") from error


async def run_batch_tool(prediction_type: str, records: list[dict]) -> dict:
    if prediction_type not in PREDICTION_TYPES:
        raise ValueError(f"Unsupported prediction type: {prediction_type}")

    try:
        async with streamable_http_client(MCP_SERVER_URL) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(
                    "predict_batch",
                    {"prediction_type": prediction_type, "records": records},
                )
                if result.isError:
                    details = [
                        item.text for item in result.content if hasattr(item, "text")
                    ]
                    raise RuntimeError("; ".join(details) or "Batch MCP tool failed.")
                for item in result.content:
                    if hasattr(item, "text"):
                        return json.loads(item.text)
                raise ValueError("Batch MCP tool returned no result.")
    except ExceptionGroup as error:
        raise RuntimeError(
            f"Batch prediction failed: {_exception_group_message(error)}"
        ) from error
