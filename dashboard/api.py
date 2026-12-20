import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from sqlalchemy import text

from src.agents.orchestrator import run_batch_prediction, run_prediction
from src.agents.risk_agent import MCP_SERVER_URL, OLLAMA_CHAT_URL, explain_prediction
from src.database.connection import get_engine
from src.prediction_types import PREDICTION_TYPES, normalize_prediction_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def predict_selected_model(
    prediction_type: str,
    features: dict,
    use_llm_router: bool = False,
) -> dict:
    return asyncio.run(
        run_prediction(prediction_type, features, use_llm_router=use_llm_router)
    )


def predict_batch_model(prediction_type: str, records: list[dict]) -> dict:
    return asyncio.run(run_batch_prediction(prediction_type, records))


def generate_analyst_summary(prediction_type: str, result: dict) -> str:
    return explain_prediction(prediction_type, result)


def load_sample_features(prediction_type: str) -> dict:
    sample_path = PROJECT_ROOT / PREDICTION_TYPES[prediction_type]["sample_path"]
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    return normalize_prediction_features(raw)


def _probe_http(name: str, check_url: str, display_url: str) -> dict[str, str]:
    try:
        resp = httpx.get(check_url, timeout=0.6)
        state = "Online" if resp.status_code < 500 else f"HTTP {resp.status_code}"
    except httpx.HTTPError:
        state = "Offline"
    return {"Service": name, "Status": state, "Endpoint": display_url}


def _probe_db() -> dict[str, str]:
    db_url = os.getenv("DATABASE_URL", "")
    name = "SQLite" if db_url.startswith("sqlite") else "PostgreSQL"
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        state = "Online"
    except Exception:
        state = "Offline"
    return {"Service": name, "Status": state, "Endpoint": "DATABASE_URL"}


def check_services_health() -> list[dict[str, str]]:
    targets = []
    for cfg in PREDICTION_TYPES.values():
        base = os.getenv(cfg["api_env"], cfg["default_api_url"]).rstrip("/")
        targets.append((f"{cfg['label']} API", f"{base}/health", base))

    mcp_base = MCP_SERVER_URL.rsplit("/", 1)[0]
    targets.append(("MCP server", MCP_SERVER_URL, mcp_base))

    ollama_base = OLLAMA_CHAT_URL.rsplit("/api/", 1)[0]
    targets.append(("Ollama (optional)", f"{ollama_base}/api/tags", ollama_base))

    with ThreadPoolExecutor(max_workers=6) as pool:
        http_futures = [pool.submit(_probe_http, *t) for t in targets]
        db_future = pool.submit(_probe_db)
        results = [f.result() for f in http_futures]
        results.append(db_future.result())
    return results
