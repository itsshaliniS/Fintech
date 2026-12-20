from src.agents.risk_agent import run_batch_tool, run_model_tool
from src.database.operations import save_single_prediction
from src.prediction_types import PREDICTION_TYPES


async def run_prediction(
    prediction_type: str,
    features: dict,
    use_llm_router: bool = False,
) -> dict:
    if prediction_type not in PREDICTION_TYPES:
        raise ValueError(f"Unsupported prediction type: {prediction_type}")

    result = await run_model_tool(prediction_type, features, use_llm_router=use_llm_router)
    save_single_prediction(prediction_type, result)
    return result


async def run_batch_prediction(prediction_type: str, records: list[dict]) -> dict:
    if prediction_type not in PREDICTION_TYPES:
        raise ValueError(f"Unsupported prediction type: {prediction_type}")

    batch_result = await run_batch_tool(prediction_type, records)
    for item in batch_result.get("predictions", []):
        save_single_prediction(prediction_type, item)
    return batch_result
