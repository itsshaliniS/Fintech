import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.api import (
    generate_analyst_summary,
    load_sample_features,
    predict_batch_model,
    predict_selected_model,
)
from dashboard.db import (
    get_dashboard_metrics,
    get_prediction_history,
)
from src.prediction_types import PREDICTION_TYPES, normalize_prediction_features

st.set_page_config(
    page_title="FinTech risk intelligence",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=15)
def cached_metrics():
    return get_dashboard_metrics()


def read_json_upload(uploaded_file) -> dict | list:
    try:
        data = json.load(uploaded_file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Uploaded file is not valid JSON: {exc}") from exc
    if not isinstance(data, (dict, list)):
        raise ValueError("Uploaded JSON must be an object or a list of objects.")
    return data


def read_batch_upload(uploaded_file) -> list[dict]:
    if uploaded_file.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded_file)
        return df.where(pd.notna(df), None).to_dict(orient="records")

    data = read_json_upload(uploaded_file)
    if isinstance(data, dict):
        return [normalize_prediction_features(data)]
    return [normalize_prediction_features(item) for item in data]


def render_gauge(title: str, probability: float, threshold: float) -> None:
    prob_frac = max(0.0, min(float(probability), 1.0))
    thresh_frac = max(0.0, min(float(threshold), 1.0))
    prob_pct = round(prob_frac * 100, 2)
    color = "#ef4444" if prob_frac >= thresh_frac else "#22c55e"

    if thresh_frac <= 0:
        axis_colors = [[1, "#5c2329"]]
    elif thresh_frac >= 1:
        axis_colors = [[1, "#224a38"]]
    else:
        axis_colors = [[round(thresh_frac, 4), "#224a38"], [1, "#5c2329"]]

    option = {
        "series": [
            {
                "type": "gauge",
                "startAngle": 180,
                "endAngle": 0,
                "min": 0,
                "max": 100,
                "progress": {"show": True, "width": 16, "itemStyle": {"color": color}},
                "axisLine": {"lineStyle": {"width": 16, "color": axis_colors}},
                "pointer": {"show": False},
                "axisTick": {"show": False},
                "splitLine": {"length": 6, "lineStyle": {"color": "#64748b"}},
                "axisLabel": {"distance": 18, "color": "#94a3b8", "fontSize": 11},
                "title": {"offsetCenter": [0, "-18%"], "color": "#cbd5e1", "fontSize": 14},
                "detail": {
                    "valueAnimation": True,
                    "offsetCenter": [0, "10%"],
                    "fontSize": 28,
                    "color": "#f8fafc",
                    "formatter": "{value}%",
                },
                "data": [{"value": prob_pct, "name": title}],
            }
        ]
    }
    st.echarts_chart(
        option,
        height=240,
        alt=f"{title} probability gauge showing {prob_pct}% against {threshold:.1%} threshold",
    )
    st.caption(f"Decision threshold: {threshold:.1%} (green zone below, red zone above)")


def render_drivers_chart(drivers: list[dict]) -> None:
    if not drivers:
        return
    df = pd.DataFrame(drivers).sort_values("impact", key=lambda s: s.abs())
    option = {
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": df[["feature", "impact"]]},
        "grid": {"left": 140, "right": 24, "top": 16, "bottom": 28},
        "xAxis": {"type": "value", "name": "SHAP impact"},
        "yAxis": {"type": "category"},
        "series": [
            {
                "type": "bar",
                "encode": {"x": "impact", "y": "feature"},
            }
        ],
    }
    st.subheader("Top feature drivers")
    st.echarts_chart(
        option,
        height=240,
        alt="Horizontal bar chart of top positive and negative SHAP feature contributions",
    )


def show_prediction_result(result: dict, config: dict) -> None:
    probability = float(result[config["probability_key"]])
    threshold = float(result["threshold"])
    prediction = int(result["prediction"])
    classification = result.get(
        "classification",
        config["positive_label"] if prediction == 1 else config["negative_label"],
    )

    left, right = st.columns([1.1, 1])
    with left:
        st.metric("Risk probability", f"{probability:.2%}", border=True)
        st.metric("Decision", classification, border=True)
        st.caption(f"Predicted class: {prediction} · Threshold: {threshold:.2%}")
    with right:
        render_gauge(config["label"], probability, threshold)

    drivers = result.get("top_drivers", [])
    if drivers:
        render_drivers_chart(drivers)


def get_row_value(row, key: str, index: int):
    try:
        return row[key]
    except (TypeError, KeyError, IndexError):
        return row[index]


PAGES = ["Overview", "Run prediction", "Prediction history"]

with st.sidebar:
    st.markdown("## :material/account_balance: FinTech AI")
    st.caption("Risk intelligence platform")
    st.divider()
    page = st.radio("Navigation", PAGES, key="navigation")
    st.divider()
    st.markdown("**Models**")
    st.caption("Fraud detection · XGBoost")
    st.caption("Credit risk · XGBoost")
    st.caption("Customer churn · XGBoost")
    st.divider()
    st.caption("FastAPI · MCP · PostgreSQL · Streamlit")


if page == "Overview":
    st.title("FinTech risk intelligence")
    st.write(
        "Score transaction fraud, loan default risk, and bank customer churn "
        "through unified FastAPI endpoints, an async MCP server, and PostgreSQL."
    )

    col_refresh, _ = st.columns([1, 4])
    if col_refresh.button("Refresh metrics", icon=":material/refresh:"):
        cached_metrics.clear()

    try:
        metrics = cached_metrics()
        with st.container(horizontal=True):
            st.metric("Total assessments", metrics["total_assessments"], border=True)
            st.metric("Fraud flagged", metrics["fraud_detected"], border=True)
            st.metric("Credit risk flagged", metrics["credit_risk_cases"], border=True)
            st.metric("Churn flagged", metrics["churn_predictions"], border=True)
    except Exception:
        st.info(
            "Database metrics are unavailable right now. Start PostgreSQL and configure "
            "DATABASE_URL to track live predictions.",
            title="Database offline",
        )

    st.subheader("Available models")
    for cfg in PREDICTION_TYPES.values():
        with st.container(border=True):
            st.markdown(f"**{cfg['label']}**")
            st.write(cfg["description"])


elif page == "Run prediction":
    st.title("Run prediction")

    prediction_type = st.segmented_control(
        "Prediction type",
        options=list(PREDICTION_TYPES),
        default="fraud",
        format_func=lambda v: PREDICTION_TYPES[v]["label"],
        key="selected_model_type",
    )
    if prediction_type is None:
        prediction_type = "fraud"

    config = PREDICTION_TYPES[prediction_type]
    st.caption(config["description"])

    input_mode = st.segmented_control(
        "Input mode",
        options=["Single JSON", "Batch JSON / CSV"],
        default="Single JSON",
        key="input_mode",
    )

    if input_mode == "Single JSON":
        col_upload, col_sample = st.columns([3, 1], vertical_alignment="bottom")
        uploaded_file = col_upload.file_uploader(
            "Upload feature JSON",
            type=["json"],
            key="single_json_upload",
        )
        if col_sample.button(
            "Load sample",
            icon=":material/dataset:",
            width="stretch",
        ):
            st.session_state["loaded_sample"] = {
                "type": prediction_type,
                "features": load_sample_features(prediction_type),
            }
            st.session_state.pop("prediction_result", None)
            st.session_state.pop("analyst_summary", None)

        features = None
        if uploaded_file is not None:
            raw = read_json_upload(uploaded_file)
            if not isinstance(raw, dict):
                st.error("Single mode expects a JSON object.")
            else:
                features = normalize_prediction_features(raw)
        elif (
            st.session_state.get("loaded_sample", {}).get("type") == prediction_type
        ):
            features = st.session_state["loaded_sample"]["features"]

        if features is not None:
            with st.expander("Review input features"):
                st.json(features)

            if st.button("Run prediction", type="primary", icon=":material/play_arrow:"):
                st.session_state.pop("analyst_summary", None)
                try:
                    with st.spinner("Running model via MCP..."):
                        result = predict_selected_model(prediction_type, features)
                    st.session_state["prediction_result"] = result
                    st.session_state["prediction_result_type"] = prediction_type
                    cached_metrics.clear()
                    st.success("Prediction completed and saved.")
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

        result = st.session_state.get("prediction_result")
        if result and st.session_state.get("prediction_result_type") == prediction_type:
            st.divider()
            show_prediction_result(result, config)

            if st.button("Explain with local AI", icon=":material/smart_toy:"):
                try:
                    with st.spinner("Generating analyst summary..."):
                        st.session_state["analyst_summary"] = generate_analyst_summary(
                            prediction_type, result
                        )
                except Exception as exc:
                    st.warning(f"Ollama summary unavailable: {exc}")

            if summary := st.session_state.get("analyst_summary"):
                st.info(summary, title="Analyst summary")

            with st.expander("View complete response"):
                st.json(result)

    else:
        batch_file = st.file_uploader(
            "Upload batch JSON array or CSV",
            type=["json", "csv"],
            key="batch_upload",
        )
        if batch_file is not None:
            try:
                records = read_batch_upload(batch_file)
                st.caption(f"Loaded {len(records)} record(s)")
                st.dataframe(
                    pd.DataFrame(records[:10]),
                    alt="Preview of uploaded batch feature records",
                )
                if st.button("Run batch prediction", type="primary"):
                    with st.spinner("Scoring batch via MCP..."):
                        batch_out = predict_batch_model(prediction_type, records)
                    preds_df = pd.DataFrame(batch_out.get("predictions", []))
                    st.session_state["batch_results"] = preds_df
                    cached_metrics.clear()
                    st.success(f"Scored {len(preds_df)} record(s).")
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")

        if isinstance(st.session_state.get("batch_results"), pd.DataFrame):
            preds_df = st.session_state["batch_results"]
            st.dataframe(preds_df, alt="Batch prediction results table")
            st.download_button(
                "Download results CSV",
                data=preds_df.to_csv(index=False),
                file_name=f"{prediction_type}_predictions.csv",
                mime="text/csv",
            )


elif page == "Prediction history":
    st.title("Prediction history")

    col_filter, col_btn = st.columns([3, 1], vertical_alignment="bottom")
    model_filter = col_filter.segmented_control(
        "Filter by model",
        options=["all", *PREDICTION_TYPES.keys()],
        default="all",
        format_func=lambda v: "All" if v == "all" else PREDICTION_TYPES[v]["label"],
        key="history_filter",
    )
    if col_btn.button("Refresh", icon=":material/refresh:", width="stretch"):
        st.rerun()

    try:
        history = get_prediction_history(limit=100, model_type=model_filter)
        single_predictions = history["single_predictions"]
        combined_reports = history["combined_reports"]

        if not single_predictions and not combined_reports:
            st.info("No saved predictions found.")
        else:
            if single_predictions:
                summary_rows = []
                for row in single_predictions:
                    mtype = get_row_value(row, "model_type", 2)
                    res = get_row_value(row, "result", 3) or {}
                    prob_key = PREDICTION_TYPES.get(mtype, {}).get("probability_key", "")
                    summary_rows.append(
                        {
                            "ID": get_row_value(row, "id", 0),
                            "Timestamp": get_row_value(row, "created_at", 1),
                            "Model": PREDICTION_TYPES.get(mtype, {"label": mtype})["label"],
                            "Probability": res.get(prob_key),
                            "Decision": res.get("classification"),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(summary_rows),
                    hide_index=True,
                    alt="Summary table of recent model predictions",
                )

                for row in single_predictions[:25]:
                    pid = get_row_value(row, "id", 0)
                    ts = get_row_value(row, "created_at", 1)
                    mtype = get_row_value(row, "model_type", 2)
                    res = get_row_value(row, "result", 3)
                    label = PREDICTION_TYPES.get(mtype, {"label": mtype})["label"]
                    with st.expander(f"{label} · #{pid} · {ts}"):
                        st.json(res)

            for row in combined_reports:
                rid = get_row_value(row, "id", 0)
                ts = get_row_value(row, "created_at", 1)
                with st.expander(f"Combined assessment #{rid} · {ts}"):
                    st.markdown("**Fraud detection**")
                    st.json(get_row_value(row, "fraud_assessment", 2))
                    st.markdown("**Credit risk**")
                    st.json(get_row_value(row, "credit_risk_assessment", 3))
                    st.markdown("**Customer churn**")
                    st.json(get_row_value(row, "churn_assessment", 4))
    except Exception as exc:
        st.error(f"Could not load prediction history from PostgreSQL: {exc}")
