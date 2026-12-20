# FinTech Risk Prediction

A financial risk prediction project built around three everyday banking problems: spotting fraudulent transactions, estimating loan default risk, and flagging customers likely to churn.

Each model is served behind its own FastAPI app (sharing one serving module so validation and outputs stay consistent), wired together through an async MCP server, saved to PostgreSQL, and exposed through a Streamlit dashboard. There's also optional local Ollama support if you want short plain-English analyst notes on a prediction or want an LLM to verify tool routing.

It's a prototype/portfolio project — not meant for real lending or fraud decisions on its own.

## What's in here

The three models:

- **Fraud detection** (`src/fraud_api/`) — predicts whether a transaction looks fraudulent using 378 features (from the IEEE-CIS Fraud Detection dataset). Current model artifact: `XGBoost`, decision threshold `0.80`.
- **Credit risk** (`src/credit_api/`) — predicts whether a loan applicant is likely to have payment difficulties using 120 features (from the Home Credit Default Risk dataset). Current model artifact: `XGBoost`, decision threshold `0.65`.
- **Customer churn** (`src/churn_api/`) — predicts whether a bank customer is likely to leave using 10 features (from the bank churn modelling dataset). Retrained with the new pipeline as `XGBoost (Calibrated)` using isotonic calibration, threshold `0.35`.

Saved validation metrics currently embedded in the churn model artifact:
- ROC-AUC: `0.8628`
- PR-AUC: `0.7153`
- Brier score: `0.1001`
- Precision: `0.6560` | Recall: `0.6044` | F1: `0.6292`

*(The fraud and credit artifacts are still the earlier serialized models and don't store validation metrics inside the `.joblib` file yet. You can retrain them with the scripts in `src/training/` if you have the raw Kaggle CSVs locally.)*

## How it fits together

```mermaid
flowchart LR
    UI["Streamlit Dashboard\n(dashboard/app.py)"] --> Bridge["dashboard/api.py"]
    UI --> DBRead["dashboard/db.py"]
    Bridge --> Orch["src/agents/orchestrator.py"]
    Orch --> Agent["src/agents/risk_agent.py"]
    Orch --> DBWrite["src/database/operations.py"]
    Agent -->|"Streamable HTTP (MCP)"| MCP["src/risk_mcp/server.py"]
    MCP -->|"async httpx + X-API-Key"| APIs["FastAPI model services\n(src/serving.py)"]
    APIs --> Models["models/*.joblib"]
    DBRead --> DB[("PostgreSQL")]
    DBWrite --> DB
```

A quick walkthrough of what happens when you run a prediction from the dashboard:

1. You upload a JSON file (or click **Load sample** to use one of the files in `data/`) or upload a CSV/JSON batch.
2. `dashboard/api.py` passes the request to `src/agents/orchestrator.py`.
3. `src/agents/risk_agent.py` opens an MCP session to `src/risk_mcp/server.py` over Streamable HTTP and calls the matching tool (`predict_fraud`, `predict_credit_risk`, `predict_churn`, or `predict_batch`).
   - By default it routes directly to the right tool. If you toggle Ollama routing on, it asks a local LLM to verify the feature names match the tool before calling it.
4. The MCP server forwards the payload asynchronously (with `httpx`) to the matching FastAPI service.
5. `src/serving.py` checks that no features are missing or unexpected, aligns the columns, runs the model, and computes the top 5 feature drivers using XGBoost's native TreeSHAP (`pred_contribs=True`). For one-hot encoded categorical columns, it groups contributions back to the original input feature name.
6. The result is saved to PostgreSQL (`single_predictions` and `predictions` tables) and rendered in the dashboard with a gauge chart, SHAP drivers bar chart, and an optional Ollama-generated summary.

## Project layout

```text
FinTech/
├── dashboard/
│   ├── app.py              # 3-page Streamlit UI (Overview, Run prediction, History)
│   ├── api.py              # Bridge to orchestrator, sample loader, parallel health checks
│   └── db.py               # Read queries for metrics, model counts, and history
├── data/
│   ├── sample_transaction.json
│   ├── sample_credit_applicant.json
│   ├── sample_customer.json
│   └── raw/                # Git-ignored Kaggle datasets for retraining
├── models/                 # Trained .joblib artifacts (included, ~4 MB total)
├── Notebook/               # Original EDA and early experiment notebooks
├── src/
│   ├── prediction_types.py # Shared config for all 3 models (labels, URLs, keys, paths)
│   ├── serving.py          # Shared FastAPI factory (/health, /ready, /predict, /predict-batch)
│   ├── fraud_api/          # Thin uvicorn entrypoint (port 8000)
│   ├── credit_api/         # Thin uvicorn entrypoint (port 8001)
│   ├── churn_api/          # Thin uvicorn entrypoint (port 8002)
│   ├── risk_mcp/           # Async FastMCP server exposing prediction tools (port 9000)
│   ├── agents/             # MCP client, optional Ollama router/explainer, orchestrator
│   ├── database/           # SQLAlchemy engine, ORM models, init script, save operations
│   └── training/           # Reproducible CLI training scripts extracted from notebooks
├── tests/                  # 19 tests (API, MCP tools, routing, SQLite DB, Streamlit AppTest)
├── .streamlit/config.toml  # Dark theme config and telemetry opt-out
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Running with Docker Compose (easiest)

If you just want everything up without managing 5 terminal windows:

Create a `.env` file (see [Environment variables](#environment-variables) below), then run:

```powershell
docker compose up --build
```

This starts PostgreSQL, creates the tables (`db-init`), boots all three model APIs, starts the MCP server, and launches the dashboard.

URLs:
- Dashboard: `http://127.0.0.1:8501`
- Fraud API docs: `http://127.0.0.1:8000/docs`
- Credit Risk API docs: `http://127.0.0.1:8001/docs`
- Customer Churn API docs: `http://127.0.0.1:8002/docs`
- Unified MCP server: `http://127.0.0.1:9000/mcp`

## Running locally

1. Install dependencies (Python 3.12+ recommended, CI runs 3.13):

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Create a `.env` file in the project root and point `DATABASE_URL` at your PostgreSQL database:

```env
DATABASE_URL=postgresql+psycopg://postgres:change_me@localhost:5432/fintech_db
```

3. Initialize the database tables:

```powershell
python -m src.database.init_db
```

4. Start each service in its own terminal:

```powershell
python -m uvicorn src.fraud_api.main:app --host 127.0.0.1 --port 8000
python -m uvicorn src.credit_api.main:app --host 127.0.0.1 --port 8001
python -m uvicorn src.churn_api.main:app --host 127.0.0.1 --port 8002
python -m src.risk_mcp.server
streamlit run dashboard/app.py
```

The Overview page in the dashboard shows live health checks for each API, the MCP server, PostgreSQL, and Ollama so you can tell right away if something isn't running.

## Environment variables

Configure these in `.env`:

| Variable | What it's for |
|---|---|
| `DATABASE_URL` | SQLAlchemy connection string for PostgreSQL (e.g. `postgresql+psycopg://user:pass@localhost:5432/fintech_db`). Required when saving or reading history. |
| `FINTECH_API_KEY` | Optional. If set, `/predict` and `/predict-batch` require the same value in the `X-API-Key` header. The MCP server forwards it automatically. |
| `FRAUD_API_URL`, `CREDIT_API_URL`, `CHURN_API_URL` | Base URLs for the three model APIs. Default to `127.0.0.1` ports `8000`–`8002`. |
| `RISK_MCP_URL` | MCP endpoint used by the agent client. Defaults to `http://127.0.0.1:9000/mcp`. |
| `OLLAMA_CHAT_URL`, `OLLAMA_MODEL`, `OLLAMA_REQUEST_TIMEOUT` | Optional local Ollama settings (defaults to `llama3.2` with a 30s timeout). |

### Optional: local Ollama

Standard predictions don't need Ollama at all. If you want the **Explain with local AI** button on the dashboard or the optional tool-routing toggle to work, run Ollama locally and pull the model:

```powershell
ollama pull llama3.2
```

When generating explanations, only the model name, predicted probability, threshold, classification, and top SHAP drivers are sent to Ollama — not the raw input feature dictionary.

## API endpoints

All three FastAPI services share `src/serving.py` and expose the same endpoints:

- `GET /health` — basic liveness check plus loaded model name and threshold
- `GET /ready` — readiness check (`503` if the model artifact isn't loaded)
- `POST /predict` — score a single record; returns probability, threshold, binary prediction, label, and `top_drivers`
- `POST /predict-batch` — score a list of records in one request

Every response includes an `X-Request-ID` header for tracing. Strict validation is enabled: missing or unexpected feature keys return `400` with the exact lists of offending fields.

Example request against the churn API:

```powershell
curl -X POST http://127.0.0.1:8002/predict `
  -H "Content-Type: application/json" `
  -d "{\"features\": {\"CreditScore\": 650, \"Geography\": \"France\", \"Gender\": \"Female\", \"Age\": 38, \"Tenure\": 5, \"Balance\": 80000, \"NumOfProducts\": 2, \"HasCrCard\": 1, \"IsActiveMember\": 1, \"EstimatedSalary\": 60000}}"
```

## Retraining models

Training logic originally lived in `Notebook/*.ipynb`. Reproducible CLI scripts are in `src/training/`:

```powershell
python -m src.training.train_churn
python -m src.training.train_credit
python -m src.training.train_fraud
```

A few things the training scripts do differently from the early notebooks:
- Wrap XGBoost in `CalibratedClassifierCV(..., method="isotonic", cv=3)` so predicted probabilities are actually usable instead of skewed by `scale_pos_weight`.
- Use a chronological 80/20 split on `TransactionDT` for fraud instead of a random split, avoiding leakage from future transactions.
- Aggregate `bureau.csv` and `previous_application.csv` onto `application_train.csv` for credit risk.
- Save validation metrics (`roc_auc`, `pr_auc`, `brier`, `precision`, `recall`, `f1`) and a refreshed sample JSON file alongside the `.joblib` artifact.

Raw datasets are not committed (they live under `data/raw/`, which is git-ignored). You'll need to download them from Kaggle yourself:
- IEEE-CIS Fraud Detection -> `data/raw/ieee-fraud-detection/`
- Home Credit Default Risk -> `data/raw/home-credit-default-risk/`
- Bank Customer Churn Modelling (`Churn_Modelling.csv`) -> `data/raw/archive (10)/`

## Tests

The test suite covers all three FastAPI apps (via `TestClient`), async MCP tool forwarding, agent routing and Ollama explanation payloads, SQLite-backed database read/write helpers, and headless Streamlit rendering across all three pages (`AppTest`):

```powershell
python -m unittest discover -s tests -v
```

You don't need PostgreSQL or Ollama running to execute the tests. GitHub Actions runs the same command on push and pull requests to `main`.

## Limitations & things to know

- This is a learning/demo setup, not production risk infrastructure. Don't use the outputs to make actual credit, fraud, or retention decisions.
- Fraud and credit model artifacts haven't been retrained yet with the new calibrated `src/training/` scripts, so they don't carry embedded metrics and may emit a harmless XGBoost pickle version warning at load time (currently suppressed in `src/serving.py`).
- Batch predictions in `src/agents/orchestrator.py` currently save rows one at a time in a loop; that's fine for small uploads, though a bulk insert would make larger CSVs noticeably faster.
- Raw Kaggle datasets are excluded from the repo, so retraining requires downloading them separately.
