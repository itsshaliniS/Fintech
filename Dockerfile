FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/
COPY dashboard/ ./dashboard/
COPY .streamlit/ ./.streamlit/

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8001 8002 8501 9000

CMD ["python", "-m", "uvicorn", "src.fraud_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
