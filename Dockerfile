# FraudGraph console - single Cloud Run container.
# Streamlit console + in-process ADK runner; the agents start the graph-tools MCP
# server (app/mcp_server/graph_tools.py) as a stdio subprocess when they need it.
# Lives at the repo root (not app/) so `gcloud run deploy --source .` builds with
# a context that has both requirements.txt and app/. The BigQuery-backed console
# is fully usable on its own; Vertex AI powers the live "Generate case file" button.

FROM python:3.11-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir google-cloud-bigquery-storage

COPY app/ ./app/

ENV PORT=8080 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/srv \
    GOOGLE_CLOUD_LOCATION=global \
    GOOGLE_GENAI_USE_VERTEXAI=TRUE

CMD ["sh", "-c", "streamlit run app/console/streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true"]
