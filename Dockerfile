# FraudGraph console container — zero-credential DuckDB Demo Sample by default.
# Streamlit console + in-process ADK runner + stdio FastMCP graph-tools server.
#
# Local zero-credential demo:
#   docker build -t fraudgraph . && docker run -p 8080:8080 fraudgraph
# Add -e GEMINI_API_KEY=... for live case-file generation, or override
# FRAUDGRAPH_BACKEND=bigquery + FRAUDGRAPH_PROJECT_ID for Cloud Run / BigQuery.

FROM python:3.11-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY data/demo_sample/ ./data/demo_sample/

ENV PORT=8080 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/srv \
    FRAUDGRAPH_BACKEND=duckdb

CMD ["sh", "-c", "streamlit run app/console/streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true"]
