# FraudGraph console container. Serves the Streamlit console over the committed
# Demo Sample (DuckDB) by default; the ADK agents and the graph-tools MCP server
# (stdio) run inside the same container when a case file is generated.
#
#   docker build -t fraudgraph . && docker run -p 8080:8080 fraudgraph
#
# Pass -e GEMINI_API_KEY=... to generate new case files, or set
# FRAUDGRAPH_BACKEND=bigquery and FRAUDGRAPH_PROJECT_ID to use BigQuery.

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
