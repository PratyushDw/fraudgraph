"""Warehouse access for FraudGraph: one small interface over two engines.

- DuckDB (default): reads the Parquet tables in FRAUDGRAPH_DATA_DIR, by default the
  committed Demo Sample in data/demo_sample/. No credentials, no network. With the
  default directory, new case files and decisions go to a gitignored local overlay
  (FRAUDGRAPH_LOCAL_DIR, default data/local/) and are read together with the committed
  rows, so using the console never edits the committed fixture. An explicit
  FRAUDGRAPH_DATA_DIR is written in place.
- BigQuery (optional): dataset FRAUDGRAPH_DATASET (default `fraudgraph`) in project
  FRAUDGRAPH_PROJECT_ID.

The engine is picked on first use, never at import time: FRAUDGRAPH_BACKEND
(`duckdb` | `bigquery`) if set, otherwise BigQuery when FRAUDGRAPH_PROJECT_ID is set
and DuckDB when it isn't. Importing this module needs no GCP variables or libraries.

SQL is written once for both engines. Table names are `{placeholders}` filled in by
the backend, values are always bound as `@name` parameters, and list membership goes
through `in_list()` because the two dialects spell it differently. `query()` accepts
read-only statements only; the two writable tables are appended to with `append()`.
"""

from __future__ import annotations

import datetime as dt
import functools
import os
import pathlib
import re
import threading
from typing import Any, Protocol

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "demo_sample"
DEFAULT_LOCAL_DIR = REPO_ROOT / "data" / "local"

# Column order matches infra/schemas.sql.
SCHEMAS: dict[str, dict[str, str]] = {
    "accounts": {"account_id": "VARCHAR", "created_at": "TIMESTAMP", "geo": "VARCHAR",
                 "base_risk": "DOUBLE", "is_mule_gt": "BOOLEAN"},
    "transactions": {"txn_id": "VARCHAR", "ts": "TIMESTAMP", "src_account": "VARCHAR",
                     "dst_account": "VARCHAR", "amount": "DOUBLE", "channel": "VARCHAR",
                     "device_id": "VARCHAR", "is_fraud_gt": "BOOLEAN"},
    "ring_assignments": {"account_id": "VARCHAR", "ring_id": "VARCHAR",
                         "method": "VARCHAR", "run_id": "VARCHAR"},
    "ring_features": {"ring_id": "VARCHAR", "n_accounts": "BIGINT", "n_txns": "BIGINT",
                      "total_amount": "DOUBLE", "density": "DOUBLE", "cyclicity": "DOUBLE",
                      "fanin_ratio": "DOUBLE", "burstiness": "DOUBLE",
                      "pattern_label": "VARCHAR", "risk_score": "DOUBLE"},
    "benchmarks": {"run_id": "VARCHAR", "engine": "VARCHAR", "operation": "VARCHAR",
                   "n_edges": "BIGINT", "wall_seconds": "DOUBLE", "warm": "BOOLEAN",
                   "hardware": "VARCHAR", "library_versions": "VARCHAR",
                   "status": "VARCHAR"},
    "case_files": {"ring_id": "VARCHAR", "created_at": "TIMESTAMP", "pattern": "VARCHAR",
                   "narrative_md": "VARCHAR", "evidence_txn_ids": "VARCHAR[]",
                   "recommended_action": "VARCHAR", "model": "VARCHAR",
                   "status": "VARCHAR"},
    "analyst_decisions": {"ring_id": "VARCHAR", "decision": "VARCHAR", "note": "VARCHAR",
                          "decided_at": "TIMESTAMP"},
}
TABLES = tuple(SCHEMAS)
WRITABLE_TABLES = ("case_files", "analyst_decisions")

_PARAM = re.compile(r"(?<![\w@])@(\w+)")
_READ_ONLY = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


class Backend(Protocol):
    name: str

    def query(self, sql: str, **params: Any) -> list[dict[str, Any]]: ...

    def in_list(self, column: str, param: str) -> str: ...

    def append(self, table: str, rows: list[dict[str, Any]]) -> None: ...


def _plain(value: Any) -> Any:
    """Engine-neutral Python values: naive-UTC datetimes, plain lists."""
    if isinstance(value, dt.datetime) and value.tzinfo is not None:
        return value.astimezone(dt.timezone.utc).replace(tzinfo=None)
    if isinstance(value, tuple):
        return list(value)
    return value


def _check_read_only(sql: str) -> None:
    if not _READ_ONLY.match(sql):
        raise ValueError("query() runs read-only SELECT/WITH statements only")


def _check_writable(table: str) -> None:
    if table not in WRITABLE_TABLES:
        raise ValueError(f"{table} is read-only; writable tables: {WRITABLE_TABLES}")


class DuckDBBackend:
    """Parquet files in one directory, one file per table (`<table>.parquet`).

    `write_dir` is where case_files / analyst_decisions are appended: the data dir itself
    when one is given (argument or FRAUDGRAPH_DATA_DIR), otherwise the local overlay.
    """

    name = "duckdb"

    def __init__(self, data_dir: str | os.PathLike | None = None):
        import duckdb

        explicit = data_dir or os.environ.get("FRAUDGRAPH_DATA_DIR")
        self.data_dir = pathlib.Path(explicit or DEFAULT_DATA_DIR)
        self.write_dir = self.data_dir if explicit else pathlib.Path(
            os.environ.get("FRAUDGRAPH_LOCAL_DIR") or DEFAULT_LOCAL_DIR)
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"DuckDB data dir not found: {self.data_dir}")
        self._con = duckdb.connect(":memory:")
        self._lock = threading.Lock()
        for table in TABLES:
            self._register(table)

    def _path(self, table: str) -> pathlib.Path:
        return self.write_dir / f"{table}.parquet"

    def _sources(self, table: str) -> list[pathlib.Path]:
        paths = [self.data_dir / f"{table}.parquet"]
        if table in WRITABLE_TABLES and self.write_dir != self.data_dir:
            paths.append(self._path(table))
        return [p for p in paths if p.exists()]

    def _register(self, table: str) -> None:
        sources = self._sources(table)
        kind = self._con.execute("SELECT table_type FROM information_schema.tables "
                                 "WHERE table_name = ?", [table]).fetchone()
        if kind:
            self._con.execute(f'DROP {"VIEW" if kind[0] == "VIEW" else "TABLE"} "{table}"')
        if sources:   # DDL can't take bound parameters; the paths are ours, quoted
            files = ", ".join(f"'{_sql_str(p)}'" for p in sources)
            self._con.execute(f'CREATE VIEW "{table}" AS SELECT * FROM '
                              f"read_parquet([{files}], union_by_name = true)")
        else:
            cols = ", ".join(f'"{c}" {t}' for c, t in SCHEMAS[table].items())
            self._con.execute(f'CREATE TABLE "{table}" ({cols})')

    def tables(self) -> dict[str, str]:
        return {t: f'"{t}"' for t in TABLES}

    def in_list(self, column: str, param: str) -> str:
        return f"list_contains(@{param}, {column})"

    def query(self, sql: str, **params: Any) -> list[dict[str, Any]]:
        _check_read_only(sql)
        sql = _PARAM.sub(r"$\1", sql.format_map(self.tables()))
        with self._lock:
            cur = self._con.cursor()
            try:
                cur.execute(sql, {k: _duck_param(v) for k, v in params.items()})
                cols = [d[0] for d in cur.description]
                return [{c: _plain(v) for c, v in zip(cols, row)} for row in cur.fetchall()]
            finally:
                cur.close()

    def append(self, table: str, rows: list[dict[str, Any]]) -> None:
        """Append rows to <table>.parquet (rewritten atomically), then refresh the view."""
        _check_writable(table)
        if not rows:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq

        schema = _arrow_schema(table)
        new = pa.Table.from_pylist([{c: r.get(c) for c in schema.names} for r in rows],
                                   schema=schema)
        path = self._path(table)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if path.exists():
                new = pa.concat_tables([pq.read_table(path).cast(schema), new])
            tmp = path.with_suffix(".parquet.tmp")
            pq.write_table(new, tmp, compression="zstd")
            os.replace(tmp, path)
            self._register(table)


class BigQueryBackend:
    """Dataset `<project>.<dataset>`; google-cloud-bigquery is imported on first use."""

    name = "bigquery"

    def __init__(self, project_id: str | None = None, dataset: str | None = None,
                 client: Any = None):
        self.project_id = project_id or os.environ.get("FRAUDGRAPH_PROJECT_ID", "")
        self.dataset = dataset or os.environ.get("FRAUDGRAPH_DATASET", "fraudgraph")
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from google.cloud import bigquery
            self._client = bigquery.Client(project=self.project_id or None)
        return self._client

    def tables(self) -> dict[str, str]:
        prefix = f"{self.project_id}.{self.dataset}" if self.project_id else self.dataset
        return {t: f"`{prefix}.{t}`" for t in TABLES}

    def in_list(self, column: str, param: str) -> str:
        return f"{column} IN UNNEST(@{param})"

    def query(self, sql: str, **params: Any) -> list[dict[str, Any]]:
        from google.cloud import bigquery

        _check_read_only(sql)
        job = self.client.query(
            sql.format_map(self.tables()),
            job_config=bigquery.QueryJobConfig(
                query_parameters=[_bq_param(k, v) for k, v in params.items()]))
        return [{k: _plain(v) for k, v in row.items()} for row in job.result()]

    def append(self, table: str, rows: list[dict[str, Any]]) -> None:
        from google.cloud import bigquery

        _check_writable(table)
        if not rows:
            return
        payload = [{k: (v.isoformat() if isinstance(v, dt.datetime) else v)
                    for k, v in r.items()} for r in rows]
        target = self.tables()[table].strip("`")
        self.client.load_table_from_json(
            payload, target, job_config=bigquery.LoadJobConfig(
                write_disposition="WRITE_APPEND")).result()


def _sql_str(path: pathlib.Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def _duck_param(value: Any) -> Any:
    return list(value) if isinstance(value, (tuple, set, frozenset)) else value


_BQ_TYPES = ((bool, "BOOL"), (int, "INT64"), (float, "FLOAT64"), (str, "STRING"),
             (dt.datetime, "TIMESTAMP"), (dt.date, "DATE"))


def _bq_type(value: Any) -> str:
    for py_type, bq_type in _BQ_TYPES:
        if isinstance(value, py_type):
            return bq_type
    raise TypeError(f"unsupported BigQuery parameter type: {type(value).__name__}")


def _bq_param(name: str, value: Any):
    from google.cloud import bigquery

    if isinstance(value, (list, tuple, set, frozenset)):
        values = sorted(value) if isinstance(value, (set, frozenset)) else list(value)
        return bigquery.ArrayQueryParameter(
            name, _bq_type(values[0]) if values else "STRING", values)
    return bigquery.ScalarQueryParameter(name, _bq_type(value), value)


def _arrow_schema(table: str):
    import pyarrow as pa

    types = {"VARCHAR": pa.string(), "TIMESTAMP": pa.timestamp("us"), "DOUBLE": pa.float64(),
             "BIGINT": pa.int64(), "BOOLEAN": pa.bool_(), "VARCHAR[]": pa.list_(pa.string())}
    return pa.schema([(c, types[t]) for c, t in SCHEMAS[table].items()])


def _choose() -> str:
    explicit = os.environ.get("FRAUDGRAPH_BACKEND", "").strip().lower()
    if explicit:
        if explicit not in ("duckdb", "bigquery"):
            raise ValueError(f"FRAUDGRAPH_BACKEND must be duckdb or bigquery, not {explicit!r}")
        return explicit
    return "bigquery" if os.environ.get("FRAUDGRAPH_PROJECT_ID") else "duckdb"


@functools.lru_cache(maxsize=1)
def get_backend() -> Backend:
    """The process-wide backend, created on first use from the environment."""
    return BigQueryBackend() if _choose() == "bigquery" else DuckDBBackend()


def reset_backend() -> None:
    """Forget the cached backend (tests, or after changing the environment)."""
    get_backend.cache_clear()
