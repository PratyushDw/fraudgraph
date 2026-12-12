"""app/storage/backend.py — DuckDB over the Demo Sample, BigQuery with a fake client ($0)."""

import datetime as dt
import os
import subprocess
import sys

import pytest
from conftest import REPO

from app.storage import backend as b

RING = "R-bench-1m-20261211T153635-78"


def test_import_needs_no_gcp_env_or_libraries():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GOOGLE_", "FRAUDGRAPH_", "GEMINI_"))}
    code = ("import sys; import app.storage.backend as b; "
            "assert 'google.cloud.bigquery' not in sys.modules; "
            "assert 'duckdb' not in sys.modules; print(b.get_backend().name)")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "duckdb"


@pytest.mark.parametrize("env,expected", [
    ({}, "duckdb"),
    ({"FRAUDGRAPH_PROJECT_ID": "p"}, "bigquery"),
    ({"FRAUDGRAPH_PROJECT_ID": "p", "FRAUDGRAPH_BACKEND": "duckdb"}, "duckdb"),
    ({"FRAUDGRAPH_BACKEND": "BigQuery"}, "bigquery"),
])
def test_backend_choice(monkeypatch, env, expected):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert b._choose() == expected


def test_bad_backend_name(monkeypatch):
    monkeypatch.setenv("FRAUDGRAPH_BACKEND", "sqlite")
    with pytest.raises(ValueError):
        b._choose()


def test_duckdb_reads_all_seven_tables():
    be = b.get_backend()
    counts = {t: be.query(f"SELECT count(*) AS n FROM {{{t}}}")[0]["n"] for t in b.TABLES}
    assert counts["transactions"] == 22142 and counts["ring_features"] == 22
    assert set(counts) == set(b.TABLES)


def test_duckdb_params_lists_and_plain_values():
    be = b.get_backend()
    row = be.query("SELECT ring_id, total_amount FROM {ring_features} WHERE ring_id = @r",
                   r=RING)[0]
    assert row["ring_id"] == RING and abs(row["total_amount"] - 1651631.37) < 0.01
    n = be.query(f"SELECT count(*) AS n FROM {{transactions}} "
                 f"WHERE {be.in_list('txn_id', 'ids')}", ids=("T735804", "T578715", "T0"))
    assert n[0]["n"] == 2
    ts = be.query("SELECT ts FROM {transactions} ORDER BY ts LIMIT 1")[0]["ts"]
    assert isinstance(ts, dt.datetime) and ts.tzinfo is None


@pytest.mark.parametrize("sql", ["DELETE FROM {transactions}", "DROP VIEW {accounts}",
                                 "INSERT INTO {case_files} VALUES (1)"])
def test_query_is_read_only(sql):
    with pytest.raises(ValueError):
        b.get_backend().query(sql)


def test_append_only_to_writable_tables(demo_copy):
    repo_file = b.DEFAULT_DATA_DIR / "case_files.parquet"
    before = repo_file.read_bytes() if repo_file.exists() else None
    be = b.get_backend()
    with pytest.raises(ValueError):
        be.append("transactions", [{"txn_id": "T1"}])
    now = dt.datetime(2026, 12, 11, 12, 0, 0)
    row = {"ring_id": RING, "created_at": now, "pattern": "CYCLE", "narrative_md": "# x",
           "evidence_txn_ids": ["T1", "T2"], "recommended_action": "FREEZE",
           "model": "m", "status": "approved"}
    be.append("case_files", [row])
    be.append("case_files", [dict(row, status="rejected")])
    got = be.query("SELECT status, evidence_txn_ids FROM {case_files} ORDER BY status")
    assert [g["status"] for g in got] == ["approved", "rejected"]
    assert got[0]["evidence_txn_ids"] == ["T1", "T2"]
    assert (demo_copy / "case_files.parquet").exists()
    assert (repo_file.read_bytes() if repo_file.exists() else None) == before  # untouched


class _FakeJob:
    def __init__(self, rows):
        self._rows = rows

    def result(self):
        return self._rows


class _FakeBQ:
    def __init__(self, rows=()):
        self.rows, self.calls = list(rows), []

    def query(self, sql, job_config=None):
        self.calls.append(("query", sql, job_config))
        return _FakeJob(self.rows)

    def load_table_from_json(self, payload, target, job_config=None):
        self.calls.append(("load", payload, target))
        return _FakeJob(None)


def test_bigquery_sql_params_and_timezones():
    aware = dt.datetime(2026, 4, 1, 5, 30, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30)))
    fake = _FakeBQ(rows=[{"ts": aware, "n": 3}])
    be = b.BigQueryBackend(project_id="proj", dataset="ds", client=fake)
    sql = f"SELECT ts FROM {{transactions}} WHERE {be.in_list('txn_id', 'ids')} AND x = @x"
    rows = be.query(sql, ids=["T1", "T2"], x=1.5)
    _, sent, cfg = fake.calls[0]
    assert "`proj.ds.transactions`" in sent and "txn_id IN UNNEST(@ids)" in sent
    params = {p.name: p for p in cfg.query_parameters}
    assert params["ids"].array_type == "STRING" and params["ids"].values == ["T1", "T2"]
    assert params["x"].type_ == "FLOAT64"
    assert rows == [{"ts": dt.datetime(2026, 4, 1, 0, 0), "n": 3}]   # naive UTC


def test_bigquery_append_and_read_only():
    fake = _FakeBQ()
    be = b.BigQueryBackend(project_id="proj", dataset="ds", client=fake)
    be.append("analyst_decisions", [{"ring_id": "R", "decision": "approve", "note": "",
                                     "decided_at": dt.datetime(2026, 12, 11)}])
    kind, payload, target = fake.calls[0]
    assert kind == "load" and target == "proj.ds.analyst_decisions"
    assert payload[0]["decided_at"] == "2026-12-11T00:00:00"
    with pytest.raises(ValueError):
        be.query("UPDATE {accounts} SET geo = 'x'")


def _case_row(status):
    return {"ring_id": RING, "created_at": dt.datetime(2026, 12, 12, 9, 0), "pattern": "CYCLE",
            "narrative_md": "# x", "evidence_txn_ids": ["T1"], "recommended_action": "FREEZE",
            "model": "m", "status": status}


def test_default_demo_sample_writes_go_to_the_local_overlay(tmp_path, monkeypatch):
    overlay = tmp_path / "local"
    monkeypatch.setenv("FRAUDGRAPH_LOCAL_DIR", str(overlay))
    committed = b.DEFAULT_DATA_DIR / "case_files.parquet"
    before = committed.read_bytes()
    be = b.get_backend()
    assert be.data_dir == b.DEFAULT_DATA_DIR and be.write_dir == overlay
    n0 = be.query("SELECT count(*) AS n FROM {case_files}")[0]["n"]
    be.append("case_files", [_case_row("escalated")])
    assert committed.read_bytes() == before                     # fixture untouched
    assert (overlay / "case_files.parquet").exists()
    rows = be.query("SELECT status FROM {case_files} WHERE ring_id = @r", r=RING)
    assert be.query("SELECT count(*) AS n FROM {case_files}")[0]["n"] == n0 + 1
    assert "escalated" in {r["status"] for r in rows}             # read back with the rest
    b.reset_backend()                                             # a new process sees it too
    assert b.get_backend().query("SELECT count(*) AS n FROM {case_files}")[0]["n"] == n0 + 1


def test_explicit_data_dir_is_written_in_place(demo_copy):
    be = b.get_backend()
    assert be.write_dir == be.data_dir == demo_copy
    be.append("analyst_decisions", [{"ring_id": RING, "decision": "approve", "note": "",
                                     "decided_at": dt.datetime(2026, 12, 12)}])
    assert (demo_copy / "analyst_decisions.parquet").exists()
