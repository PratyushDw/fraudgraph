"""Tests for app/console/ (helpers, headless Streamlit AppTest, Dockerfile, .gcloudignore)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import matplotlib
from casefiles import valid_case_file
from conftest import REPO
from fakes import ScriptedLlm
from test_workflow_hitl import _script

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.agents import run_fraud_desk as rfd  # noqa: E402
from app.console import helpers  # noqa: E402
from app.storage import backend as b  # noqa: E402
from app.storage import get_backend  # noqa: E402

CYCLE_RING = "R-bench-1m-20261211T153635-78"
UNINVESTIGATED_RING = "R-bench-1m-20261211T153635-89"


def test_escape_markdown_dollars_preserves_code_and_escapes_prose():
    raw = (
        "Round 1 via `T998724` ($32,723.61) then `T998725` ($61,153.11) and already \\$5.00.\n"
        "Inline `$HOME` and block:\n```bash\necho $PORT $USER\n```"
    )
    escaped = helpers.escape_markdown_dollars(raw)
    assert r"(\$32,723.61)" in escaped and r"(\$61,153.11)" in escaped
    assert r"\\$5.00" not in escaped and r"\$5.00" in escaped
    assert "`$HOME`" in escaped
    assert "echo $PORT $USER" in escaped


class _RecordingBackend:
    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.data_dir = getattr(inner, "data_dir", "")
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def in_list(self, column: str, param: str) -> str:
        return self.inner.in_list(column, param)

    def query(self, sql: str, **params: Any) -> list[dict[str, Any]]:
        self.calls.append((sql, params))
        return self.inner.query(sql, **params)

    def append(self, table: str, rows: list[dict[str, Any]]) -> None:
        self.inner.append(table, rows)


def test_all_console_queries_are_parameterized_and_injection_safe():
    rec = _RecordingBackend(get_backend())
    poison = "R-1' OR '1'='1"
    helpers.fetch_overview_kpis(threshold=60, backend=rec)
    helpers.fetch_detection_quality(threshold=60, backend=rec)
    helpers.fetch_recent_decisions(limit=10, backend=rec)
    helpers.fetch_ring_queue(limit=25, backend=rec)
    assert helpers.fetch_ring_summary_row(poison, backend=rec) is None
    assert helpers.fetch_ring_subgraph(poison, backend=rec)[0] == []
    assert helpers.fetch_persisted_case_file(poison, backend=rec) is None
    members, edges = helpers.fetch_ring_subgraph(CYCLE_RING, backend=rec)
    assert len(members) == 8 and not edges.empty
    helpers.fetch_cold_benchmarks(backend=rec)

    for sql, params in rec.calls:
        assert poison not in sql
        assert "SELECT *" not in sql.upper()
        for val in params.values():
            if isinstance(val, str) and val:
                assert val not in sql


def test_console_queries_format_cleanly_on_bigquery_dialect():
    class _FakeJob:
        def result(self):
            return [{"rings": 1, "exposure": 10.0, "high_risk": 1, "n": 0,
                     "tp": 1, "fp": 0, "fn": 0, "account_id": "A1"}]

    class _FakeClient:
        def __init__(self):
            self.sqls: list[str] = []

        def query(self, sql, job_config=None):
            self.sqls.append(sql)
            return _FakeJob()

    fake = _FakeClient()
    bq = b.BigQueryBackend(project_id="proj", dataset="ds", client=fake)
    helpers.fetch_overview_kpis(backend=bq)
    helpers.fetch_detection_quality(backend=bq)
    helpers.fetch_ring_subgraph("R-x", backend=bq)
    helpers.fetch_cold_benchmarks(backend=bq)
    assert all("`proj.ds." in s for s in fake.sqls)
    assert any("IN UNNEST(@m)" in s for s in fake.sqls)
    assert not any("COUNTIF" in s.upper() for s in fake.sqls)


def test_benchmark_summary_deduplicates_runs_and_separates_louvain():
    real_cold = helpers.fetch_cold_benchmarks()
    older_dup = [
        dict(r, run_id="bench-1m-20260101T000000", wall_seconds=999.0)
        for r in real_cold if int(r["n_edges"]) == 1_000_000
    ]
    # Simulate a warehouse table with multiple appended runs at 1M edges.
    be = b.DuckDBBackend()
    be._con.execute('DROP VIEW "benchmarks"')
    cols = ", ".join(f'"{c}" {t}' for c, t in b.SCHEMAS["benchmarks"].items())
    be._con.execute(f'CREATE TABLE "benchmarks" ({cols})')
    for row in older_dup + real_cold:
        be._con.execute(
            'INSERT INTO "benchmarks" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            [row["run_id"], row["engine"], row["operation"], row["n_edges"],
             row["wall_seconds"], False, "hw", "{}", row["status"]],
        )

    deduped = helpers.fetch_cold_benchmarks(backend=be)
    summary = helpers.summarize_benchmarks(deduped)
    by_label = {p["label"]: p for p in summary["per_size"]}
    assert abs(by_label["1M"]["gpu_5_s"] - 1.172) < 0.01       # not 1.172 + 5*999!
    assert abs(by_label["10M"]["gpu_5_s"] - 3.187) < 0.01
    assert abs(by_label["10M"]["cpu_5_s"] - 142.039) < 0.01
    assert summary["headline"]["label"] == "10M"
    assert summary["headline"]["speedup_5"] == 44.6
    assert summary["headline"]["speedup_6"] == 103.9


def test_reverify_persisted_cases_and_detect_evidence_wiping():
    be = get_backend()
    stored = be.query("SELECT ring_id FROM {case_files}")
    assert len(stored) == 5
    for row in stored:
        rid = row["ring_id"]
        cf = helpers.fetch_persisted_case_file(rid, backend=be)
        summ = helpers.fetch_ring_summary_row(rid, backend=be)
        res = helpers.reverify_persisted_case(cf, summ["total_amount"], backend=be)
        assert res.passed, (rid, res.failed())
        # every committed case file has its live trace: re-verified on the original output
        orig, source = helpers.reverify_stored_case(cf, summ["total_amount"], backend=be)
        assert source == "original" and orig.passed, (rid, orig.failed())

    # Regression for the old evidence-wiping bug (`evidence_txn_ids = []`).
    cf78 = dict(helpers.fetch_persisted_case_file(CYCLE_RING, backend=be),
                evidence_txn_ids=[])
    summ78 = helpers.fetch_ring_summary_row(CYCLE_RING, backend=be)
    wiped, source = helpers.reverify_stored_case(cf78, summ78["total_amount"], backend=be)
    assert source == "reconstructed"            # wiped evidence matches no original trace
    assert not wiped.passed
    assert {"structured_summary", "evidence_table"} <= set(wiped.failed())


def test_zero_credential_console_renders_all_tabs_and_closes_figures():
    from streamlit.testing.v1 import AppTest

    plt.close("all")
    at = AppTest.from_file(f"{REPO}/app/console/streamlit_app.py", default_timeout=30).run()
    assert not at.exception and not at.error and not at.warning
    assert plt.get_fignums() == []

    infos = "\n".join(i.value for i in at.info)
    captions = "\n".join(c.value for c in at.caption)
    assert "Demo Sample (subset of 1M graph)" in infos
    assert "zero-credential local mode (DuckDB)" in infos
    assert "Sample-only figure over the 22 Demo Sample rings" in captions
    assert "77.3% precision, 33.9% recall" in captions

    metrics = {m.label: (m.value, m.delta) for m in at.metric}
    assert metrics["Rings in warehouse"][0] == "22"
    assert metrics["Case files · decisions"][0] == "5 · 5"
    assert metrics["5 matched stages at 10M edges"] == ("GPU 3.2s  vs  CPU 142.0s",
                                                        "44.6× faster")

    # Select ring -78 explicitly and verify KaTeX dollar escaping + no re-approval buttons.
    opt_78 = [o for o in at.selectbox[0].options if CYCLE_RING in o][0]
    at.selectbox[0].select(opt_78).run()
    assert not at.exception and plt.get_fignums() == []
    markdowns_78 = "\n".join(m.value for m in at.markdown)
    assert r"(\$38,031.42)" in markdowns_78
    assert "($38,031.42)" not in markdowns_78
    button_labels = [btn.label for btn in at.button]
    assert not any("Approve" in lbl for lbl in button_labels)
    expander_labels = [e.label for e in at.expander]
    assert any("10/10 checks passed on the original agent output" in lbl
               for lbl in expander_labels)


def test_console_live_generation_and_decision_flow_preserves_evidence(
    demo_copy, tmp_path, monkeypatch
):
    from streamlit.testing.v1 import AppTest

    sessions = rfd.session_service(tmp_path / "console_sessions.sqlite")
    monkeypatch.setenv("FRAUDGRAPH_SESSION_DB", str(tmp_path / "console_sessions.sqlite"))

    at = AppTest.from_file(f"{REPO}/app/console/streamlit_app.py", default_timeout=30).run()
    opt = [o for o in at.selectbox[0].options if UNINVESTIGATED_RING in o][0]
    at.selectbox[0].select(opt).run()

    # Without credentials, clicking Generate warns cleanly without touching the network.
    gen_btn = [btn for btn in at.button if "Generate fresh case file" in btn.label][0]
    gen_btn.click().run()
    assert any("No live model credentials configured" in w.value for w in at.warning)

    # With a scripted offline model, Generate -> Approve stores one row with full evidence.
    llm = ScriptedLlm(
        script=_script(UNINVESTIGATED_RING, valid_case_file(UNINVESTIGATED_RING)),
        requests=[],
    )
    orig_gen = rfd.generate_case_file
    orig_sub = rfd.submit_decision
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr(
        rfd, "generate_case_file",
        lambda ring_id: orig_gen(ring_id, model=llm, sessions=sessions),
    )
    monkeypatch.setattr(
        rfd, "submit_decision",
        lambda sid, iid, dec, note="": orig_sub(sid, iid, dec, note, model=llm,
                                                sessions=sessions),
    )

    gen_btn = [btn for btn in at.button if "Generate fresh case file" in btn.label][0]
    gen_btn.click().run()
    assert not at.exception and not at.error
    approve_btn = [btn for btn in at.button if "Approve" in btn.label][0]
    approve_btn.click().run()
    assert not at.exception and not at.error

    cf_rows = get_backend().query(
        "SELECT ring_id, status, evidence_txn_ids FROM {case_files} WHERE ring_id = @r",
        r=UNINVESTIGATED_RING,
    )
    ad_rows = get_backend().query(
        "SELECT ring_id, decision, decided_at FROM {analyst_decisions} WHERE ring_id = @r",
        r=UNINVESTIGATED_RING,
    )
    assert len(cf_rows) == 1 and cf_rows[0]["status"] == "approved"
    assert len(cf_rows[0]["evidence_txn_ids"]) >= 1
    assert len(ad_rows) == 1 and ad_rows[0]["decision"] == "approve"
    assert isinstance(ad_rows[0]["decided_at"], dt.datetime)

    # Subsequent render shows the persisted case file without re-exposing Approve buttons.
    at.run()
    assert not any("Approve" in btn.label for btn in at.button)
    plt.close("all")


def test_dockerfile_and_gcloudignore_support_zero_credential_duckdb():
    with open(f"{REPO}/Dockerfile", encoding="utf-8") as fh:
        dockerfile = fh.read()
    with open(f"{REPO}/.gcloudignore", encoding="utf-8") as fh:
        gcloudignore = fh.read()

    assert "FRAUDGRAPH_BACKEND=duckdb" in dockerfile
    assert "COPY data/demo_sample/ ./data/demo_sample/" in dockerfile
    assert "GOOGLE_GENAI_USE_VERTEXAI=TRUE" not in dockerfile
    assert "!data/demo_sample/" in gcloudignore and "!data/demo_sample/**" in gcloudignore
    with open(f"{REPO}/.dockerignore", encoding="utf-8") as fh:
        allow = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    assert allow[0] == "*"                     # allowlist: nothing else enters the context
    copied = {ln.split()[1].rstrip("/") for ln in dockerfile.splitlines()
              if ln.startswith("COPY ")}
    assert {f"!{c}/" if c != "requirements.txt" else f"!{c}" for c in copied} <= set(allow)
