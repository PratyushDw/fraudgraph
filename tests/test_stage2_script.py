"""scripts/stage2_live_run.py offline: scripted model, budget stop, no duplicates ($0)."""

import asyncio
import importlib.util
import json

from casefiles import valid_case_file
from conftest import REPO
from fakes import ScriptedLlm
from test_workflow_hitl import _script

from app.agents import run_fraud_desk as rfd
from app.storage import get_backend

spec = importlib.util.spec_from_file_location("stage2", f"{REPO}/scripts/stage2_live_run.py")
stage2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage2)

RINGS = ["R-bench-1m-20261211T153635-78", "R-bench-1m-20261211T153635-87"]


def _llm(ring, action="FREEZE"):
    return ScriptedLlm(script=_script(ring, valid_case_file(ring, action=action)), requests=[])


def _run(tmp_path, rings, llm, budget=10.0, price_out=3.75):
    return asyncio.run(stage2.run(rings, budget, price_out=price_out,
                                  out_dir=tmp_path / "live_run", model=llm,
                                  sessions=rfd.session_service(tmp_path / "s.sqlite")))


def test_run_stores_case_file_decision_and_trace(tmp_path, demo_copy):
    summary = _run(tmp_path, RINGS[:1], _llm(RINGS[0], "ENHANCED_MONITORING"))
    ring = summary["rings"][0]
    assert ring["verified"] and ring["outcome"]["status"] == "escalated"
    assert ring["mcp_tools_called"] == sorted(rfd.GRAPH_TOOL_NAMES)
    trace = json.loads((tmp_path / "live_run" / f"{RINGS[0]}.json").read_text())
    assert all(c["passed"] for c in trace["verifier_checks"]) and trace["estimated_cost_usd"] > 0
    assert get_backend().query("SELECT decision FROM {analyst_decisions}") == [
        {"decision": "escalate"}]


def test_existing_case_file_is_not_duplicated(tmp_path, demo_copy):
    _run(tmp_path, RINGS[:1], _llm(RINGS[0]))
    again = _run(tmp_path, RINGS[:1], _llm(RINGS[0]))
    assert again["rings"][0]["skipped"] == "case file already stored"
    assert get_backend().query("SELECT count(*) AS n FROM {case_files}")[0]["n"] == 1


def test_budget_stops_before_the_next_ring(tmp_path, demo_copy):
    summary = _run(tmp_path, RINGS, _llm(RINGS[0]), budget=0.000001, price_out=1000.0)
    assert "skipped" not in summary["rings"][0]
    assert summary["rings"][1]["skipped"].startswith("budget")


def test_dotenv_loader_never_overrides(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nGEMINI_API_KEY='abc'\nFRAUDGRAPH_MODEL=x\n")
    monkeypatch.setenv("FRAUDGRAPH_MODEL", "keep")
    assert stage2.load_dotenv(env) == ["GEMINI_API_KEY"]   # shared app.env loader
    import os
    assert os.environ["FRAUDGRAPH_MODEL"] == "keep"
    monkeypatch.delenv("GEMINI_API_KEY")


def test_script_pins_duckdb_over_the_demo_sample(monkeypatch):
    from app.storage import get_backend as current
    from app.storage.backend import DEFAULT_DATA_DIR
    monkeypatch.setenv("FRAUDGRAPH_PROJECT_ID", "some-project")      # would pick BigQuery
    monkeypatch.setenv("FRAUDGRAPH_BACKEND", "bigquery")
    monkeypatch.setenv("FRAUDGRAPH_DATA_DIR", "elsewhere")
    stage2.pin_demo_sample()
    be = current()
    assert be.name == "duckdb" and be.data_dir == DEFAULT_DATA_DIR


class _BillingError(Exception):
    code = 402


class _FailingLlm(ScriptedLlm):
    async def generate_content_async(self, llm_request, stream=False):
        raise _BillingError("402 RESOURCE_EXHAUSTED: prepayment credits are depleted")
        yield  # pragma: no cover


def test_billing_error_stops_cleanly_and_writes_nothing(tmp_path, demo_copy):
    summary = _run(tmp_path, RINGS, _FailingLlm(script={}, requests=[]))
    assert summary["stopped"].startswith("API error 402")
    assert len(summary["rings"]) == 1 and "402" in summary["rings"][0]["error"]
    assert not (tmp_path / "live_run").exists()
    assert get_backend().query("SELECT count(*) AS n FROM {case_files}")[0]["n"] == 0


def test_tests_never_read_the_repo_env_file():
    from app import env
    assert env.DEFAULT_ENV_PATH.name == "no.env" and not env.DEFAULT_ENV_PATH.exists()
    assert env.load_dotenv() == []               # default path is isolated under pytest
