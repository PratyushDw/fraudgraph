"""The whole fraud_desk workflow offline: scripted model, real tools, real MCP server
over stdio, real verifier, durable SQLite sessions and a resume after a "restart" ($0)."""

import asyncio
import os
import subprocess
import sys

import pytest
from casefiles import valid_case_file
from conftest import REPO
from fakes import ScriptedLlm

from app.agents import run_fraud_desk as rfd
from app.storage import get_backend

RING = "R-bench-1m-20261211T153635-78"


def _script(ring, casefile):
    return {
        "triage": [[("call", "get_ring_summary", {"ring_id": ring})],
                   [("text", f"| ring | risk |\nTARGET RING: {ring}")]],
        "investigator": [
            [("call", "get_ring_summary", {"ring_id": ring}),
             ("call", "get_ring_transactions", {"ring_id": ring, "max_txns": 50})],
            [("call", "find_ring_cycles", {"ring_id": ring}),
             ("call", "trace_fund_hops", {"account_id": "A51285", "direction": "in",
                                          "max_hops": 2}),
             ("call", "find_shared_device_neighbors", {"account_id": "A51285"})],
            [("call", "get_account_profile", {"account_id": "A51285"})],
            [("text", "TIMELINE ... FLOW PATHS ... CYCLES AND SHARED DEVICES ...")]],
        "casefile": [
            [("call", "get_ring_summary", {"ring_id": ring}),
             ("call", "get_ring_transactions", {"ring_id": ring})],
            [("call", "sum_transaction_amounts", {"txn_ids": ["T998718", "T998725"]})],
            [("text", casefile)]],
    }


@pytest.fixture
def sessions_db(tmp_path, demo_copy):
    return tmp_path / "sessions.sqlite"


def _generate(llm, db, ring=RING):
    return asyncio.run(rfd.generate_case_file(ring, model=llm,
                                              sessions=rfd.session_service(db)))


def test_verified_case_pauses_then_resumes_after_restart(sessions_db):
    llm = ScriptedLlm(script=_script(RING, valid_case_file(RING)), requests=[])
    res = _generate(llm, sessions_db)
    assert res["verified"] and res["awaiting_decision"] and res["interrupt_id"]
    assert res["outcome"] is None                              # nothing stored yet
    assert get_backend().query("SELECT count(*) AS n FROM {case_files}")[0]["n"] == 0

    mcp_calls = [c for c in res["tool_calls"] if c["source"] == "mcp"]
    assert {c["tool"] for c in mcp_calls} == set(rfd.GRAPH_TOOL_NAMES)
    assert all(c["agent"] == "investigator" and c["ok"] for c in mcp_calls)
    assert res["usage_totals"]["llm_calls"] == len(llm.requests) == 9
    levels = {agent: req.config.thinking_config.thinking_level for agent, req in llm.requests}
    assert set(levels) == {"triage", "investigator", "casefile"}
    assert {str(v) for v in levels.values()} == {"ThinkingLevel.LOW"}

    # a fresh process would open a new session service on the same SQLite file
    out = asyncio.run(rfd.submit_decision(res["session_id"], res["interrupt_id"], "approve",
                                          "freeze confirmed", model=llm,
                                          sessions=rfd.session_service(sessions_db)))
    assert out["outcome"]["status"] == "approved" and out["outcome"]["pattern"] == "CYCLE"
    be = get_backend()
    cf = be.query("SELECT ring_id, status, model, evidence_txn_ids FROM {case_files}")
    ad = be.query("SELECT ring_id, decision, note FROM {analyst_decisions}")
    assert cf == [{"ring_id": RING, "status": "approved", "model": "scripted-offline",
                   "evidence_txn_ids": res["verification"]["summary"]["evidence_txn_ids"]}]
    assert ad == [{"ring_id": RING, "decision": "approve", "note": "freeze confirmed"}]
    assert len(llm.requests) == 9                               # resume made no model call


def test_unverified_case_file_stops_without_asking_or_storing(sessions_db):
    bad = valid_case_file(RING).replace("Evidence Table sum:", "Evidence Table sum: 1.00 vs")
    bad = bad.replace('"evidence_amount_sum": ', '"evidence_amount_sum": 1 + 0 * ')
    llm = ScriptedLlm(script=_script(RING, bad), requests=[])
    res = _generate(llm, sessions_db)
    assert not res["verified"] and not res["awaiting_decision"]
    assert res["outcome"]["status"] == "rejected_by_verifier"
    assert "structured_summary" in res["outcome"]["failed_checks"]
    assert get_backend().query("SELECT count(*) AS n FROM {case_files}")[0]["n"] == 0


def test_batch_mode_takes_the_ring_from_triage(sessions_db):
    llm = ScriptedLlm(script=_script(RING, valid_case_file(RING)), requests=[])
    res = asyncio.run(rfd.generate_case_file(None, model=llm,
                                             sessions=rfd.session_service(sessions_db)))
    assert res["ring_id"] == RING and res["verified"]


def test_decision_is_validated(sessions_db):
    llm = ScriptedLlm(script=_script(RING, valid_case_file(RING)), requests=[])
    res = _generate(llm, sessions_db)
    with pytest.raises(Exception):
        asyncio.run(rfd.submit_decision(res["session_id"], res["interrupt_id"], "maybe",
                                        model=llm, sessions=rfd.session_service(sessions_db)))
    assert get_backend().query("SELECT count(*) AS n FROM {case_files}")[0]["n"] == 0


def test_runner_import_sets_no_gcp_or_model_env():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GOOGLE_", "FRAUDGRAPH_", "GEMINI_"))}
    code = ("import os, app.agents.run_fraud_desk as r; "
            "print(sorted(k for k in os.environ if k.startswith(('GOOGLE_', 'FRAUDGRAPH_'))));"
            "print(r.MODEL, r.THINKING_LEVEL)")
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=REPO, env=env,
                         capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0] == "[]" and out[1] == "gemini-3.8-flash low"


def test_cost_estimate_bills_thinking_as_output():
    totals = {"llm_calls": 3, "prompt_tokens": 1_000_000, "output_tokens": 100_000,
              "thinking_tokens": 100_000}
    assert rfd.estimate_cost(totals, input_per_m=0.5, output_per_m=3.0) == 0.5 + 0.6
