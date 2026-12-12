"""Tests for the offline-first golden evaluation harness (evals/)."""

from __future__ import annotations

import pathlib

import pytest
from conftest import DEMO_DIR

from evals import run_evals
from evals.cases import GOLDEN_CASES


@pytest.fixture(scope="module")
def eval_report():
    before = {p.name: p.stat().st_size for p in pathlib.Path(DEMO_DIR).glob("*.parquet")}
    report = run_evals.run_offline_suite()
    after = {p.name: p.stat().st_size for p in pathlib.Path(DEMO_DIR).glob("*.parquet")}
    assert before == after, "evals mutated committed data/demo_sample/ Parquet files"
    return report


def test_golden_dataset_covers_all_topologies_and_benign_decoys():
    categories = {c.category for c in GOLDEN_CASES}
    assert categories == {"CYCLE", "SMURF", "CHAIN", "DORMANT", "DISPERSE", "MIXED",
                          "BENIGN_DECOY"}
    assert 10 <= len(GOLDEN_CASES) <= 15
    assert sum(1 for c in GOLDEN_CASES if c.category == "BENIGN_DECOY") >= 3
    assert {c.expected_action for c in GOLDEN_CASES} == {
        "FREEZE", "ENHANCED_MONITORING", "DISMISS"
    }


def test_offline_golden_suite_passes_at_zero_cost(eval_report):
    assert eval_report["mode"] == "offline_deterministic"
    assert eval_report["spend_usd"] == 0.0
    assert eval_report["passed"] is True

    mcp_r = eval_report["mcp_graph_tools"]
    assert mcp_r["passed"] == mcp_r["total"] == len(GOLDEN_CASES)
    assert mcp_r["failures"] == []

    ver_r = eval_report["verifier_gate"]
    assert ver_r["positive_passed"] == ver_r["positive_total"] == len(GOLDEN_CASES)
    assert ver_r["structured_extraction_passed"] == len(GOLDEN_CASES)
    assert ver_r["adversarial_rejected"] == ver_r["adversarial_total"] == len(GOLDEN_CASES) * 6
    assert ver_r["failures"] == []

    wf_r = eval_report["offline_workflow_hitl"]
    assert wf_r["passed"] == wf_r["total"] == 3

    live_r = eval_report["recorded_live_audit"]
    assert live_r["live_cases_evaluated"] == 5
    assert live_r["run1_pre_sum_tool_verified"] == "1/5"
    assert live_r["run1_arithmetic_errors_caught"] == 4
    assert live_r["final_verified_live"] == 5
    assert live_r["live_mcp_all_3_tools"] == 5


def test_markdown_report_tags_offline_vs_verified_live(eval_report):
    md = run_evals.format_markdown_report(eval_report)
    rows = [ln for ln in md.splitlines() if ln.startswith("| ") and "---" not in ln][1:]
    assert len(rows) == 8
    assert all(ln.endswith("| offline, $0 |") or "| live (committed" in ln for ln in rows)
    assert sum("| live (committed" in ln for ln in rows) == 3
    assert "The other 9 cases have only been run offline." in md


def test_live_flag_enforces_hard_spend_gate_without_network(capsys):
    with run_evals.block_external_network():
        rc = run_evals.main(["--live"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "[spend-gate]" in out and "estimated_cost_usd" in out


def test_live_mode_stops_on_billing_error_and_restores_env(monkeypatch):
    import asyncio
    import os
    import sys

    import scripts.stage2_live_run as stage2  # noqa: F401  (imported by the live suite)

    class _Billing(Exception):
        code = 402

    async def _refuse(*_a, **_k):
        raise _Billing("402 RESOURCE_EXHAUSTED")

    mod = sys.modules["scripts.stage2_live_run"]
    monkeypatch.setattr(mod, "available_models", lambda: [run_evals.rfd.MODEL])
    monkeypatch.setattr(run_evals.rfd, "generate_case_file", _refuse)
    before = {k: v for k, v in os.environ.items() if k.startswith("FRAUDGRAPH_")}
    with run_evals.block_external_network():
        report = asyncio.run(run_evals._run_live_suite(5.0))
    assert report["stopped"].startswith("API error 402")
    assert "402" in report["cases"][0]["error"]
    assert all(c.get("skipped", "").startswith("API error") for c in report["cases"][1:])
    assert {k: v for k, v in os.environ.items() if k.startswith("FRAUDGRAPH_")} == before
