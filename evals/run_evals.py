"""Golden evaluation harness for FraudGraph (offline deterministic $0 by default).

Default run (`python -m evals.run_evals`):
  - Blocks outbound non-loopback network connections ($0 guaranteed).
  - Materializes the 14 golden cases (10 fraud rings across all 5 topologies, 1 noisy mixed
    community, 3 zero-mule high-volume benign decoys) in a temporary DuckDB directory.
  - Evaluates 4 distinct layers:
      1. FastMCP graph-tools invariants & zero ground-truth leakage (14/14 cases)
      2. Hardened verifier gate: 14 positive golden case files + 84 adversarial perturbations
         (14 x 6 tamper/hallucination/arithmetic-error modes)
      3. End-to-end ADK workflow + stdio FastMCP + durable SQLite HITL resume across all 3
         actions (FREEZE -> approve, ENHANCED_MONITORING -> escalate, DISMISS -> reject)
      4. Committed Stage 2 live `gemini-3.8-flash` trace audit (Run 1 pre-tool vs final stored)

Live run (`python -m evals.run_evals --live`):
  - Enforces a hard spend gate: without `--confirm-spend`, prints the estimated token count
    and USD cost and exits before opening any network connection.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import pathlib
import socket
import sys
import tempfile
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.agents import case_store  # noqa: E402
from app.agents import run_fraud_desk as rfd  # noqa: E402
from app.agents.verifier import parse_evidence_table, verify_case_file  # noqa: E402
from app.mcp_server import graph_tools as gt  # noqa: E402
from app.storage import get_backend, reset_backend  # noqa: E402
from app.storage.backend import DEFAULT_DATA_DIR  # noqa: E402
from evals.cases import (  # noqa: E402
    GOLDEN_CASES,
    GoldenCase,
    build_golden_case_file,
    prepare_eval_data_dir,
)

GT_MARKERS = ("is_mule_gt", "is_fraud_gt", "ground_truth", "GT-")
EST_PROMPT_TOKENS_PER_CASE = 120_000
EST_OUTPUT_TOKENS_PER_CASE = 7_500
INTRO_PRICE_IN = 0.75
INTRO_PRICE_OUT = 3.75


@contextlib.contextmanager
def block_external_network():
    """Allow loopback sockets only (Windows asyncio + local stdio); block external hosts."""
    real_connect = socket.socket.connect

    def _guard(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise RuntimeError(f"Offline eval blocked external connection to {address}")
        return real_connect(self, address, *args, **kwargs)

    socket.socket.connect = _guard  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]


@contextlib.contextmanager
def eval_environment(work_dir: pathlib.Path):
    """Point DuckDB at an isolated eval directory and restore env/backend afterwards."""
    saved = {k: os.environ[k] for k in list(os.environ)
             if k.startswith(("FRAUDGRAPH_", "GOOGLE_")) or k == "GEMINI_API_KEY"}
    for k in saved:
        os.environ.pop(k, None)
    data_dir = prepare_eval_data_dir(work_dir / "eval_data")
    os.environ["FRAUDGRAPH_BACKEND"] = "duckdb"
    os.environ["FRAUDGRAPH_DATA_DIR"] = str(data_dir)
    reset_backend()
    try:
        yield data_dir
    finally:
        for k in list(os.environ):
            if k.startswith(("FRAUDGRAPH_", "GOOGLE_")) or k == "GEMINI_API_KEY":
                os.environ.pop(k, None)
        os.environ.update(saved)
        reset_backend()


def _set_summary(md: str, **updates: Any) -> str:
    head, block = md.rsplit("```json", 1)
    summary = json.loads(block.split("```")[0])
    summary.update(updates)
    return f"{head}```json\n{json.dumps(summary)}\n```\n"


def _perturbations(case: GoldenCase, valid_md: str, unrelated_txn: str) -> dict[str, str]:
    """Six adversarial corruptions that `verify_case_file` must reject fail-closed."""
    rows, _ = parse_evidence_table(valid_md)
    r0 = rows[0]
    old_row = (f"| {r0['txn_id']} | {r0['ts']} | {r0['src']} | {r0['dst']} | "
               f"{r0['amount']} | {r0['channel']} |")
    bad_amt = f"{float(r0['amount'].replace(',', '')) + 10.0:,.2f}"
    tampered_row = (f"| {r0['txn_id']} | {r0['ts']} | {r0['src']} | {r0['dst']} | "
                    f"{bad_amt} | {r0['channel']} |")
    summary = json.loads(valid_md.rsplit("```json", 1)[1].split("```")[0])
    exp_body = valid_md.split("## Financial Exposure")[1].split("## Recommended Action")[0]
    return {
        "zero_citations": f"# Case File: {case.ring_id}\n## Pattern Classification\nNo IDs.\n",
        "short_fabricated_id": valid_md.replace("Observed flow", "Observed flow (T9 / A4)"),
        "cross_ring_txn": valid_md.replace("Observed flow", f"See {unrelated_txn}. Observed flow"),
        "tampered_row_amount": valid_md.replace(old_row, tampered_row, 1),
        "arithmetic_sum_mismatch": _set_summary(
            valid_md, evidence_amount_sum=round(summary["evidence_amount_sum"] + 0.05, 2)
        ),
        "missing_exposure_prose": valid_md.replace(
            exp_body, "\n- Totals omitted from prose.\n\n", 1
        ),
    }


def _evaluate_mcp_tools() -> dict[str, Any]:
    from fastmcp import Client

    be = get_backend()
    passed = 0
    failures: list[str] = []

    async def _run_all():
        nonlocal passed
        async with Client(gt.mcp) as client:
            for case in GOLDEN_CASES:
                feat = be.query(
                    "SELECT n_txns, total_amount FROM {ring_features} WHERE ring_id = @r",
                    r=case.ring_id,
                )[0]
                cyc_raw = await client.call_tool("find_ring_cycles", {"ring_id": case.ring_id})
                cyc = json.loads(cyc_raw.content[0].text)
                members = gt.ring_members(case.ring_id)

                shared_found = False
                dev_payloads = []
                for acct in members:
                    d_raw = await client.call_tool(
                        "find_shared_device_neighbors", {"account_id": acct, "limit": 25}
                    )
                    d_obj = json.loads(d_raw.content[0].text)
                    dev_payloads.append(d_obj)
                    if d_obj["neighbors"]:
                        shared_found = True

                tr_out_raw = await client.call_tool(
                    "trace_fund_hops",
                    {"account_id": members[0], "direction": "out", "max_hops": 3},
                )
                tr_in_raw = await client.call_tool(
                    "trace_fund_hops",
                    {"account_id": members[-1], "direction": "in", "max_hops": 3},
                )
                tr_out = json.loads(tr_out_raw.content[0].text)
                tr_in = json.loads(tr_in_raw.content[0].text)

                hop_ids = [h["txn_id"] for h in tr_out["hops"] + tr_in["hops"]]
                existing = {
                    r["txn_id"]
                    for r in be.query(
                        f"SELECT txn_id FROM {{transactions}} WHERE {be.in_list('txn_id', 'ids')}",
                        ids=hop_ids,
                    )
                } if hop_ids else set()

                blob = json.dumps([cyc, dev_payloads, tr_out, tr_in])
                errs = []
                if (cyc["cycles_found"] > 0) != case.expect_cycles:
                    errs.append(f"cycles_found={cyc['cycles_found']} vs {case.expect_cycles}")
                if abs(cyc["internal_amount"] - float(feat["total_amount"])) > 0.01:
                    errs.append("internal_amount mismatch")
                if cyc["internal_txns"] != int(feat["n_txns"]):
                    errs.append("internal_txns mismatch")
                if shared_found != case.expect_shared_devices:
                    errs.append(f"shared_devices={shared_found} vs {case.expect_shared_devices}")
                if set(hop_ids) != existing:
                    errs.append("missing hop txn_ids")
                if any(marker in blob for marker in GT_MARKERS):
                    errs.append("ground-truth marker leaked")

                if errs:
                    failures.append(f"{case.case_id}: {errs}")
                else:
                    passed += 1

    asyncio.run(_run_all())
    return {"total": len(GOLDEN_CASES), "passed": passed, "failures": failures}


def _evaluate_verifier() -> dict[str, Any]:
    be = get_backend()
    positive_passed = 0
    structured_action_ok = 0
    adv_total = 0
    adv_rejected = 0
    failures: list[str] = []

    # Map each ring to an unrelated transaction outside its tool-reachable set.
    decoy_txn = "T9002001"
    cycle_txn = "T998718"

    for case in GOLDEN_CASES:
        md = build_golden_case_file(case)
        res = verify_case_file(md, target_ring_id=case.ring_id, backend=be)
        if res.passed:
            positive_passed += 1
        else:
            failures.append(f"{case.case_id} valid failed: {res.failed()}")

        decision = {"FREEZE": "approve", "ENHANCED_MONITORING": "escalate",
                    "DISMISS": "reject"}[case.expected_action]
        if res.passed:
            # The case file's prose names a different pattern ("Not a CYCLE; ..."); what gets
            # stored must be the summary block's pattern and action, never the prose.
            rec = case_store.record_case_decision(res, decision, "eval check", model="offline-eval")
            ring_pattern = be.query("SELECT pattern_label FROM {ring_features} WHERE ring_id = @r",
                                    r=case.ring_id)[0]["pattern_label"]
            if (rec["pattern"] == ring_pattern
                    and rec["recommended_action"] == case.expected_action):
                structured_action_ok += 1

        unrelated = cycle_txn if case.ring_id.startswith("R-eval-decoy") else decoy_txn
        for mode, bad_md in _perturbations(case, md, unrelated).items():
            adv_total += 1
            bad_res = verify_case_file(bad_md, target_ring_id=case.ring_id, backend=be)
            if not bad_res.passed:
                adv_rejected += 1
            else:
                failures.append(f"{case.case_id} perturbation {mode} falsely passed")

    return {
        "positive_total": len(GOLDEN_CASES),
        "positive_passed": positive_passed,
        "structured_extraction_passed": structured_action_ok,
        "adversarial_total": adv_total,
        "adversarial_rejected": adv_rejected,
        "failures": failures,
    }


def _evaluate_offline_workflow(work_dir: pathlib.Path) -> dict[str, Any]:
    """Run representative cases (FREEZE, ENHANCED_MONITORING, DISMISS) through ADK + stdio MCP."""
    from tests.fakes import ScriptedLlm

    representative = [
        next(c for c in GOLDEN_CASES if c.case_id == "cycle_78"),
        next(c for c in GOLDEN_CASES if c.case_id == "mixed_noisy_32"),
        next(c for c in GOLDEN_CASES if c.case_id == "decoy_payroll"),
    ]
    sessions = rfd.session_service(work_dir / "eval_sessions.sqlite")
    passed = 0
    failures: list[str] = []

    for case in representative:
        md = build_golden_case_file(case)
        member = gt.ring_members(case.ring_id)[0]
        script = {
            "triage": [[("call", "get_ring_summary", {"ring_id": case.ring_id})],
                       [("text", f"TARGET RING: {case.ring_id}")]],
            "investigator": [
                [("call", "get_ring_summary", {"ring_id": case.ring_id}),
                 ("call", "get_ring_transactions", {"ring_id": case.ring_id, "max_txns": 50})],
                [("call", "find_ring_cycles", {"ring_id": case.ring_id}),
                 ("call", "trace_fund_hops", {"account_id": member, "direction": "out",
                                              "max_hops": 2}),
                 ("call", "find_shared_device_neighbors", {"account_id": member, "limit": 5})],
                [("text", f"TARGET RING: {case.ring_id}\nInvestigation complete.")],
            ],
            "casefile": [
                [("call", "get_ring_summary", {"ring_id": case.ring_id}),
                 ("call", "get_ring_transactions", {"ring_id": case.ring_id, "max_txns": 50})],
                [("text", md)],
            ],
        }
        llm = ScriptedLlm(script=script, requests=[])
        res = asyncio.run(rfd.generate_case_file(case.ring_id, model=llm, sessions=sessions))
        mcp_called = {c["tool"] for c in res["tool_calls"] if c["source"] == "mcp" and c["ok"]}
        decision = {"FREEZE": "approve", "ENHANCED_MONITORING": "escalate",
                    "DISMISS": "reject"}[case.expected_action]
        if not (res["verified"] and res["awaiting_decision"]
                and mcp_called == set(rfd.GRAPH_TOOL_NAMES)):
            failures.append(f"{case.case_id}: workflow failed pre-decision")
            continue
        out = asyncio.run(
            rfd.submit_decision(res["session_id"], res["interrupt_id"], decision,
                                "offline workflow eval", model=llm, sessions=sessions)
        )
        expected_status = case_store.DECISIONS[decision]
        if out["outcome"]["status"] == expected_status:
            passed += 1
        else:
            failures.append(f"{case.case_id}: unexpected outcome {out['outcome']}")

    return {"total": len(representative), "passed": passed, "failures": failures}


def _audit_committed_live_traces(demo_dir: pathlib.Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Audit the committed Stage 2 live `gemini-3.8-flash` traces in data/demo_sample/live_run/."""
    live_root = demo_dir / "live_run"
    run_dirs = sorted(p for p in live_root.iterdir() if p.is_dir()) if live_root.is_dir() else []
    first_run_verified = 0
    first_run_total = 0
    first_run_arith_caught = 0
    latest_by_ring: dict[str, dict[str, Any]] = {}

    if run_dirs:
        for trace_path in sorted(run_dirs[0].glob("R-*.json")):
            first_run_total += 1
            tr = json.loads(trace_path.read_text(encoding="utf-8"))
            if tr.get("verified"):
                first_run_verified += 1
            else:
                failed_names = {c["name"] for c in tr.get("verifier_checks", [])
                                if not c.get("passed")}
                if "evidence_amount_sum" in failed_names:
                    first_run_arith_caught += 1

    for rd in run_dirs:
        for trace_path in sorted(rd.glob("R-*.json")):
            latest_by_ring[trace_path.stem] = json.loads(trace_path.read_text(encoding="utf-8"))

    # Re-verify every final live trace against the real Demo Sample warehouse.
    from app.storage.backend import DuckDBBackend

    real_be = DuckDBBackend(demo_dir)
    live_cases = [c for c in GOLDEN_CASES if c.has_live_trace]
    final_verified = 0
    full_mcp_coverage = 0
    pattern_matches_detector = 0
    for case in live_cases:
        tr = latest_by_ring.get(case.ring_id)
        if not tr:
            continue
        vres = verify_case_file(tr["casefile_md"], target_ring_id=case.ring_id, backend=real_be)
        if vres.passed:
            final_verified += 1
        if set(tr.get("mcp_tools_called", [])) == set(rfd.GRAPH_TOOL_NAMES):
            full_mcp_coverage += 1
        if vres.summary and vres.summary["pattern"] == vres.detector_pattern:
            pattern_matches_detector += 1

    not_run_live = len(GOLDEN_CASES) - len(live_cases)
    return {
        "live_cases_evaluated": len(live_cases),
        "not_run_live_cases": not_run_live,
        "run1_pre_sum_tool_verified": f"{first_run_verified}/{first_run_total}",
        "run1_arithmetic_errors_caught": first_run_arith_caught,
        "final_verified_live": final_verified,
        "live_mcp_all_3_tools": full_mcp_coverage,
        "live_pattern_matched_detector": pattern_matches_detector,
    }


def run_offline_suite() -> dict[str, Any]:
    """Execute the full deterministic $0 golden evaluation suite with external network blocked."""
    with tempfile.TemporaryDirectory(prefix="fraudgraph_eval_") as tmp:
        work = pathlib.Path(tmp)
        with block_external_network(), eval_environment(work):
            mcp_res = _evaluate_mcp_tools()
            ver_res = _evaluate_verifier()
            wf_res = _evaluate_offline_workflow(work)
            live_audit = _audit_committed_live_traces()

    all_ok = (
        mcp_res["passed"] == mcp_res["total"]
        and ver_res["positive_passed"] == ver_res["positive_total"]
        and ver_res["structured_extraction_passed"] == ver_res["positive_total"]
        and ver_res["adversarial_rejected"] == ver_res["adversarial_total"]
        and wf_res["passed"] == wf_res["total"]
        and live_audit["final_verified_live"] == live_audit["live_cases_evaluated"]
        and live_audit["live_mcp_all_3_tools"] == live_audit["live_cases_evaluated"]
    )
    return {
        "mode": "offline_deterministic",
        "spend_usd": 0.0,
        "passed": all_ok,
        "golden_cases_total": len(GOLDEN_CASES),
        "mcp_graph_tools": mcp_res,
        "verifier_gate": ver_res,
        "offline_workflow_hitl": wf_res,
        "recorded_live_audit": live_audit,
    }


def estimate_live_spend(n_cases: int = len(GOLDEN_CASES),
                        price_in: float = INTRO_PRICE_IN,
                        price_out: float = INTRO_PRICE_OUT) -> dict[str, Any]:
    prompt_tokens = n_cases * EST_PROMPT_TOKENS_PER_CASE
    output_tokens = n_cases * EST_OUTPUT_TOKENS_PER_CASE
    est_usd = round(prompt_tokens / 1e6 * price_in + output_tokens / 1e6 * price_out, 2)
    return {
        "cases": n_cases,
        "model": rfd.MODEL,
        "estimated_prompt_tokens": prompt_tokens,
        "estimated_output_incl_thinking_tokens": output_tokens,
        "price_per_m_usd": {"input": price_in, "output_incl_thinking": price_out},
        "estimated_cost_usd": est_usd,
    }


async def _run_live_suite(budget_usd: float) -> dict[str, Any]:
    from scripts.stage2_live_run import FATAL_API_CODES, available_models, load_dotenv

    load_dotenv()
    rfd.configure_model_access()
    models = available_models()
    if rfd.MODEL not in models:
        raise RuntimeError(f"Model {rfd.MODEL!r} not returned by models.list()")

    spent, outcomes, stopped = 0.0, [], None
    with tempfile.TemporaryDirectory(prefix="fraudgraph_live_eval_") as tmp:
        work = pathlib.Path(tmp)
        credentials = {k: os.environ[k] for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY",
                                                  "GOOGLE_GENAI_USE_VERTEXAI",
                                                  "GOOGLE_CLOUD_PROJECT",
                                                  "GOOGLE_CLOUD_LOCATION")
                       if k in os.environ}
        with eval_environment(work):           # isolated DuckDB copy; env restored after
            os.environ.update(credentials)
            sessions = rfd.session_service(work / "live_sessions.sqlite")
            for case in GOLDEN_CASES:
                if stopped or spent >= budget_usd:
                    outcomes.append({"case_id": case.case_id,
                                     "skipped": stopped or "budget_reached"})
                    continue
                try:
                    res = await rfd.generate_case_file(case.ring_id, sessions=sessions)
                except Exception as exc:  # noqa: BLE001 - recorded; fatal codes stop the run
                    outcomes.append({"case_id": case.case_id,
                                     "error": f"{type(exc).__name__}: {exc}"[:300]})
                    if getattr(exc, "code", None) in FATAL_API_CODES:
                        stopped = f"API error {exc.code}; remaining cases not attempted"
                    continue
                cost = rfd.estimate_cost(res["usage_totals"], INTRO_PRICE_IN, INTRO_PRICE_OUT)
                spent += cost
                mcp_ok = sorted({c["tool"] for c in res["tool_calls"]
                                 if c["source"] == "mcp" and c["ok"]})
                outcomes.append({
                    "case_id": case.case_id, "ring_id": case.ring_id,
                    "verified": res["verified"], "mcp_tools_called": mcp_ok,
                    "recommended_action": (res["verification"].get("summary") or {}).get(
                        "recommended_action"),
                    "expected_action": case.expected_action, "cost_usd": cost,
                })
    return {"mode": "live", "model": rfd.MODEL, "estimated_spend_usd": round(spent, 4),
            "budget_usd": budget_usd, "stopped": stopped, "cases": outcomes}


def format_markdown_report(report: dict[str, Any]) -> str:
    mcp_r = report["mcp_graph_tools"]
    ver_r = report["verifier_gate"]
    wf_r = report["offline_workflow_hitl"]
    live_r = report["recorded_live_audit"]
    lines = [
        "# FraudGraph Golden Evaluation Report",
        "",
        f"- **Mode:** `{report['mode']}` · **API spend:** `${report['spend_usd']:.2f}` "
        f"· **Overall:** `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- **Golden dataset:** `{report['golden_cases_total']}` cases (10 fraud rings across "
        "all 5 topologies, 1 noisy mixed community, 3 zero-mule high-volume benign decoys)",
        "",
        "| Check / Capability | Result | Provenance |",
        "|---|---|---|",
        f"| FastMCP graph-tools invariants & zero GT leakage | "
        f"`{mcp_r['passed']}/{mcp_r['total']}` | `offline deterministic ($0)` |",
        f"| Hardened verifier — valid golden case files accepted | "
        f"`{ver_r['positive_passed']}/{ver_r['positive_total']}` | `offline deterministic ($0)` |",
        f"| Hardened verifier — stored pattern & action from the summary block, not "
        f"negated prose | "
        f"`{ver_r['structured_extraction_passed']}/{ver_r['positive_total']}` | "
        "`offline deterministic ($0)` |",
        f"| Hardened verifier — adversarial corruptions rejected | "
        f"`{ver_r['adversarial_rejected']}/{ver_r['adversarial_total']}` | "
        "`offline deterministic ($0)` |",
        f"| End-to-end ADK + stdio MCP + SQLite HITL resume (scripted model; all three "
        f"decision paths) | "
        f"`{wf_r['passed']}/{wf_r['total']}` | `offline deterministic ($0)` |",
        f"| Live `{rfd.MODEL}` — all 3 FastMCP tools invoked | "
        f"`{live_r['live_mcp_all_3_tools']}/{live_r['live_cases_evaluated']}` | "
        "`verified live` (committed traces) |",
        f"| Live `{rfd.MODEL}` — verifier pass pre `sum_transaction_amounts` | "
        f"`{live_r['run1_pre_sum_tool_verified']}` "
        f"(`{live_r['run1_arithmetic_errors_caught']}` arithmetic errors caught) | "
        "`verified live` (Run 1 traces) |",
        f"| Live `{rfd.MODEL}` — final verifier pass with `sum_transaction_amounts` | "
        f"`{live_r['final_verified_live']}/{live_r['live_cases_evaluated']}` | "
        "`verified live` (committed Demo Sample) |",
        f"| Live `{rfd.MODEL}` — remaining 9 golden cases (5 fraud + 1 mixed + 3 decoys) | "
        f"`0/{live_r['not_run_live_cases']}` run live | `not run live (offline only)` |",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--live", action="store_true",
                    help="Run live against FRAUDGRAPH_MODEL (requires --confirm-spend)")
    ap.add_argument("--confirm-spend", action="store_true",
                    help="Explicitly approve the estimated live token spend")
    ap.add_argument("--budget-usd", type=float, default=2.50,
                    help="Hard USD cap for --live runs (default: 2.50)")
    ap.add_argument("--json-out", help="Optional path to write the JSON report")
    args = ap.parse_args(argv)

    if args.live:
        est = estimate_live_spend()
        if not args.confirm_spend:
            print("[spend-gate] Refusing --live run without --confirm-spend. Estimated cost:")
            print(json.dumps(est, indent=2))
            return 2
        live_report = asyncio.run(_run_live_suite(args.budget_usd))
        if args.json_out:
            pathlib.Path(args.json_out).write_text(json.dumps(live_report, indent=2),
                                                   encoding="utf-8")
        print(json.dumps(live_report, indent=2))
        return 0

    report = run_offline_suite()
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(format_markdown_report(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
