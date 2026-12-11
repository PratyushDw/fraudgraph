"""app/agents/verifier.py — the four bypasses fixed, plus row and sum checks ($0)."""

import json
import re

import pytest
from casefiles import valid_case_file

from app.agents import case_store
from app.agents.verifier import parse_evidence_table, verify_case_file
from app.storage import get_backend

RINGS = {"CYCLE": "R-bench-1m-20261211T153635-78",
         "SMURF_FAN_IN": "R-bench-1m-20261211T153635-81",
         "MULE_CHAIN": "R-bench-1m-20261211T153635-87",
         "DORMANT_BURST": "R-bench-1m-20261211T153635-98"}
RING = RINGS["CYCLE"]


def _failed(md, ring=RING):
    return set(verify_case_file(md, ring).failed())


def _set_summary(md, **changes):
    head, block = md.rsplit("```json", 1)
    summary = json.loads(block.split("```")[0])
    summary.update(changes)
    return f"{head}```json\n{json.dumps(summary)}\n```\n"


@pytest.mark.parametrize("ring", sorted(RINGS.values()))
def test_valid_case_files_pass_every_check(ring):
    res = verify_case_file(valid_case_file(ring), ring)
    assert res.passed, res.failed()
    assert len(res.checks) == 10 and res.summary["ring_id"] == ring


# 1. Fail closed on zero citations ---------------------------------------------------
def test_zero_citations_fail_closed():
    md = "# Case File\n## Pattern Classification\nLooks like a CYCLE.\n"
    assert {"citations_present", "cited_ids_exist", "structured_summary",
            "evidence_table"} <= _failed(md)


def test_old_gate_would_have_passed_zero_citations():
    # the pre-Phase-2 regexes found nothing to check here, so nothing was "missing"
    md = "# Case File\nCYCLE ring; freeze it."
    assert not re.findall(r"\bT\d{3,}\b", md) and not verify_case_file(md, RING).passed


# 2. IDs of every length --------------------------------------------------------------
def test_short_fabricated_ids_are_caught():
    md = valid_case_file(RING).replace("Funds enter at",
                                       "Funds (see T12 and A9) enter at")
    res = verify_case_file(md, RING)
    assert "T12" in res.missing_txns and "A9" in res.missing_accounts
    assert "cited_ids_exist" in res.failed()
    assert not re.findall(r"\bT\d{3,}\b", "T12")        # the old regex skipped them


# 3. Ring membership, row attributes and sums -----------------------------------------
def test_transaction_from_another_ring_fails_membership():
    other = get_backend().query("SELECT txn_id FROM {transactions} WHERE src_account = "
                                "'A51297' LIMIT 1")
    md = valid_case_file(RING).replace("Funds enter at",
                                       f"Also see {other[0]['txn_id']}. Funds enter at")
    assert _failed(md) == {"ring_membership"}


def test_unrelated_real_account_fails_membership():
    md = valid_case_file(RING).replace("Funds enter at", "Linked to A1. Funds enter at")
    assert _failed(md) == {"ring_membership"}


@pytest.mark.parametrize("field,bad", [("amount", "1.00"), ("dst", "A51291"),
                                       ("ts", "2026-01-01 00:00:00"), ("channel", "CASH_IN")])
def test_tampered_evidence_row_fails(field, bad):
    md = valid_case_file(RING)
    rows, _ = parse_evidence_table(md)
    r = rows[0]
    cells = [r["txn_id"], r["ts"], r["src"], r["dst"], r["amount"], r["channel"]]
    idx = ["txn_id", "ts", "src", "dst", "amount", "channel"].index(field)
    if cells[idx] == bad:
        pytest.skip("value already equal")
    old_line = "| " + " | ".join(cells) + " |"
    cells[idx] = bad
    md = md.replace(old_line, "| " + " | ".join(cells) + " |")
    assert "evidence_rows_match" in _failed(md)


def test_amount_within_tolerance_passes_and_beyond_fails():
    md = valid_case_file(RING)
    stated = json.loads(md.rsplit("```json", 1)[1].split("```")[0])["evidence_amount_sum"]
    assert verify_case_file(_set_summary(md, evidence_amount_sum=stated + 0.005), RING).summary
    bad = _set_summary(md, evidence_amount_sum=round(stated + 0.02, 2))
    assert "evidence_amount_sum" in _failed(bad)


def test_wrong_ring_total_fails():
    md = _set_summary(valid_case_file(RING), ring_total_amount=1.0)
    assert "ring_total_amount" in _failed(md)


def test_exposure_section_must_state_the_verified_values():
    md = valid_case_file(RING)
    body = md.split("## Financial Exposure")[1].split("## Recommended Action")[0]
    md = md.replace(body, "\nRing total_amount: 999.00\nEvidence Table sum: 1.00\n")
    assert _failed(md) == {"exposure_section"}


def test_evidence_ids_must_match_table_and_ring():
    md = _set_summary(valid_case_file(RING), evidence_txn_ids=["T998718"])
    assert "evidence_table" in _failed(md)
    other = _set_summary(valid_case_file(RING), ring_id=RINGS["SMURF_FAN_IN"])
    assert "ring_id_matches_target" in _failed(other)


# 4. Structured pattern, never scraped from prose -------------------------------------
def test_negated_pattern_in_prose_is_not_misfiled(demo_copy):
    md = valid_case_file(RING, pattern="CYCLE",
                         prose_extra="Not a SMURF_FAN_IN or a MULE_CHAIN; this is a CYCLE.")
    res = verify_case_file(md, RING)
    assert res.passed and res.summary["pattern"] == "CYCLE"
    legacy = re.search(r"\b(CYCLE|MULE_CHAIN|SMURF_FAN_IN|DISPERSAL_FAN_OUT|DORMANT_BURST)\b",
                       md).group(1)
    assert legacy == "SMURF_FAN_IN"                     # what the old persist() stored
    info = case_store.record_case_decision(res, "approve", "ok", model="scripted")
    row = get_backend().query("SELECT pattern, recommended_action, evidence_txn_ids, status "
                              "FROM {case_files}")[0]
    assert info["pattern"] == row["pattern"] == "CYCLE" and row["status"] == "approved"
    assert row["evidence_txn_ids"] == res.summary["evidence_txn_ids"]
    assert "```json" not in get_backend().query("SELECT narrative_md FROM {case_files}")[0][
        "narrative_md"]


@pytest.mark.parametrize("bad", [{"pattern": "NOT_A_PATTERN"}, {"recommended_action": "WAIT"},
                                 {"evidence_txn_ids": []}, {"evidence_txn_ids": ["A1"]},
                                 {"extra": 1}])
def test_invalid_summary_fails_closed(bad):
    assert "structured_summary" in _failed(_set_summary(valid_case_file(RING), **bad))


def test_store_refuses_unverified_or_unknown_decisions(demo_copy):
    res = verify_case_file("no evidence", RING)
    with pytest.raises(ValueError):
        case_store.record_case_decision(res, "approve", "", model="m")
    ok = verify_case_file(valid_case_file(RING), RING)
    with pytest.raises(ValueError):
        case_store.record_case_decision(ok, "maybe", "", model="m")
    assert get_backend().query("SELECT count(*) AS n FROM {case_files}")[0]["n"] == 0


# Graph-tool findings in prose; Evidence Table stays strict ---------------------------
def _outside_hop(ring):
    """A trace hop from a ring member where neither side is a member."""
    from app.mcp_server import graph_tools as g
    members = set(g.ring_members(ring))
    for m in sorted(members):
        for direction in ("in", "out"):
            for h in g.trace_fund_hops(m, direction, 3)["hops"]:
                if h["src"] not in members and h["dst"] not in members:
                    return h
    raise AssertionError("no outside hop found")


def test_multi_hop_trace_citations_in_prose_pass():
    h = _outside_hop(RING)
    md = valid_case_file(RING).replace(
        "Funds enter at", f"Traced onward via {h['txn_id']} from {h['src']} to {h['dst']}. "
                          "Funds enter at")
    res = verify_case_file(md, RING)
    assert res.passed, res.failed()
    assert "accepted via the graph tools" in [c for c in res.checks
                                              if c.name == "ring_membership"][0].detail


def test_shared_device_neighbor_citation_passes():
    from app.mcp_server import graph_tools as g
    be = get_backend()
    for ring in sorted(RINGS.values()) + ["R-bench-1m-20261211T153635-37"]:
        members = set(g.ring_members(ring))
        counterparties = {r["a"] for r in be.query(
            f"SELECT src_account AS a FROM {{transactions}} WHERE {be.in_list('dst_account', 'm')} "
            f"UNION SELECT dst_account AS a FROM {{transactions}} "
            f"WHERE {be.in_list('src_account', 'm')}", m=sorted(members))}
        for m in sorted(members):
            for n in g.find_shared_device_neighbors(m, 100)["neighbors"]:
                if n["account_id"] not in members | counterparties:
                    md = valid_case_file(ring).replace(
                        "Funds enter at", f"{n['account_id']} shares device "
                                          f"{n['shared_device_ids'][0]}. Funds enter at")
                    assert verify_case_file(md, ring).passed
                    return
    pytest.skip("no device neighbour beyond direct counterparties in these rings")


def test_outside_transaction_in_evidence_table_still_fails():
    h = _outside_hop(RING)
    md = valid_case_file(RING)
    rows, _ = parse_evidence_table(md)
    row = (f"| {h['txn_id']} | {h['ts']} | {h['src']} | {h['dst']} | {h['amount']:,.2f} | "
           f"{h['channel']} |")
    last = [ln for ln in md.splitlines() if ln.startswith(f"| {rows[-1]['txn_id']} ")][0]
    md = md.replace(last, last + "\n" + row)
    summary = json.loads(md.rsplit("```json", 1)[1].split("```")[0])
    md = _set_summary(md, evidence_txn_ids=summary["evidence_txn_ids"] + [h["txn_id"]],
                      evidence_amount_sum=round(summary["evidence_amount_sum"] + h["amount"], 2))
    assert "ring_membership" in _failed(md)


# Common Markdown styling --------------------------------------------------------------
def test_styled_markdown_is_parsed():
    md = valid_case_file(RING)
    rows, _ = parse_evidence_table(md)
    styled = md.replace("## Evidence Table", "### 3. Evidence Table")
    styled = styled.replace("| txn_id | ts | src | dst | amount | channel |",
                            "| **Transaction ID** | `Timestamp` | From | To | Amount | "
                            "**Channel** |")
    for r in rows:
        plain = f"| {r['txn_id']} | {r['ts']} | {r['src']} | {r['dst']}"
        styled = styled.replace(plain, f"| `{r['txn_id']}` | {r['ts']} | **{r['src']}** | "
                                       f"`{r['dst']}`")
    styled = styled.replace("## Financial Exposure", "## **4. Financial Exposure**")
    assert styled != md
    res = verify_case_file(styled, RING)
    assert res.passed, [(c.name, c.detail) for c in res.checks if not c.passed]


def test_summary_block_numbers_cannot_satisfy_exposure():
    md = valid_case_file(RING)
    body = md.split("## Financial Exposure")[1].split("```json")[0]
    md = md.replace(body, "\nSee the summary below.\n\n")      # no Recommended Action heading
    assert "exposure_section" in _failed(md)
