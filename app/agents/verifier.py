"""Deterministic grounding gate for agent-written case files.

A case file is accepted only if every check below passes (fail closed):

  structured_summary      the closing ```json block parses into CaseFileSummary
  ring_id_matches_target  the summary is about the ring that was investigated
  citations_present       at least one txn_id is cited
  cited_ids_exist         every cited txn_id (T<digits>) and account_id (A<digits>), of
                          any length, exists in the warehouse
  ring_membership         every Evidence Table transaction touches a detected member of the
                          ring. Other cited transactions and accounts must touch a member,
                          be a member or direct counterparty, or be returned by the graph
                          tools (fund traces, shared devices) started from the members
  evidence_table          the Evidence Table parses, has no duplicates, and lists exactly
                          the summary's evidence_txn_ids
  evidence_rows_match     each table row's ts / src / dst / amount / channel equals the
                          warehouse row (amount within 0.01, time to the second)
  ring_total_amount       the summary's ring total equals ring_features.total_amount
  evidence_amount_sum     the summary's evidence sum equals the warehouse sum of the
                          evidence transactions (within 0.01)
  exposure_section        the Financial Exposure section states both verified values

Pattern and recommended action are read from the structured summary only, never
scraped from prose, so "Not a SMURF_FAN_IN, this is a CYCLE" can't be misfiled. The
Evidence Table and sections are read from the narrative without the summary block, and
tolerate common Markdown styling: numbered or bold headings, ## or ###, backticked or
bold cells, and usual header names (Transaction ID, Timestamp, Source/From, To...).
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.storage import get_backend

PATTERNS = ("CYCLE", "MULE_CHAIN", "SMURF_FAN_IN", "DISPERSAL_FAN_OUT", "DORMANT_BURST",
            "UNCLASSIFIED")
ACTIONS = ("FREEZE", "ENHANCED_MONITORING", "DISMISS")
TOLERANCE = 0.01

TXN_ID = re.compile(r"\bT\d+\b")
ACCOUNT_ID = re.compile(r"\bA\d+\b")
_JSON_BLOCK = re.compile(r"```json\s*(.*?)```", re.S | re.I)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_STYLING = re.compile(r"^[\s*_`]+|[\s*_`]+$")
_SEPARATOR = re.compile(r"^\|?[\s:\-|]+\|?$")
HEADER_ALIASES = {
    "txn_id": ("txn_id", "txn", "txnid", "transaction_id", "transaction"),
    "ts": ("ts", "timestamp", "time", "datetime", "date_time"),
    "src": ("src", "source", "from", "src_account", "source_account", "from_account",
            "sender"),
    "dst": ("dst", "destination", "to", "dst_account", "destination_account", "to_account",
            "receiver", "recipient"),
    "amount": ("amount", "amt", "value"),
    "channel": ("channel",),
}


class CaseFileSummary(BaseModel):
    """The machine-readable block that closes every case file."""

    model_config = ConfigDict(extra="forbid")

    ring_id: str
    pattern: Literal[PATTERNS]
    recommended_action: Literal[ACTIONS]
    evidence_txn_ids: list[str] = Field(min_length=1)
    ring_total_amount: float
    evidence_amount_sum: float

    @field_validator("evidence_txn_ids")
    @classmethod
    def _txn_ids(cls, ids: list[str]) -> list[str]:
        bad = [i for i in ids if not TXN_ID.fullmatch(i)]
        if bad:
            raise ValueError(f"not txn_ids: {bad}")
        if len(set(ids)) != len(ids):
            raise ValueError("evidence_txn_ids has duplicates")
        return ids


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class VerificationResult:
    passed: bool
    ring_id: str | None
    checks: list[Check]
    summary: dict[str, Any] | None
    narrative_md: str
    cited_txn_ids: list[str] = field(default_factory=list)
    cited_account_ids: list[str] = field(default_factory=list)
    missing_txns: list[str] = field(default_factory=list)
    missing_accounts: list[str] = field(default_factory=list)
    detector_pattern: str | None = None

    def failed(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_case_file(casefile_md: str) -> tuple[str, str | None]:
    """(narrative markdown without the summary block, the last ```json block or None)."""
    blocks = list(_JSON_BLOCK.finditer(casefile_md or ""))
    if not blocks:
        return (casefile_md or "").strip(), None
    last = blocks[-1]
    narrative = (casefile_md[:last.start()] + casefile_md[last.end():]).strip()
    return narrative, last.group(1).strip()


def parse_summary(casefile_md: str) -> tuple[CaseFileSummary | None, str]:
    _, raw = split_case_file(casefile_md)
    if raw is None:
        return None, "no closing ```json summary block"
    try:
        return CaseFileSummary.model_validate(json.loads(raw)), "ok"
    except json.JSONDecodeError as e:
        return None, f"summary block is not valid JSON: {e}"
    except ValidationError as e:
        return None, "summary block invalid: " + "; ".join(
            f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())


def section(markdown: str, title: str) -> str:
    """Body of the `## <title>` section (## or ###, optionally numbered or bold), up to
    the next heading of level 1-3, or ''."""
    m = re.search(rf"^#{{2,3}}[ \t]*[*_`]*[ \t]*(?:\d+[.)][ \t]*)?[*_`]*[ \t]*{re.escape(title)}\b"
                  rf"[^\n]*\n(.*?)(?=^#{{1,3}}[ \t]|\Z)", markdown or "", re.S | re.M | re.I)
    return m.group(1).strip() if m else ""


def _clean(cell: str) -> str:
    return _STYLING.sub("", cell)


def _canonical(header: str) -> str:
    key = re.sub(r"[\s\-]+", "_", _clean(header).lower())
    for name, aliases in HEADER_ALIASES.items():
        if key in aliases:
            return name
    return key


def parse_evidence_table(markdown: str) -> tuple[list[dict[str, str]], str]:
    body = section(markdown, "Evidence Table")
    lines = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("|")]
    lines = [ln for ln in lines if not _SEPARATOR.match(ln)]
    if len(lines) < 2:
        return [], "no Evidence Table with a header and at least one row"
    header = [_canonical(c) for c in lines[0].strip("|").split("|")]
    need = list(HEADER_ALIASES)
    if [h for h in need if h not in header]:
        return [], f"Evidence Table header must include {need}, got {header}"
    rows = []
    for ln in lines[1:]:
        cells = [_clean(c) for c in ln.strip("|").split("|")]
        if len(cells) != len(header):
            return [], f"malformed Evidence Table row: {ln}"
        rows.append(dict(zip(header, cells)))
    return rows, "ok"


def _amount(text: str) -> float | None:
    nums = _NUMBER.findall(str(text))
    return float(nums[0].replace(",", "")) if len(nums) == 1 else None


def _timestamp(text: str) -> dt.datetime | None:
    s = str(text).strip().replace("T", " ").removesuffix("Z").removesuffix(" UTC").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= TOLERANCE + 1e-9


def verify_case_file(casefile_md: str, target_ring_id: str | None = None,
                     backend=None) -> VerificationResult:
    be = backend or get_backend()
    checks: list[Check] = []

    def check(name: str, ok: Any, detail: str = "") -> None:
        checks.append(Check(name, bool(ok), detail))

    narrative, _ = split_case_file(casefile_md)
    summary, why = parse_summary(casefile_md)
    check("structured_summary", summary, why)
    ring_id = target_ring_id or (summary.ring_id if summary else None)
    check("ring_id_matches_target", summary and ring_id and summary.ring_id == ring_id,
          f"summary ring_id={summary.ring_id if summary else None}, target={ring_id}")

    text = casefile_md or ""
    txn_ids = sorted(set(TXN_ID.findall(text)))
    acct_ids = sorted(set(ACCOUNT_ID.findall(text)))
    check("citations_present", txn_ids,
          f"{len(txn_ids)} txn_ids and {len(acct_ids)} account_ids cited")

    txns = {r["txn_id"]: r for r in be.query(
        "SELECT txn_id, ts, src_account, dst_account, amount, channel FROM {transactions} "
        f"WHERE {be.in_list('txn_id', 'ids')}", ids=txn_ids)} if txn_ids else {}
    accts = {r["account_id"] for r in be.query(
        f"SELECT account_id FROM {{accounts}} WHERE {be.in_list('account_id', 'ids')}",
        ids=acct_ids)} if acct_ids else set()
    missing_t = [t for t in txn_ids if t not in txns]
    missing_a = [a for a in acct_ids if a not in accts]
    check("cited_ids_exist", txn_ids and not missing_t and not missing_a,
          f"missing txn_ids={missing_t}, missing account_ids={missing_a}")

    members = {r["account_id"] for r in be.query(
        "SELECT DISTINCT account_id FROM {ring_assignments} "
        "WHERE ring_id = @r AND method <> 'ground_truth'", r=ring_id)} if ring_id else set()
    rows, why = parse_evidence_table(narrative)
    table_ids = [r["txn_id"] for r in rows]
    evidence = set(table_ids) | set(summary.evidence_txn_ids if summary else [])
    outside = [t for t, r in txns.items()
               if r["src_account"] not in members and r["dst_account"] not in members]
    evidence_outside = sorted(t for t in outside if t in evidence)
    others = [a for a in acct_ids if a in accts and a not in members]
    linked: set[str] = set()
    if others and members:
        for r in be.query(
                "SELECT src_account, dst_account FROM {transactions} WHERE "
                f"({be.in_list('src_account', 'o')} AND {be.in_list('dst_account', 'm')}) OR "
                f"({be.in_list('dst_account', 'o')} AND {be.in_list('src_account', 'm')})",
                o=others, m=sorted(members)):
            linked.update({r["src_account"], r["dst_account"]})
    prose_txns = [t for t in outside if t not in evidence]
    far_accounts = [a for a in others if a not in linked]
    tool_accounts: set[str] = set()
    tool_txns: set[str] = set()
    if members and (prose_txns or far_accounts):
        from app.mcp_server.graph_tools import tool_reachable
        tool_accounts, tool_txns = tool_reachable(ring_id)
    unreached_txns = sorted(t for t in prose_txns if t not in tool_txns)
    unreached_accounts = sorted(a for a in far_accounts if a not in tool_accounts)
    check("ring_membership",
          members and not evidence_outside and not unreached_txns and not unreached_accounts,
          f"{len(members)} detected members; evidence txns not touching the ring="
          f"{evidence_outside}; other txns not touching the ring or found by the graph "
          f"tools={unreached_txns}; accounts that are not members, direct counterparties or "
          f"found by the graph tools={unreached_accounts} "
          f"({len(set(prose_txns) & tool_txns)} txns and "
          f"{len(set(far_accounts) & tool_accounts)} accounts accepted via the graph tools)")

    same_set = summary is not None and set(table_ids) == set(summary.evidence_txn_ids)
    check("evidence_table", rows and len(set(table_ids)) == len(table_ids) and same_set,
          why if not rows else f"{len(rows)} rows; matches summary evidence_txn_ids={same_set}")

    mismatches = []
    for r in rows:
        w = txns.get(r["txn_id"])
        if w is None:
            mismatches.append(f"{r['txn_id']}: not in warehouse")
            continue
        for col, ok in (("src", r["src"] == w["src_account"]),
                        ("dst", r["dst"] == w["dst_account"]),
                        ("channel", r["channel"].upper() == str(w["channel"]).upper()),
                        ("amount", _close(_amount(r["amount"]), float(w["amount"]))),
                        ("ts", _timestamp(r["ts"]) == w["ts"].replace(microsecond=0))):
            if not ok:
                mismatches.append(f"{r['txn_id']}.{col}")
    check("evidence_rows_match", rows and not mismatches, f"mismatches={mismatches}")

    feat = be.query("SELECT total_amount, pattern_label FROM {ring_features} "
                    "WHERE ring_id = @r", r=ring_id) if ring_id else []
    ring_total = float(feat[0]["total_amount"]) if feat else None
    check("ring_total_amount", summary and _close(summary.ring_total_amount, ring_total),
          f"stated={summary.ring_total_amount if summary else None}, warehouse={ring_total}")

    ev_sum = None
    if summary and all(t in txns for t in summary.evidence_txn_ids):
        ev_sum = round(sum(float(txns[t]["amount"]) for t in summary.evidence_txn_ids), 2)
    check("evidence_amount_sum", summary and _close(summary.evidence_amount_sum, ev_sum),
          f"stated={summary.evidence_amount_sum if summary else None}, warehouse={ev_sum}")

    stated = [float(n.replace(",", "")) for n in _NUMBER.findall(
        section(narrative, "Financial Exposure"))]
    check("exposure_section",
          any(_close(n, ring_total) for n in stated) and any(_close(n, ev_sum) for n in stated),
          f"Financial Exposure must state ring total {ring_total} and evidence sum {ev_sum}")

    return VerificationResult(
        passed=all(c.passed for c in checks), ring_id=ring_id, checks=checks,
        summary=summary.model_dump() if summary else None, narrative_md=narrative,
        cited_txn_ids=txn_ids, cited_account_ids=acct_ids, missing_txns=missing_t,
        missing_accounts=missing_a, detector_pattern=feat[0]["pattern_label"] if feat else None)
