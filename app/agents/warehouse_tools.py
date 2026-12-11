"""Warehouse lookups the fraud_desk agents call as ADK function tools.

Parameterized queries through app/storage/backend.py, so they run on the local Demo
Sample (DuckDB) or BigQuery. Same four lookups the hackathon build served from MCP
Toolbox for Databases. None of them return the generator's ground-truth columns
(is_mule_gt, is_fraud_gt) or its `ground_truth` ring assignments.
"""

from __future__ import annotations

from typing import Any

from app.storage import get_backend

MAX_RINGS = 20
MAX_TXNS = 200


def _ts(value) -> str | None:
    return value.strftime("%Y-%m-%d %H:%M:%S") if value is not None else None


def _round(row: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}


def list_top_rings(max_rings: int = 10) -> dict[str, Any]:
    """List detected fraud rings ranked by investigation priority (risk_score x total_amount).

    Args:
        max_rings: How many rings to return (1-20).

    Returns ring_id, pattern_label, risk_score, n_accounts, n_txns and total_amount.
    """
    n = max(1, min(MAX_RINGS, int(max_rings)))
    rows = get_backend().query(
        "SELECT ring_id, pattern_label, risk_score, n_accounts, n_txns, total_amount "
        "FROM {ring_features} ORDER BY risk_score * total_amount DESC, ring_id LIMIT @n", n=n)
    return {"rings": [_round(r) for r in rows]}


def get_ring_summary(ring_id: str) -> dict[str, Any]:
    """Full feature row for one detected ring: size, transaction count, total amount,
    density, cyclicity, fan-in ratio, burstiness, pattern label and risk score.

    Args:
        ring_id: The ring to summarize (from list_top_rings).
    """
    rows = get_backend().query(
        "SELECT ring_id, n_accounts, n_txns, total_amount, density, cyclicity, fanin_ratio, "
        "burstiness, pattern_label, risk_score FROM {ring_features} WHERE ring_id = @ring_id",
        ring_id=ring_id)
    if not rows:
        return {"ring_id": ring_id, "error": "no ring with this ring_id"}
    return {"ring": _round(rows[0])}


def get_ring_transactions(ring_id: str, max_txns: int = 200) -> dict[str, Any]:
    """Transactions touching any member account of a detected ring, oldest first. Every
    txn_id returned is real and can be cited as case-file evidence.

    Args:
        ring_id: The ring whose member transactions to fetch.
        max_txns: Maximum transactions to return (1-200).
    """
    n = max(1, min(MAX_TXNS, int(max_txns)))
    be = get_backend()
    members = [r["account_id"] for r in be.query(
        "SELECT DISTINCT account_id FROM {ring_assignments} "
        "WHERE ring_id = @ring_id AND method <> 'ground_truth'", ring_id=ring_id)]
    if not members:
        return {"ring_id": ring_id, "error": "no detected members for this ring_id"}
    rows = be.query(
        "SELECT txn_id, ts, src_account, dst_account, amount, channel, device_id "
        f"FROM {{transactions}} WHERE {be.in_list('src_account', 'm')} "
        f"OR {be.in_list('dst_account', 'm')} ORDER BY ts, txn_id LIMIT @n", m=members, n=n)
    return {"ring_id": ring_id, "member_accounts": sorted(members),
            "transactions": [dict(_round(r), ts=_ts(r["ts"])) for r in rows]}


def get_account_profile(account_id: str) -> dict[str, Any]:
    """Profile for one account: creation date, geo, base risk, plus observed in/out
    transaction counts and amounts. Ground-truth labels are not exposed.

    Args:
        account_id: The account to profile.
    """
    rows = get_backend().query(
        "SELECT a.account_id, a.created_at, a.geo, a.base_risk, "
        "(SELECT count(*) FROM {transactions} t WHERE t.src_account = @a) AS out_txns, "
        "(SELECT round(coalesce(sum(t.amount), 0), 2) FROM {transactions} t "
        " WHERE t.src_account = @a) AS out_amount, "
        "(SELECT count(*) FROM {transactions} t WHERE t.dst_account = @a) AS in_txns, "
        "(SELECT round(coalesce(sum(t.amount), 0), 2) FROM {transactions} t "
        " WHERE t.dst_account = @a) AS in_amount "
        "FROM {accounts} a WHERE a.account_id = @a", a=account_id)
    if not rows:
        return {"account_id": account_id, "error": "no account with this account_id"}
    row = _round(rows[0])
    row["created_at"] = _ts(row["created_at"])
    return {"account": row}


def sum_transaction_amounts(txn_ids: list[str]) -> dict[str, Any]:
    """Exact total of the given transactions' amounts, computed by the warehouse. Use it
    for any sum you state (such as the Evidence Table total) instead of adding numbers
    yourself.

    Args:
        txn_ids: The transaction ids to total (each counted once).
    """
    ids = sorted(set(txn_ids))
    be = get_backend()
    rows = be.query(f"SELECT txn_id, amount FROM {{transactions}} "
                    f"WHERE {be.in_list('txn_id', 'ids')}", ids=ids) if ids else []
    found = {r["txn_id"] for r in rows}
    return {"n_txns": len(rows), "sum": round(sum(float(r["amount"]) for r in rows), 2),
            "missing_txn_ids": [t for t in ids if t not in found]}


TRIAGE_TOOLS = (list_top_rings, get_ring_summary)
INVESTIGATOR_TOOLS = (get_ring_summary, get_ring_transactions, get_account_profile)
CASEFILE_TOOLS = (get_ring_summary, get_ring_transactions, sum_transaction_amounts)
