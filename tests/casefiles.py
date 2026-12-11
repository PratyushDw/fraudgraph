"""Builds case files from real Demo Sample rows, for verifier and workflow tests."""

from __future__ import annotations

import json

from app.agents import warehouse_tools as wt


def valid_case_file(ring_id: str, n_rows: int = 6, pattern: str | None = None,
                    action: str = "FREEZE", prose_extra: str = "") -> str:
    """A case file every verifier check accepts, built from the warehouse itself."""
    ring = wt.get_ring_summary(ring_id)["ring"]
    txns = wt.get_ring_transactions(ring_id)["transactions"][:n_rows]
    total = round(sum(t["amount"] for t in txns), 2)
    table = "\n".join(
        f"| {t['txn_id']} | {t['ts']} | {t['src_account']} | {t['dst_account']} | "
        f"{t['amount']:,.2f} | {t['channel']} |" for t in txns)
    first = txns[0]
    summary = {"ring_id": ring_id, "pattern": pattern or ring["pattern_label"],
               "recommended_action": action, "evidence_txn_ids": [t["txn_id"] for t in txns],
               "ring_total_amount": ring["total_amount"], "evidence_amount_sum": total}
    return f"""# Case File: {ring_id}
## Pattern Classification
{prose_extra} Classified as {summary['pattern']} (density {ring['density']}).
## Money-Flow Narrative
Funds enter at {first['src_account']} and move to {first['dst_account']} ({first['txn_id']}).
## Evidence Table
| txn_id | ts | src | dst | amount | channel |
|---|---|---|---|---|---|
{table}
## Financial Exposure
Ring total_amount: {ring['total_amount']:,.2f}
Evidence Table sum: {total:,.2f}
## Recommended Action
{action}. The evidence supports it.

```json
{json.dumps(summary)}
```
"""
