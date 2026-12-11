"""Writes a verified case file and the analyst's decision to the warehouse.

Only case files that passed app/agents/verifier.py are stored. Pattern, recommended
action and evidence txn_ids come from the verified structured summary, never from
prose. One case_files row and one analyst_decisions row are written per decision.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from app.agents.verifier import VerificationResult
from app.storage import get_backend

DECISIONS = {"approve": "approved", "reject": "rejected", "escalate": "escalated"}


def record_case_decision(verification: VerificationResult | dict[str, Any], decision: str,
                         note: str, model: str, backend=None,
                         now: dt.datetime | None = None) -> dict[str, Any]:
    v = verification.to_dict() if isinstance(verification, VerificationResult) else verification
    if not v.get("passed") or not v.get("summary"):
        raise ValueError("only case files that passed verification can be recorded")
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {sorted(DECISIONS)}, not {decision!r}")
    be = backend or get_backend()
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)
    s = v["summary"]
    status = DECISIONS[decision]
    be.append("case_files", [{
        "ring_id": s["ring_id"], "created_at": now, "pattern": s["pattern"],
        "narrative_md": v["narrative_md"], "evidence_txn_ids": list(s["evidence_txn_ids"]),
        "recommended_action": s["recommended_action"], "model": model, "status": status}])
    be.append("analyst_decisions", [{"ring_id": s["ring_id"], "decision": decision,
                                     "note": note, "decided_at": now}])
    return {"ring_id": s["ring_id"], "status": status, "pattern": s["pattern"],
            "recommended_action": s["recommended_action"], "decided_at": now.isoformat()}
