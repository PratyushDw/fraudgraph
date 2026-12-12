"""Golden evaluation dataset for FraudGraph (14 cases: 5 fraud topologies +mixed/benign decoys).

Ten fraud cases (two per injected topology) and one noisy mixed Leiden community (`-32`,
85 legitimate accounts merged with an embedded 4-account loop) come directly from the
committed Demo Sample. Three zero-mule high-volume benign decoys (`R-eval-decoy-payroll`,
`R-eval-decoy-merchant`, `R-eval-decoy-billsplit`) are materialized into a temporary
overlay directory at eval time so the committed `data/demo_sample/` is never mutated.
"""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import shutil
from dataclasses import dataclass

import pyarrow.parquet as pq

from app.agents import warehouse_tools as wt
from app.storage.backend import DEFAULT_DATA_DIR, _arrow_schema


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    ring_id: str
    category: str                # CYCLE | SMURF | CHAIN | DORMANT | DISPERSE | MIXED | BENIGN_DECOY
    expect_cycles: bool
    expect_shared_devices: bool
    expected_action: str         # FREEZE | ENHANCED_MONITORING | DISMISS
    has_live_trace: bool
    description: str


GOLDEN_CASES: tuple[GoldenCase, ...] = (
    GoldenCase("cycle_78", "R-bench-1m-20261211T153635-78", "CYCLE", True, True,
               "FREEZE", True, "7-account circular laundering loop with shared DR116/DR117"),
    GoldenCase("cycle_100", "R-bench-1m-20261211T153635-100", "CYCLE", True, True,
               "FREEZE", False, "6-account closed laundering cycle (100% GT mules)"),
    GoldenCase("smurf_81", "R-bench-1m-20261211T153635-81", "SMURF", False, True,
               "FREEZE", True, "40-account smurfing fan-in into collector A50583 + cash-out"),
    GoldenCase("smurf_89", "R-bench-1m-20261211T153635-89", "SMURF", False, True,
               "FREEZE", False, "41-account structured sub-10k fan-in collector ring"),
    GoldenCase("chain_87", "R-bench-1m-20261211T153635-87", "CHAIN", False, True,
               "FREEZE", True, "8-account linear layering mule chain (100% GT mules)"),
    GoldenCase("chain_84", "R-bench-1m-20261211T153635-84", "CHAIN", False, True,
               "FREEZE", False, "10-account sequential pass-through mule chain"),
    GoldenCase("dormant_98", "R-bench-1m-20261211T153635-98", "DORMANT", False, True,
               "FREEZE", True, "18 aged accounts bursting simultaneously on shared devices"),
    GoldenCase("dormant_95", "R-bench-1m-20261211T153635-95", "DORMANT", False, True,
               "FREEZE", False, "20 dormant accounts activating in a sudden fan-in burst"),
    GoldenCase("disperse_37", "R-bench-1m-20261211T153635-37", "DISPERSE", False, True,
               "FREEZE", True, "32-account rapid dispersal ring (detector labels MULE_CHAIN)"),
    GoldenCase("disperse_42", "R-bench-1m-20261211T153635-42", "DISPERSE", False, True,
               "FREEZE", False, "22-account dispersal network from shared devices"),
    GoldenCase("mixed_noisy_32", "R-bench-1m-20261211T153635-32", "MIXED", True, True,
               "ENHANCED_MONITORING", False,
               "89-account community (95.5% benign) containing an embedded 4-account sub-cycle"),
    GoldenCase("decoy_payroll", "R-eval-decoy-payroll", "BENIGN_DECOY", False, False,
               "DISMISS", False, "High-volume zero-mule employer payroll fan-out (1 -> 10)"),
    GoldenCase("decoy_merchant", "R-eval-decoy-merchant", "BENIGN_DECOY", False, False,
               "DISMISS", False, "High-volume zero-mule merchant hub collection (12 -> 1)"),
    GoldenCase("decoy_billsplit", "R-eval-decoy-billsplit", "BENIGN_DECOY", False, False,
               "DISMISS", False, "Zero-mule sequential vendor settlement chain (6 accounts)"),
)


def _append_parquet(path: pathlib.Path, table_name: str, rows: list[dict]) -> None:
    import pyarrow as pa

    schema = _arrow_schema(table_name)
    existing = pq.read_table(path).cast(schema)
    added = pa.Table.from_pylist([{c: r.get(c) for c in schema.names} for r in rows],
                                 schema=schema)
    pq.write_table(pa.concat_tables([existing, added]), path, compression="zstd")


def prepare_eval_data_dir(target_dir: pathlib.Path,
                          source_dir: pathlib.Path = DEFAULT_DATA_DIR) -> pathlib.Path:
    """Copy Demo Sample pipeline tables to `target_dir` and add 3 zero-mule decoy rings."""
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(
        source_dir, target_dir,
        ignore=shutil.ignore_patterns("case_files.parquet", "analyst_decisions.parquet",
                                      "live_run"),
    )

    base_created = dt.datetime(2024, 1, 15, 9, 0, 0)
    accounts: list[dict] = []
    txns: list[dict] = []
    assignments: list[dict] = []
    features: list[dict] = []

    # Decoy 1: legitimate monthly payroll dispersal (employer A900000 -> 10 employees).
    payroll_ring = "R-eval-decoy-payroll"
    payroll_members = [f"A9000{i:02d}" for i in range(11)]
    for idx, acct in enumerate(payroll_members):
        accounts.append({"account_id": acct, "created_at": base_created,
                         "geo": "IN-MH", "base_risk": 0.02, "is_mule_gt": False})
        assignments.append({"account_id": acct, "ring_id": payroll_ring,
                            "method": "leiden", "run_id": "eval-fixture"})
        if idx > 0:
            for month in (4, 5):
                txns.append({
                    "txn_id": f"T9000{month}{idx:02d}",
                    "ts": dt.datetime(2026, month, 1, 10, idx, 0),
                    "src_account": payroll_members[0],
                    "dst_account": acct,
                    "amount": 48500.00,
                    "channel": "P2P",
                    "device_id": "D900000",
                    "is_fraud_gt": False,
                })
    features.append({
        "ring_id": payroll_ring, "n_accounts": 11, "n_txns": 20,
        "total_amount": 970000.00, "density": round(10 / (11 * 10), 4),
        "cyclicity": 0.0, "fanin_ratio": 0.1, "burstiness": 0.35,
        "pattern_label": "DISPERSAL_FAN_OUT", "risk_score": 61.5,
    })

    # Decoy 2: legitimate retail merchant collection (12 customers -> merchant A900100).
    merchant_ring = "R-eval-decoy-merchant"
    merchant_members = [f"A9001{i:02d}" for i in range(13)]
    for idx, acct in enumerate(merchant_members):
        accounts.append({"account_id": acct, "created_at": base_created,
                         "geo": "IN-KA", "base_risk": 0.03, "is_mule_gt": False})
        assignments.append({"account_id": acct, "ring_id": merchant_ring,
                            "method": "leiden", "run_id": "eval-fixture"})
        if idx > 0:
            amt = round(12500.00 + idx * 750.00, 2)
            txns.append({
                "txn_id": f"T90010{idx:02d}",
                "ts": dt.datetime(2026, 5, 10 + idx, 14, 15, 0),
                "src_account": acct,
                "dst_account": merchant_members[0],
                "amount": amt,
                "channel": "MERCHANT",
                "device_id": f"D9001{idx:02d}",
                "is_fraud_gt": False,
            })
    merchant_total = round(sum(t["amount"] for t in txns if t["txn_id"].startswith("T9001")), 2)
    features.append({
        "ring_id": merchant_ring, "n_accounts": 13, "n_txns": 12,
        "total_amount": merchant_total, "density": round(12 / (13 * 12), 4),
        "cyclicity": 0.0, "fanin_ratio": 1.0, "burstiness": 0.25,
        "pattern_label": "SMURF_FAN_IN", "risk_score": 63.0,
    })

    # Decoy 3: legitimate multi-day vendor invoice settlement chain (6 distinct businesses).
    chain_ring = "R-eval-decoy-billsplit"
    chain_members = [f"A9002{i:02d}" for i in range(6)]
    for idx, acct in enumerate(chain_members):
        accounts.append({"account_id": acct, "created_at": base_created,
                         "geo": "IN-DL", "base_risk": 0.02, "is_mule_gt": False})
        assignments.append({"account_id": acct, "ring_id": chain_ring,
                            "method": "leiden", "run_id": "eval-fixture"})
        if idx < len(chain_members) - 1:
            txns.append({
                "txn_id": f"T90020{idx:02d}",
                "ts": dt.datetime(2026, 5, 1 + idx * 4, 11, 30, 0),
                "src_account": acct,
                "dst_account": chain_members[idx + 1],
                "amount": round(85000.00 - idx * 5000.00, 2),
                "channel": "MERCHANT",
                "device_id": f"D9002{idx:02d}",
                "is_fraud_gt": False,
            })
    chain_total = round(sum(t["amount"] for t in txns if t["txn_id"].startswith("T9002")), 2)
    features.append({
        "ring_id": chain_ring, "n_accounts": 6, "n_txns": 5,
        "total_amount": chain_total, "density": round(5 / (6 * 5), 4),
        "cyclicity": round(4 / 6, 4), "fanin_ratio": 0.2, "burstiness": 0.15,
        "pattern_label": "MULE_CHAIN", "risk_score": 60.5,
    })

    _append_parquet(target_dir / "accounts.parquet", "accounts", accounts)
    _append_parquet(target_dir / "transactions.parquet", "transactions", txns)
    _append_parquet(target_dir / "ring_assignments.parquet", "ring_assignments", assignments)
    _append_parquet(target_dir / "ring_features.parquet", "ring_features", features)
    return target_dir


def build_golden_case_file(case: GoldenCase, n_rows: int = 8) -> str:
    """Build a deterministic warehouse-grounded case file for offline verifier & workflow evals."""
    ring = wt.get_ring_summary(case.ring_id)["ring"]
    tx_res = wt.get_ring_transactions(case.ring_id)
    all_txns = tx_res["transactions"]
    members = set(tx_res["member_accounts"])
    internal = [t for t in all_txns
                if t["src_account"] in members and t["dst_account"] in members]
    chosen = (internal or all_txns)[:n_rows]
    ev_sum = wt.sum_transaction_amounts([t["txn_id"] for t in chosen])["sum"]
    pattern = ring["pattern_label"]
    negated = "CYCLE" if pattern != "CYCLE" else "SMURF_FAN_IN"
    table = "\n".join(
        f"| {t['txn_id']} | {t['ts']} | {t['src_account']} | {t['dst_account']} | "
        f"{t['amount']:,.2f} | {t['channel']} |"
        for t in chosen
    )
    first = chosen[0]
    if case.expected_action == "DISMISS":
        rationale = "Scheduled/merchant activity with isolated devices; dismiss alert."
    elif case.expected_action == "ENHANCED_MONITORING":
        rationale = ("Mostly benign community around a localized sub-loop; monitor sub-loop "
                     "accounts rather than freezing the full community.")
    else:
        rationale = "Coordinated flow and shared device telemetry warrant an immediate freeze."
    summary = {
        "ring_id": case.ring_id,
        "pattern": pattern,
        "recommended_action": case.expected_action,
        "evidence_txn_ids": [t["txn_id"] for t in chosen],
        "ring_total_amount": ring["total_amount"],
        "evidence_amount_sum": ev_sum,
    }
    return f"""# Case File: {case.ring_id}
## Pattern Classification
Not a {negated}; metric profile matches **{pattern}** (risk {ring['risk_score']}, cyclicity {ring['cyclicity']}).
## Money-Flow Narrative
Observed flow from {first['src_account']} to {first['dst_account']} via {first['txn_id']} ({first['amount']:,.2f}).
## Evidence Table
| txn_id | ts | src | dst | amount | channel |
| --- | --- | --- | --- | --- | --- |
{table}
## Financial Exposure
- Ring total_amount: {ring['total_amount']:,.2f}
- Evidence Table sum: {ev_sum:,.2f}
## Recommended Action
{case.expected_action}. {rationale}

```json
{json.dumps(summary)}
```
"""
