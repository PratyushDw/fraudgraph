"""FraudGraph graph-tools MCP server (FastMCP, stdio, read-only).

Three graph questions an investigator asks that a single SQL lookup doesn't answer:

- find_ring_cycles              money that goes round inside a detected ring
- find_shared_device_neighbors  other accounts sending from the same devices
- trace_fund_hops               where money goes next (or came from), hop by hop

Data comes through app/storage/backend.py, so the same server runs over the local
Demo Sample (DuckDB) or BigQuery. Tools only read, never return the generator's
ground-truth columns (is_mule_gt, is_fraud_gt), and only see detected ring
assignments, never the `ground_truth` ones. Results are sorted deterministically and
size-capped so an LLM can read them.

Run:  python -m app.mcp_server.graph_tools          (stdio transport)
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from typing import Any, Literal

from app.storage import get_backend

MAX_CYCLES_RETURNED = 20
MAX_CYCLES_SCANNED = 5000
TRACE_FANOUT = 5          # counterparties followed per account and hop
TRACE_MAX_EDGES = 60
TRACE_ROWS_PER_ACCOUNT = 200
TXN_COLS = "txn_id, ts, src_account, dst_account, amount, channel"


def _ts(value) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


def _txn(row: dict) -> dict:
    return {"txn_id": row["txn_id"], "ts": _ts(row["ts"]), "src": row["src_account"],
            "dst": row["dst_account"], "amount": round(float(row["amount"]), 2),
            "channel": row["channel"]}


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(value)))


def ring_members(ring_id: str) -> list[str]:
    """Detected members of a ring (ground-truth assignments are never read)."""
    rows = get_backend().query(
        "SELECT DISTINCT account_id FROM {ring_assignments} "
        "WHERE ring_id = @ring_id AND method <> 'ground_truth' ORDER BY account_id",
        ring_id=ring_id)
    return [r["account_id"] for r in rows]


def find_ring_cycles(ring_id: str, max_hops: int = 8) -> dict[str, Any]:
    """Find money cycles inside one detected fraud ring.

    Builds the directed graph of transfers between the ring's members and lists the
    simple cycles of 2..max_hops accounts (strongest first, by the smallest total
    transfer along the cycle), each with per-hop transaction counts, amounts and
    example txn_ids. Also reports each member's internal inflow, outflow and net
    position, which shows whether money passes through members and comes back.

    Args:
        ring_id: Detected ring id, e.g. from list_top_rings.
        max_hops: Longest cycle to look for (2-10 accounts). The default of 8 covers
            the 4-7 account laundering loops the generator injects.
    """
    max_hops = _clamp(max_hops, 2, 10)
    members = ring_members(ring_id)
    if not members:
        return {"ring_id": ring_id, "error": "unknown ring_id or ring has no detected members"}
    be = get_backend()
    rows = be.query(
        f"SELECT {TXN_COLS} FROM {{transactions}} "
        f"WHERE {be.in_list('src_account', 'm')} AND {be.in_list('dst_account', 'm')} "
        "ORDER BY ts, txn_id", m=members)

    import networkx as nx

    edges: dict[tuple[str, str], dict] = {}
    flow = {m: {"internal_in": 0.0, "internal_out": 0.0} for m in members}
    for r in rows:
        key = (r["src_account"], r["dst_account"])
        e = edges.setdefault(key, {"n_txns": 0, "amount": 0.0, "txn_ids": []})
        e["n_txns"] += 1
        e["amount"] += float(r["amount"])
        e["txn_ids"].append(r["txn_id"])
        flow[key[0]]["internal_out"] += float(r["amount"])
        flow[key[1]]["internal_in"] += float(r["amount"])
    graph = nx.DiGraph()
    graph.add_edges_from(k for k in sorted(edges) if k[0] != k[1])

    scanned = list(itertools.islice(nx.simple_cycles(graph, length_bound=max_hops),
                                    MAX_CYCLES_SCANNED + 1))
    truncated = len(scanned) > MAX_CYCLES_SCANNED
    cycles = []
    for cyc in scanned[:MAX_CYCLES_SCANNED]:
        start = cyc.index(min(cyc))                      # canonical rotation
        cyc = cyc[start:] + cyc[:start]
        hops = list(zip(cyc, cyc[1:] + cyc[:1]))
        bottleneck = min(edges[h]["amount"] for h in hops)
        cycles.append((-bottleneck, len(cyc), tuple(cyc), hops))
    cycles.sort()

    on_cycle = set()
    for _, _, cyc, hops in cycles:
        on_cycle.update(hops)
    members_out = [{"account_id": m, "internal_in": round(f["internal_in"], 2),
                    "internal_out": round(f["internal_out"], 2),
                    "net": round(f["internal_in"] - f["internal_out"], 2)}
                   for m, f in flow.items()]
    members_out.sort(key=lambda x: (-abs(x["net"]), x["account_id"]))
    return {
        "ring_id": ring_id,
        "n_members": len(members),
        "internal_txns": len(rows),
        "internal_amount": round(sum(e["amount"] for e in edges.values()), 2),
        "cycles_found": len(cycles),
        "cycles_scan_truncated": truncated,
        "amount_on_cycle_edges": round(sum(edges[h]["amount"] for h in on_cycle), 2),
        "cycles": [{"accounts": list(cyc) + [cyc[0]], "n_hops": n,
                    "bottleneck_amount": round(-neg, 2),
                    "hops": [{"src": s, "dst": d, "n_txns": edges[(s, d)]["n_txns"],
                              "amount": round(edges[(s, d)]["amount"], 2),
                              "txn_ids": edges[(s, d)]["txn_ids"][:3]} for s, d in hops]}
                   for neg, n, cyc, hops in cycles[:MAX_CYCLES_RETURNED]],
        "member_flows": members_out[:15],
    }


def find_shared_device_neighbors(account_id: str, limit: int = 25) -> dict[str, Any]:
    """Find other accounts that send money from the same devices as this account.

    Looks up the device_ids this account sent transactions from, then every other
    account that sent from any of those devices. For each linked account it returns
    the shared device_ids, how many transactions it sent from them, their total
    amount and the active time window.

    Args:
        account_id: The account to start from.
        limit: Maximum linked accounts to return (1-100).
    """
    limit = _clamp(limit, 1, 100)
    be = get_backend()
    devices = be.query(
        "SELECT device_id, count(*) AS n_txns, min(ts) AS first_ts, max(ts) AS last_ts "
        "FROM {transactions} WHERE src_account = @a GROUP BY device_id ORDER BY device_id",
        a=account_id)
    if not devices:
        return {"account_id": account_id, "devices": [], "neighbors": [],
                "note": "account sent no transactions, so it has no known devices"}
    rows = be.query(
        "SELECT src_account, device_id, count(*) AS n_txns, sum(amount) AS amount, "
        "min(ts) AS first_ts, max(ts) AS last_ts FROM {transactions} "
        f"WHERE {be.in_list('device_id', 'd')} AND src_account <> @a "
        "GROUP BY src_account, device_id",
        d=[r["device_id"] for r in devices], a=account_id)

    linked: dict[str, dict] = defaultdict(lambda: {"devices": set(), "n_txns": 0,
                                                   "amount": 0.0, "first": None, "last": None})
    sharers: dict[str, set] = defaultdict(set)
    for r in rows:
        n = linked[r["src_account"]]
        n["devices"].add(r["device_id"])
        n["n_txns"] += int(r["n_txns"])
        n["amount"] += float(r["amount"])
        n["first"] = min(filter(None, (n["first"], r["first_ts"])))
        n["last"] = max(filter(None, (n["last"], r["last_ts"])))
        sharers[r["device_id"]].add(r["src_account"])
    ranked = sorted(linked.items(),
                    key=lambda kv: (-len(kv[1]["devices"]), -kv[1]["n_txns"], kv[0]))
    return {
        "account_id": account_id,
        "devices": [{"device_id": d["device_id"], "n_txns": int(d["n_txns"]),
                     "first_seen": _ts(d["first_ts"]), "last_seen": _ts(d["last_ts"]),
                     "other_accounts": len(sharers.get(d["device_id"], ()))}
                    for d in devices],
        "neighbor_count_total": len(linked),
        "neighbors": [{"account_id": acct, "shared_device_ids": sorted(n["devices"]),
                       "shared_txns": n["n_txns"], "shared_amount": round(n["amount"], 2),
                       "first_seen": _ts(n["first"]), "last_seen": _ts(n["last"])}
                      for acct, n in ranked[:limit]],
    }


def trace_fund_hops(account_id: str, direction: Literal["in", "out"] = "out",
                    max_hops: int = 3) -> dict[str, Any]:
    """Trace money from (out) or into (in) an account, hop by hop, in time order.

    "out" follows transfers the account sent, then what each recipient sent on
    afterwards; "in" walks backwards through what was received earlier. Each hop
    follows up to 5 counterparties per account (largest transfer first) and respects
    time: money only moves on after it arrived. Each link shows its largest transfer
    (txn_id, timestamp, amount, channel) plus the count and total of all qualifying
    transfers on that link.

    Args:
        account_id: The starting account.
        direction: "out" (where the money went) or "in" (where it came from).
        max_hops: How many hops to follow (1-5).
    """
    if direction not in ("in", "out"):
        return {"account_id": account_id, "error": "direction must be 'in' or 'out'"}
    max_hops = _clamp(max_hops, 1, 5)
    be = get_backend()
    anchor_col, next_col = (("src_account", "dst_account") if direction == "out"
                            else ("dst_account", "src_account"))
    order = "amount DESC, txn_id"
    frontier: dict[str, Any] = {account_id: None}      # account -> time bound
    seen = {account_id}
    hops: list[dict] = []
    truncated = False
    for hop in range(1, max_hops + 1):
        rows = be.query(
            f"SELECT {TXN_COLS} FROM {{transactions}} "
            f"WHERE {be.in_list(anchor_col, 'ids')} "
            f"QUALIFY row_number() OVER (PARTITION BY {anchor_col} ORDER BY {order}) <= "
            f"{TRACE_ROWS_PER_ACCOUNT} ORDER BY {anchor_col}, {order}",
            ids=sorted(frontier))
        links: dict[tuple[str, str], list] = defaultdict(list)    # rows: amount desc
        for r in rows:
            bound = frontier[r[anchor_col]]
            ok = bound is None or (r["ts"] >= bound if direction == "out" else r["ts"] <= bound)
            if ok:
                links[(r[anchor_col], r[next_col])].append(r)
        per_anchor: dict[str, list] = defaultdict(list)
        for (anchor, other), rs in links.items():
            per_anchor[anchor].append((-float(rs[0]["amount"]), other, rs))
        nxt: dict[str, Any] = {}
        for anchor in sorted(per_anchor):
            for _, other, rs in sorted(per_anchor[anchor])[:TRACE_FANOUT]:
                if len(hops) >= TRACE_MAX_EDGES:
                    truncated = True
                    break
                hops.append(dict(_txn(rs[0]), hop=hop, n_txns_on_link=len(rs),
                                 amount_on_link=round(sum(float(r["amount"]) for r in rs), 2)))
                if other in seen:
                    continue
                # earliest arrival (out) / latest departure (in) bounds the next hop
                edge_ts = (min if direction == "out" else max)(r["ts"] for r in rs)
                if other in nxt:
                    edge_ts = (min if direction == "out" else max)(nxt[other], edge_ts)
                nxt[other] = edge_ts
        seen.update(nxt)
        frontier = nxt
        if not frontier or truncated:
            break
    return {"account_id": account_id, "direction": direction, "max_hops": max_hops,
            "hops": hops, "accounts_reached": sorted(seen - {account_id}),
            "truncated": truncated}


def tool_reachable(ring_id: str) -> tuple[set[str], set[str]]:
    """Every account and txn_id the graph tools return when started from the ring's members:
    trace_fund_hops in and out at its maximum depth, and find_shared_device_neighbors at
    its maximum limit. Deterministic, so the verifier can accept IDs an investigator
    found with these tools without accepting the whole graph (merchant hubs put most
    accounts within three hops of any ring)."""
    accounts: set[str] = set()
    txns: set[str] = set()
    for member in ring_members(ring_id):
        for direction in ("in", "out"):
            trace = trace_fund_hops(member, direction, max_hops=5)
            accounts.update(trace["accounts_reached"])
            txns.update(h["txn_id"] for h in trace["hops"])
        accounts.update(n["account_id"] for n in
                        find_shared_device_neighbors(member, limit=100)["neighbors"])
    return accounts, txns


TOOLS = (find_ring_cycles, find_shared_device_neighbors, trace_fund_hops)
TOOL_NAMES = tuple(f.__name__ for f in TOOLS)


def build_server():
    from fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP(
        "fraudgraph-graph-tools",
        instructions="Read-only graph analysis over the FraudGraph transaction warehouse. "
                     "Ground-truth labels are never exposed.")
    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                idempotentHint=True, openWorldHint=False)
    for fn in TOOLS:
        server.tool(fn, annotations=read_only)
    return server


mcp = build_server()


def warm_up() -> None:
    """Load native libraries and open the warehouse before the stdio loop starts.

    On Windows, a DLL load (NumPy, pulled in lazily by DuckDB on its first query) can
    stall while the server's stdin reader thread is blocked on the pipe, so the first
    tool call never returned. Doing that work up front, before any thread is reading
    stdin, avoids it.
    """
    import networkx  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401

    get_backend().query("SELECT ts, amount FROM {transactions} LIMIT 1")


def main() -> None:
    warm_up()
    mcp.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
