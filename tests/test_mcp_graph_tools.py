"""app/mcp_server/graph_tools.py — FastMCP registration, schemas, behaviour on the Demo
Sample, determinism and zero ground-truth leakage ($0, in-process)."""

import asyncio
import json
import re

import pytest

from app.mcp_server import graph_tools as g
from app.storage import get_backend

CYCLE_RING = "R-bench-1m-20261211T153635-78"     # injected 7-account laundering loop
FANIN_RING = "R-bench-1m-20261211T153635-81"     # smurfing fan-in, no loop
GT_MARKERS = ("is_mule_gt", "is_fraud_gt", "ground_truth", "GT-")


def _call(name, args):
    from fastmcp import Client

    async def run():
        async with Client(g.mcp) as client:
            res = await client.call_tool(name, args)
            return json.loads(res.content[0].text)
    return asyncio.run(run())


def _list_tools():
    from fastmcp import Client

    async def run():
        async with Client(g.mcp) as client:
            return await client.list_tools()
    return asyncio.run(run())


def test_three_read_only_tools_registered_with_schemas():
    tools = {t.name: t for t in _list_tools()}
    assert set(tools) == {"find_ring_cycles", "find_shared_device_neighbors",
                          "trace_fund_hops"}
    props = {n: t.inputSchema["properties"] for n, t in tools.items()}
    assert props["find_ring_cycles"]["max_hops"]["default"] == 8
    assert props["find_shared_device_neighbors"]["limit"]["default"] == 25
    assert props["trace_fund_hops"]["direction"]["enum"] == ["in", "out"]
    assert tools["find_ring_cycles"].inputSchema["required"] == ["ring_id"]
    for t in tools.values():
        assert t.annotations.readOnlyHint is True and t.annotations.destructiveHint is False
        assert t.description and "velocity" not in t.description.lower()


def test_cycle_tool_finds_the_injected_loop_and_none_in_fan_in():
    res = _call("find_ring_cycles", {"ring_id": CYCLE_RING})
    assert res["cycles_found"] == 1 and res["cycles"][0]["n_hops"] == 7
    cyc = res["cycles"][0]
    assert cyc["accounts"][0] == cyc["accounts"][-1] == min(cyc["accounts"])
    assert abs(res["amount_on_cycle_edges"] - 1651631.37) < 0.01
    assert _call("find_ring_cycles", {"ring_id": FANIN_RING})["cycles_found"] == 0
    assert "error" in _call("find_ring_cycles", {"ring_id": "R-nope"})


def test_short_max_hops_misses_the_seven_hop_loop():
    assert g.find_ring_cycles(CYCLE_RING, max_hops=6)["cycles_found"] == 0


def test_shared_device_neighbors_really_share_devices():
    res = _call("find_shared_device_neighbors", {"account_id": "A51285", "limit": 5})
    devices = {d["device_id"] for d in res["devices"]}
    assert devices and len(res["neighbors"]) <= 5
    be = get_backend()
    for n in res["neighbors"]:
        assert n["account_id"] != "A51285" and set(n["shared_device_ids"]) <= devices
        sent = be.query(f"SELECT DISTINCT device_id FROM {{transactions}} WHERE src_account = @a "
                        f"AND {be.in_list('device_id', 'd')}", a=n["account_id"],
                        d=n["shared_device_ids"])
        assert {r["device_id"] for r in sent} == set(n["shared_device_ids"])
    assert _call("find_shared_device_neighbors", {"account_id": "A-none"})["neighbors"] == []


@pytest.mark.parametrize("direction", ["out", "in"])
def test_trace_hops_are_real_linked_and_time_ordered(direction):
    res = _call("trace_fund_hops", {"account_id": "A51285", "direction": direction,
                                    "max_hops": 4})
    assert res["hops"] and not res["truncated"]
    be = get_backend()
    rows = {r["txn_id"]: r for r in be.query(
        f"SELECT txn_id, src_account, dst_account FROM {{transactions}} "
        f"WHERE {be.in_list('txn_id', 'ids')}", ids=[h["txn_id"] for h in res["hops"]])}
    reached = {"A51285"}
    for h in sorted(res["hops"], key=lambda x: x["hop"]):
        assert rows[h["txn_id"]]["src_account"] == h["src"]
        anchor, other = (h["src"], h["dst"]) if direction == "out" else (h["dst"], h["src"])
        assert anchor in reached          # each hop continues from an account already reached
        reached.add(other)
    assert set(res["accounts_reached"]) == reached - {"A51285"}
    assert "error" in g.trace_fund_hops("A51285", direction="sideways")


def test_deterministic_across_calls():
    for name, args in [("find_ring_cycles", {"ring_id": CYCLE_RING}),
                       ("find_shared_device_neighbors", {"account_id": "A51285"}),
                       ("trace_fund_hops", {"account_id": "A51285", "max_hops": 3})]:
        assert _call(name, args) == _call(name, args)


class _RecordingBackend:
    def __init__(self, inner):
        self.inner, self.sql = inner, []
        self.name = inner.name

    def in_list(self, column, param):
        return self.inner.in_list(column, param)

    def query(self, sql, **params):
        self.sql.append(sql)
        return self.inner.query(sql, **params)


def test_zero_ground_truth_leakage(monkeypatch):
    rec = _RecordingBackend(get_backend())
    monkeypatch.setattr(g, "get_backend", lambda: rec)
    outputs = []
    for ring in [r["ring_id"] for r in rec.query("SELECT ring_id FROM {ring_features}")]:
        outputs.append(g.find_ring_cycles(ring))
        for acct in g.ring_members(ring)[:3]:
            outputs.append(g.find_shared_device_neighbors(acct))
            outputs.append(g.trace_fund_hops(acct, "out", 3))
            outputs.append(g.trace_fund_hops(acct, "in", 3))
    text = json.dumps(outputs)
    assert not any(m in text for m in GT_MARKERS)
    for sql in rec.sql:
        assert "_gt" not in sql and not re.search(r"select\s+\*", sql, re.I)
        if "{ring_assignments}" in sql:
            assert "method <> 'ground_truth'" in sql
