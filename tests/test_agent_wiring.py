"""The graph-tools MCP server is the Investigator's live toolset: least-privilege tool
lists, a real stdio MCP subprocess, and an ADK agent run that calls it ($0, scripted
model, no network)."""

import asyncio
import json

from fakes import ScriptedLlm
from google.adk import Runner
from google.adk.agents import LlmAgent
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agents import warehouse_tools as wt
from app.agents.fraud_desk import agent as fd

CYCLE_RING = "R-bench-1m-20261211T153635-78"


def _names(tools):
    return {getattr(t, "__name__", type(t).__name__) for t in tools}


def test_least_privilege_tool_lists():
    marker = object()
    tools = fd.agent_tools(marker)
    assert _names(tools["triage"]) == {"list_top_rings", "get_ring_summary"}
    assert _names(tools["casefile"]) == {"get_ring_summary", "get_ring_transactions",
                                         "sum_transaction_amounts"}
    assert marker in tools["investigator"]                      # graph MCP toolset
    assert marker not in tools["triage"] + tools["casefile"]
    assert _names([t for t in tools["investigator"] if t is not marker]) == {
        "get_ring_summary", "get_ring_transactions", "get_account_profile"}


def test_warehouse_tools_hide_ground_truth():
    out = json.dumps([wt.list_top_rings(20), wt.get_ring_summary(CYCLE_RING),
                      wt.get_ring_transactions(CYCLE_RING), wt.get_account_profile("A51285")])
    assert not any(m in out for m in ("is_mule_gt", "is_fraud_gt", "ground_truth", "GT-"))
    assert len(wt.get_ring_transactions(CYCLE_RING, max_txns=999)["transactions"]) <= 200
    assert "error" in wt.get_ring_summary("R-nope")


def test_stdio_mcp_server_lists_exactly_the_graph_tools():
    async def run():
        ts = fd.graph_toolset()
        try:
            return sorted(t.name for t in await ts.get_tools())
        finally:
            await ts.close()
    assert asyncio.run(run()) == sorted(fd.GRAPH_TOOL_NAMES)


def test_investigator_agent_calls_the_mcp_tools_over_stdio():
    llm = ScriptedLlm(script={"investigator": [
        [("call", "find_ring_cycles", {"ring_id": CYCLE_RING}),
         ("call", "trace_fund_hops", {"account_id": "A51285", "direction": "out",
                                      "max_hops": 2}),
         ("call", "find_shared_device_neighbors", {"account_id": "A51285", "limit": 3})],
        [("text", "TIMELINE ... done")]]}, requests=[])

    async def run():
        graph = fd.graph_toolset()
        tools = fd.agent_tools(graph)
        agent = LlmAgent(name="investigator", model=llm,
                         instruction=fd.INVESTIGATOR_INSTRUCTION, tools=tools["investigator"])
        ss = InMemorySessionService()
        runner = Runner(agent=agent, app_name="t", session_service=ss)
        session = await ss.create_session(app_name="t", user_id="u")
        events = []
        try:
            async for ev in runner.run_async(
                    user_id="u", session_id=session.id,
                    new_message=types.Content(role="user", parts=[types.Part(
                        text=f"TARGET RING: {CYCLE_RING}")])):
                events.append(ev)
        finally:
            await runner.close()
            await graph.close()
        return events

    events = asyncio.run(run())
    responses = {p.function_response.name: p.function_response.response
                 for ev in events if ev.content for p in ev.content.parts or []
                 if p.function_response}
    assert set(responses) == set(fd.GRAPH_TOOL_NAMES)
    cycles = responses["find_ring_cycles"]
    payload = json.loads(cycles["content"][0]["text"]) if "content" in cycles else cycles
    assert payload["cycles_found"] == 1
    # the model was offered exactly the Investigator's tools
    offered = set(llm.requests[0][1].tools_dict)
    assert offered == {"get_ring_summary", "get_ring_transactions", "get_account_profile",
                       *fd.GRAPH_TOOL_NAMES}


def test_sum_tool_is_exact_and_flags_unknown_ids():
    txns = wt.get_ring_transactions(CYCLE_RING)["transactions"][:15]
    ids = [t["txn_id"] for t in txns]
    res = wt.sum_transaction_amounts(ids + [ids[0], "T0"])     # duplicate + unknown
    assert res["n_txns"] == 15 and res["missing_txn_ids"] == ["T0"]
    assert res["sum"] == round(sum(t["amount"] for t in txns), 2)
    assert wt.sum_transaction_amounts([]) == {"n_txns": 0, "sum": 0.0, "missing_txn_ids": []}
