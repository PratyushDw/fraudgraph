"""fraud_desk: the ADK 2.x workflow behind FraudGraph's investigation desk.

Triage -> Investigator -> Case-File -> verifier -> analyst approval -> decision record.

Data access, least privilege per agent:
- Triage:       list_top_rings, get_ring_summary
- Investigator: get_ring_summary, get_ring_transactions, get_account_profile, plus the
                FraudGraph graph-tools MCP server (app/mcp_server/graph_tools.py, over
                stdio): find_ring_cycles, find_shared_device_neighbors, trace_fund_hops
- Case-File:    get_ring_summary, get_ring_transactions, sum_transaction_amounts
The warehouse lookups are ADK function tools (app/agents/warehouse_tools.py); both
they and the MCP server read through app/storage/backend.py (DuckDB Demo Sample or
BigQuery), so every fact an agent states traces back to a warehouse row.

After the Case-File agent, a deterministic `verify` node runs app/agents/verifier.py.
A case file that fails any check ends the run there: nothing is stored and no human is
asked. A verified case file reaches `hitl_approval`, which returns an ADK RequestInput:
the workflow pauses and the session (kept in a SQLite session store by the runner) waits
for the analyst. Their answer, sent later from the CLI or the console, resumes the same
session into `record_decision`, which writes the case file and the decision to the
warehouse through app/agents/case_store.py.

Run modes (see run_fraud_desk.py):
  batch        triage the queue and handle the top ring
  interactive  the user message names a specific ring_id
"""

import os
import pathlib
import re
import sys
import uuid
from typing import Literal

from pydantic import BaseModel

MODEL = os.environ.get("FRAUDGRAPH_MODEL", "gemini-3.8-flash")
# Gemini 3 reasoning depth. Low keeps the three agent calls cheap and fast; medium is
# the other supported setting here.
THINKING_LEVELS = ("low", "medium")
THINKING_LEVEL = os.environ.get("FRAUDGRAPH_THINKING_LEVEL", "low").strip().lower()
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GRAPH_TOOL_NAMES = ("find_ring_cycles", "find_shared_device_neighbors", "trace_fund_hops")

# Shared grounding rules, appended to every agent instruction. app/agents/verifier.py
# re-checks every cited ID, row and sum against the warehouse, so violations get caught.
GROUNDING_RULE = """
Grounding rules - follow these strictly:
1. Every factual claim you make MUST trace to a tool result from this conversation.
   Cite the real txn_id / account_id / ring_id values the tools returned.
2. Never invent, estimate, round, or extrapolate any number, ID, date, or amount.
3. If a tool returns no rows or an error, state exactly that and stop. Do not fill
   the gap with plausible-sounding content.
4. Whenever you reference a transaction, include its txn_id so a human analyst can
   look it up in the warehouse.
"""

TRIAGE_INSTRUCTION = f"""You are the Triage Agent on a bank's fraud investigation desk.
If the user's message names a specific ring_id, call `get_ring_summary` for it and
declare it the target. Otherwise call `list_top_rings` (max_rings <= 10) and rank the
queue by (risk_score x total_amount).
Output: a short markdown table of the queue (or the single named ring), then one line:
`TARGET RING: <ring_id>` — the single highest-priority ring the desk will investigate.
{GROUNDING_RULE}"""

INVESTIGATOR_INSTRUCTION = f"""You are the Investigator Agent for one target fraud ring.
You are given the Triage agent's output; the target ring_id is on its `TARGET RING:`
line. Call `get_ring_summary`, then `get_ring_transactions` (max_txns <= 200).
Then use the graph tools:
- `find_ring_cycles` for the target ring: does money loop back through members?
- `trace_fund_hops` (direction "in", then "out", max_hops <= 3) for the 1-2 member
  accounts with the largest flows: where the money enters and where it leaves.
- `find_shared_device_neighbors` for 1-2 key members: are other accounts sending from
  the same devices?
Then `get_account_profile` for the 3-5 most central member accounts.
Start your report with the line `TARGET RING: <ring_id>`, then report, with citations:
1. TIMELINE — first/last activity and burst windows (from real ts values).
2. FLOW PATHS — where money enters, how it moves between members, where it exits;
   name accounts and cite txn_ids for each hop you describe.
3. CYCLES AND SHARED DEVICES — what the graph tools found, with the accounts, device_ids
   and txn_ids they returned.
4. MEMBER PROFILES — account age, geo, observed volumes for the key members.
5. STRUCTURE — what the density / cyclicity / fan-in metrics say about the shape.
Report only what the tools returned. Flag anything you could NOT verify.
{GROUNDING_RULE}"""

CASEFILE_INSTRUCTION = f"""You are the Case-File Agent. You are given the Investigator
agent's report (its first line names the TARGET RING). Turn it into a SAR-style case file.
FIRST: call `get_ring_summary` and `get_ring_transactions` for the target ring
(max_txns <= 200) so you have the ring's total_amount and the exact ts / src / dst /
amount / channel of every transaction you cite.
Then write markdown with EXACTLY these sections:
# Case File: <ring_id>
## Pattern Classification   — the pattern and the metric evidence for it
## Money-Flow Narrative     — entry -> layering -> exit, each step citing txn_ids
## Evidence Table           — a markdown table with the header
                              | txn_id | ts | src | dst | amount | channel |
                              listing the 10-20 most probative transactions, every field
                              copied exactly from `get_ring_transactions` (ts as
                              YYYY-MM-DD HH:MM:SS, amount with 2 decimals)
## Financial Exposure       — two lines: the ring's total_amount from `get_ring_summary`,
                              and the Evidence Table total: call `sum_transaction_amounts`
                              with exactly the Evidence Table txn_ids and copy its `sum`.
                              Never add amounts up yourself.
## Recommended Action       — one of FREEZE | ENHANCED_MONITORING | DISMISS, with a
                              two-sentence justification
End with this machine-readable block, and nothing after it:
```json
{{"ring_id": "<ring_id>", "pattern": "<CYCLE|MULE_CHAIN|SMURF_FAN_IN|DISPERSAL_FAN_OUT|DORMANT_BURST|UNCLASSIFIED>",
 "recommended_action": "<FREEZE|ENHANCED_MONITORING|DISMISS>",
 "evidence_txn_ids": ["<every txn_id in the Evidence Table>"],
 "ring_total_amount": <total_amount from get_ring_summary>,
 "evidence_amount_sum": <the `sum` returned by sum_transaction_amounts>}}
```
Only cite txn_ids from `get_ring_transactions`, and only account_ids that are ring
members or appear as src/dst in those transactions. A deterministic verifier checks
every ID, every Evidence Table field and both sums against the warehouse, and rejects
the case file on any mismatch. A human analyst then reviews it.
{GROUNDING_RULE}"""


def _mcp_server_env() -> dict[str, str]:
    """Settings the MCP server subprocess needs on top of the MCP client's safe defaults."""
    keep = ("FRAUDGRAPH_", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT")
    env = {k: v for k, v in os.environ.items() if k.startswith(keep)}
    env["PYTHONPATH"] = str(REPO_ROOT)
    return env


def graph_toolset():
    """The FraudGraph graph-tools MCP server, launched over stdio as an ADK McpToolset.

    The caller owns it: close it with `await toolset.close()` when the run is over
    (a node-based ADK Runner does not close toolsets itself).
    """
    from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
    from mcp import StdioServerParameters

    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable, args=["-m", "app.mcp_server.graph_tools"],
                cwd=str(REPO_ROOT), env=_mcp_server_env()),
            timeout=30),
        tool_filter=list(GRAPH_TOOL_NAMES))


def agent_tools(graph_tools) -> dict[str, list]:
    """Least-privilege tool lists per agent; `graph_tools` goes to the Investigator only."""
    from app.agents import warehouse_tools as wt

    return {"triage": list(wt.TRIAGE_TOOLS),
            "investigator": list(wt.INVESTIGATOR_TOOLS) + [graph_tools],
            "casefile": list(wt.CASEFILE_TOOLS)}


class AnalystDecision(BaseModel):
    """What the analyst sends back to resume a paused case."""

    decision: Literal["approve", "reject", "escalate"]
    note: str = ""


TARGET_LINE = re.compile(r"TARGET RING:\s*(R-[\w.\-]+)")


def target_ring(state) -> str | None:
    """The ring under investigation: given up front, or named by the Triage agent."""
    if state.get("target_ring_id"):
        return state["target_ring_id"]
    m = TARGET_LINE.findall(state.get("triage_queue") or "")
    return m[-1].rstrip(".,)") if m else None


def verify_node(ctx, node_input=None):
    """Deterministic gate between the Case-File agent and the analyst."""
    from app.agents.verifier import verify_case_file

    result = verify_case_file(ctx.state.get("casefile_md") or "", target_ring(ctx.state))
    ctx.state["verification"] = result.to_dict()
    return {"passed": result.passed, "ring_id": result.ring_id,
            "failed_checks": result.failed()}


def request_approval(ctx, node_input=None):
    """Pause for the analyst, but only for a verified case file.

    Returning a RequestInput interrupts the run; the analyst's response (decision and
    note) becomes this node's output on resume (rerun_on_resume=False). A case file
    that failed verification skips the pause.
    """
    from google.adk.events.request_input import RequestInput

    if not (node_input or {}).get("passed"):
        return {"verifier_rejected": True,
                "failed_checks": (node_input or {}).get("failed_checks", [])}
    summary = ctx.state["verification"]["summary"]
    return RequestInput(
        interrupt_id=f"hitl-{uuid.uuid4().hex[:12]}",
        message="Verified case file ready: approve | reject | escalate",
        payload={"ring_id": summary["ring_id"], "pattern": summary["pattern"],
                 "recommended_action": summary["recommended_action"],
                 "evidence_txn_ids": summary["evidence_txn_ids"]},
        response_schema=AnalystDecision)


def record_decision(ctx, node_input=None):
    """After the analyst answers: store the verified case file and their decision."""
    from app.agents.case_store import record_case_decision

    response = node_input or {}
    if response.get("verifier_rejected"):
        ctx.state["outcome"] = {"status": "rejected_by_verifier",
                                "failed_checks": response.get("failed_checks", [])}
        return ctx.state["outcome"]
    answer = AnalystDecision.model_validate(response)
    ctx.state["outcome"] = record_case_decision(
        ctx.state["verification"], answer.decision, answer.note,
        model=ctx.state.get("model_name") or MODEL)
    return ctx.state["outcome"]


def generate_content_config(level: str | None = None):
    """GenerateContentConfig carrying the Gemini 3 thinking level (low | medium)."""
    from google.genai import types

    level = (level or THINKING_LEVEL).lower()
    if level not in THINKING_LEVELS:
        raise ValueError(f"FRAUDGRAPH_THINKING_LEVEL must be one of {THINKING_LEVELS}, "
                         f"not {level!r}")
    return types.GenerateContentConfig(thinking_config=types.ThinkingConfig(
        thinking_level=types.ThinkingLevel[level.upper()]))


def build_fraud_desk(graph_tools, model=None):
    """Assemble the ADK 2.x Workflow graph:
    triage -> investigator -> casefile -> verify -> HITL pause -> decision record.

    graph_tools: the Investigator's graph toolset, normally `graph_toolset()`.
    model: model name or ADK BaseLlm (tests pass a scripted fake); default MODEL.
    """
    from google.adk.agents import LlmAgent
    from google.adk.workflow import START, Workflow, node

    model = model or MODEL
    tools = agent_tools(graph_tools)
    config = generate_content_config()
    triage = LlmAgent(name="triage", model=model,
                      instruction=TRIAGE_INSTRUCTION, tools=tools["triage"],
                      output_key="triage_queue", generate_content_config=config)
    investigator = LlmAgent(name="investigator", model=model,
                            instruction=INVESTIGATOR_INSTRUCTION,
                            tools=tools["investigator"], output_key="investigation",
                            generate_content_config=config)
    casefile = LlmAgent(name="casefile", model=model,
                        instruction=CASEFILE_INSTRUCTION, tools=tools["casefile"],
                        output_key="casefile_md", generate_content_config=config)

    return Workflow(
        name="fraud_desk",
        edges=[(START, triage, investigator, casefile,
                node(verify_node, name="verify"),
                node(request_approval, name="hitl_approval", rerun_on_resume=False),
                node(record_decision, name="record_decision"))],
    )
