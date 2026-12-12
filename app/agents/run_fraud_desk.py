"""fraud_desk runner: start an investigation, and resume it with the analyst's decision.

1. `generate_case_file()` runs triage -> investigator -> case-file -> verify. A verified
   case file pauses at the approval step; the session lives in a SQLite session store
   (FRAUDGRAPH_SESSION_DB, default data/sessions/fraud_desk.sqlite), so the pause
   survives restarts. A case file that fails verification ends the run, unstored.
2. `submit_decision()` resumes that session with the analyst's answer; the workflow's
   `record_decision` step writes the case file and the decision to the warehouse.

Every run returns a trace of the tool calls (marking which went to the graph-tools MCP
server), the verifier's checks, and token usage per agent.

CLI:
  python app/agents/run_fraud_desk.py --ring-id R-...            # investigate, then pause
  python app/agents/run_fraud_desk.py --ring-id R-... --decision approve --note "..."
  python app/agents/run_fraud_desk.py --resume SESSION_ID --interrupt-id ID --decision reject
  add --trace-out run.json to save the trace

Model access is read from the environment when a run starts (nothing at import time):
GOOGLE_API_KEY / GEMINI_API_KEY for the Gemini API, or GOOGLE_GENAI_USE_VERTEXAI=TRUE
with FRAUDGRAPH_PROJECT_ID for Vertex AI. The CLI also reads a gitignored .env file.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.agents.fraud_desk.agent import (  # noqa: E402
    GRAPH_TOOL_NAMES,
    MODEL,
    THINKING_LEVEL,
    build_fraud_desk,
    graph_toolset,
)

APP = "fraud_desk"
USER = "analyst"
DEFAULT_SESSION_DB = REPO_ROOT / "data" / "sessions" / "fraud_desk.sqlite"


def session_service(db_path: str | os.PathLike | None = None):
    """Durable ADK session store (SQLite), so a paused case can be resumed later."""
    from google.adk.sessions.sqlite_session_service import SqliteSessionService

    path = pathlib.Path(db_path or os.environ.get("FRAUDGRAPH_SESSION_DB")
                        or DEFAULT_SESSION_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSessionService(str(path))


def configure_model_access() -> str:
    """Pick Gemini API or Vertex AI from the environment, at run time."""
    if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true"):
        if os.environ.get("FRAUDGRAPH_PROJECT_ID"):
            os.environ.setdefault("GOOGLE_CLOUD_PROJECT", os.environ["FRAUDGRAPH_PROJECT_ID"])
        os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")
        return "vertex"
    return "gemini-api"


def _model_name(model) -> str:
    return model if isinstance(model, str) else getattr(model, "model", type(model).__name__)


class Trace:
    """Tool calls and token usage collected from the ADK event stream."""

    def __init__(self):
        self.tool_calls: list[dict[str, Any]] = []
        self.usage: dict[str, dict[str, int]] = {}
        self._open: dict[str, dict[str, Any]] = {}

    def add(self, ev) -> None:
        author = ev.author or "?"
        if ev.usage_metadata:
            u = self.usage.setdefault(author, {"llm_calls": 0, "prompt_tokens": 0,
                                               "output_tokens": 0, "thinking_tokens": 0})
            u["llm_calls"] += 1
            u["prompt_tokens"] += ev.usage_metadata.prompt_token_count or 0
            u["output_tokens"] += ev.usage_metadata.candidates_token_count or 0
            u["thinking_tokens"] += ev.usage_metadata.thoughts_token_count or 0
        for part in (ev.content.parts if ev.content and ev.content.parts else []):
            fc, fr = part.function_call, part.function_response
            if fc and fc.name != "adk_request_input":
                call = {"agent": author, "tool": fc.name, "args": dict(fc.args or {}),
                        "source": "mcp" if fc.name in GRAPH_TOOL_NAMES else "function",
                        "ok": None, "result_chars": 0}
                self.tool_calls.append(call)
                self._open[fc.id or fc.name] = call
            if fr and fr.name != "adk_request_input":
                call = self._open.pop(fr.id or fr.name, None)
                if call is not None:
                    text = json.dumps(fr.response, default=str)
                    call["ok"] = '"error"' not in text and '"isError": true' not in text
                    call["result_chars"] = len(text)

    def totals(self) -> dict[str, int]:
        keys = ("llm_calls", "prompt_tokens", "output_tokens", "thinking_tokens")
        return {k: sum(u[k] for u in self.usage.values()) for k in keys}


def estimate_cost(totals: dict[str, int], input_per_m: float, output_per_m: float) -> float:
    """USD at the given per-million-token prices; thinking tokens bill as output."""
    out = totals["output_tokens"] + totals["thinking_tokens"]
    return round(totals["prompt_tokens"] / 1e6 * input_per_m + out / 1e6 * output_per_m, 6)


async def _drive(runner, session_id: str, message, trace: Trace) -> list:
    events = []
    async for ev in runner.run_async(user_id=USER, session_id=session_id, new_message=message):
        trace.add(ev)
        events.append(ev)
    return events


async def generate_case_file(ring_id: str | None = None, model=None, sessions=None,
                             graph_tools=None) -> dict[str, Any]:
    """Investigate one ring (or the top of the queue) up to the analyst pause."""
    from google.adk import Runner
    from google.adk.workflow.utils._workflow_hitl_utils import get_request_input_interrupt_ids
    from google.genai import types

    configure_model_access()
    model = model or MODEL
    sessions = sessions or session_service()
    graph = graph_tools or graph_toolset()
    runner = Runner(node=build_fraud_desk(graph, model), app_name=APP,
                    session_service=sessions)
    session = await sessions.create_session(
        app_name=APP, user_id=USER,
        state={"target_ring_id": ring_id, "model_name": _model_name(model),
               "thinking_level": THINKING_LEVEL})
    prompt = (f"Investigate ring {ring_id} and produce its case file." if ring_id else
              "Triage the queue and produce a case file for the single highest-priority ring.")
    trace, started = Trace(), time.perf_counter()
    try:
        events = await _drive(runner, session.id, types.Content(
            role="user", parts=[types.Part(text=prompt)]), trace)
    finally:
        await runner.close()
        if graph_tools is None:
            await graph.close()
    state = (await sessions.get_session(app_name=APP, user_id=USER,
                                        session_id=session.id)).state
    interrupts = [i for ev in events for i in get_request_input_interrupt_ids(ev)]
    v = state.get("verification") or {}
    return {
        "ring_id": v.get("ring_id") or ring_id, "session_id": session.id,
        "interrupt_id": interrupts[-1] if interrupts else None,
        "awaiting_decision": bool(interrupts), "outcome": state.get("outcome"),
        "casefile_md": state.get("casefile_md", ""), "verification": v,
        "verified": bool(v.get("passed")),
        "txn_ids": v.get("cited_txn_ids", []), "missing_txns": v.get("missing_txns", []),
        "missing_accounts": v.get("missing_accounts", []),
        "tool_calls": trace.tool_calls, "usage": trace.usage, "usage_totals": trace.totals(),
        "model": _model_name(model), "thinking_level": THINKING_LEVEL,
        "seconds": round(time.perf_counter() - started, 1),
    }


async def submit_decision(session_id: str, interrupt_id: str, decision: str, note: str = "",
                          model=None, sessions=None) -> dict[str, Any]:
    """Resume a paused case with the analyst's answer; returns the recorded outcome."""
    from google.adk import Runner
    from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
    from google.genai import types

    sessions = sessions or session_service()
    graph = graph_toolset()           # not started: the resumed run makes no tool calls
    runner = Runner(node=build_fraud_desk(graph, model or MODEL), app_name=APP,
                    session_service=sessions)
    trace = Trace()
    try:
        await _drive(runner, session_id, types.Content(role="user", parts=[
            create_request_input_response(interrupt_id, {"decision": decision,
                                                         "note": note})]), trace)
    finally:
        await runner.close()
        await graph.close()
    state = (await sessions.get_session(app_name=APP, user_id=USER,
                                        session_id=session_id)).state
    return {"session_id": session_id, "outcome": state.get("outcome")}


def _print_result(res: dict[str, Any]) -> None:
    for c in res["tool_calls"]:
        print(f"  [{c['source']:>8}] {c['agent']}: {c['tool']}({json.dumps(c['args'])})"
              f" ok={c['ok']}")
    print("\n===== CASE FILE =====\n" + res["casefile_md"])
    for c in res["verification"].get("checks", []):
        print(f"  [verify] {'PASS' if c['passed'] else 'FAIL'} {c['name']}: {c['detail']}")
    print(f"[usage] {res['usage_totals']} model={res['model']} "
          f"thinking={res['thinking_level']} {res['seconds']}s")


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ring-id")
    ap.add_argument("--decision", choices=["approve", "reject", "escalate"])
    ap.add_argument("--note", default="")
    ap.add_argument("--resume", metavar="SESSION_ID")
    ap.add_argument("--interrupt-id")
    ap.add_argument("--trace-out")
    args = ap.parse_args()
    from app.env import load_dotenv

    load_dotenv()                     # optional gitignored .env; real env vars win

    if args.resume:
        if not (args.interrupt_id and args.decision):
            ap.error("--resume needs --interrupt-id and --decision")
        out = await submit_decision(args.resume, args.interrupt_id, args.decision, args.note)
        print(json.dumps(out, indent=2, default=str))
        return 0

    res = await generate_case_file(args.ring_id)
    _print_result(res)
    if res["awaiting_decision"] and args.decision:
        res["decision"] = await submit_decision(res["session_id"], res["interrupt_id"],
                                                args.decision, args.note)
        print(f"[decision] {res['decision']['outcome']}")
    elif res["awaiting_decision"]:
        print(f"[paused] verified case file awaiting a decision: --resume {res['session_id']}"
              f" --interrupt-id {res['interrupt_id']} --decision approve|reject|escalate")
    else:
        print(f"[stopped] {res['outcome']}")
    if args.trace_out:
        pathlib.Path(args.trace_out).write_text(json.dumps(res, indent=2, default=str))
    return 0 if res["verified"] else 3


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
