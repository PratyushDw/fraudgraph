"""Stage 2 of the Demo Sample: one spend-approved live run of the fraud_desk agents.

For each ring: run the workflow live (Gemini, warehouse tools, graph-tools MCP server,
verifier). A verified case file pauses for the analyst; this script then records a
*sample* decision through the workflow's own resume step, which writes the case file
and the decision into data/demo_sample/. Per ring it saves the tool-call trace, token
usage and verifier report to data/demo_sample/live_run/<run UTC timestamp>/<ring>.json,
so every run keeps its own record. Case files that fail verification are reported, not
stored, and not retried within the run.

Safety:
  storage is pinned to DuckDB over data/demo_sample/, whatever FRAUDGRAPH_* says
  --check-models   only list models (free) and confirm the model is available
  --budget-usd     stop before the next ring once the running cost estimate reaches it
  rings that already have a stored case file are skipped (no duplicates)

Credentials come from the environment, or from a local .env file (gitignored) holding
GEMINI_API_KEY=...; values are never printed.

  python scripts/stage2_live_run.py --check-models
  python scripts/stage2_live_run.py --rings R-a,R-b --budget-usd 1.50
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from app.agents import run_fraud_desk as rfd  # noqa: E402
from app.storage import get_backend  # noqa: E402

# Gemini 3.8 Flash, standard paid tier, introductory rate through 31 Dec 2026 (USD per
# 1M tokens; thinking tokens bill as output). Override with --price-in / --price-out.
PRICE_IN_PER_M = 0.75
PRICE_OUT_PER_M = 3.75
# Billing, auth and quota errors: retrying the next ring would fail the same way.
FATAL_API_CODES = {401, 402, 403, 429}
SAMPLE_DECISION = {"FREEZE": "approve", "ENHANCED_MONITORING": "escalate",
                   "DISMISS": "reject"}
OUT_DIR = REPO / "data" / "demo_sample" / "live_run"


def load_dotenv(path: pathlib.Path = REPO / ".env") -> list[str]:
    """Load KEY=VALUE lines into os.environ (existing values win). Returns key names."""
    loaded = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key and value and key not in os.environ:
                    os.environ[key] = value
                    loaded.append(key)
    return loaded


def pin_demo_sample() -> None:
    """This script only fills the Demo Sample: always DuckDB over data/demo_sample/, even
    when FRAUDGRAPH_PROJECT_ID is set for Vertex AI (which would otherwise pick BigQuery).
    The graph-tools MCP subprocess inherits the same settings."""
    from app.storage import reset_backend
    from app.storage.backend import DEFAULT_DATA_DIR

    os.environ["FRAUDGRAPH_BACKEND"] = "duckdb"
    os.environ["FRAUDGRAPH_DATA_DIR"] = str(DEFAULT_DATA_DIR)
    reset_backend()
    print(f"[storage] {get_backend().name} over {DEFAULT_DATA_DIR}")


def available_models() -> list[str]:
    """models.list() through google-genai (no tokens billed)."""
    from google import genai

    client = genai.Client()          # keep a reference: the pager needs an open client
    return sorted(m.name.removeprefix("models/").removeprefix("publishers/google/models/")
                  for m in client.models.list())


def already_stored(ring_id: str) -> bool:
    rows = get_backend().query("SELECT count(*) AS n FROM {case_files} WHERE ring_id = @r",
                               r=ring_id)
    return rows[0]["n"] > 0


async def run(rings: list[str], budget_usd: float, price_in: float = PRICE_IN_PER_M,
              price_out: float = PRICE_OUT_PER_M, out_dir: pathlib.Path = OUT_DIR,
              model=None, sessions=None) -> dict:
    spent, results, stopped = 0.0, [], None
    for ring in rings:
        if already_stored(ring):
            results.append({"ring_id": ring, "skipped": "case file already stored"})
            continue
        if spent >= budget_usd:
            results.append({"ring_id": ring, "skipped": f"budget ${budget_usd} reached"})
            continue
        try:
            res = await rfd.generate_case_file(ring, model=model, sessions=sessions)
        except Exception as exc:  # noqa: BLE001 - recorded, and fatal ones stop the run
            code = getattr(exc, "code", None)
            results.append({"ring_id": ring, "error": f"{type(exc).__name__}: {exc}"[:400]})
            if code in FATAL_API_CODES:
                stopped = f"API error {code}; remaining rings not attempted"
                break
            continue
        cost = rfd.estimate_cost(res["usage_totals"], price_in, price_out)
        spent += cost
        record = {k: res[k] for k in ("ring_id", "session_id", "model", "thinking_level",
                                      "verified", "tool_calls", "usage", "usage_totals",
                                      "seconds", "casefile_md")}
        record["estimated_cost_usd"] = cost
        record["verifier_checks"] = res["verification"].get("checks", [])
        record["detector_pattern"] = res["verification"].get("detector_pattern")
        record["mcp_tools_called"] = sorted({c["tool"] for c in res["tool_calls"]
                                             if c["source"] == "mcp" and c["ok"]})
        if res["awaiting_decision"]:
            action = res["verification"]["summary"]["recommended_action"]
            decision = SAMPLE_DECISION[action]
            note = (f"Sample decision recorded during the Phase 2 live run: the agent "
                    f"recommended {action}.")
            out = await rfd.submit_decision(res["session_id"], res["interrupt_id"],
                                            decision, note, model=model, sessions=sessions)
            record["outcome"] = out["outcome"]
        else:
            record["outcome"] = res["outcome"]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{ring}.json").write_text(json.dumps(record, indent=2, default=str),
                                              encoding="utf-8")
        results.append({"ring_id": ring, "verified": res["verified"],
                        "outcome": record["outcome"], "cost_usd": cost,
                        "mcp_tools_called": record["mcp_tools_called"]})
    summary = {"run_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "model": rfd._model_name(model or rfd.MODEL), "thinking_level": rfd.THINKING_LEVEL,
               "price_per_m_usd": {"input": price_in, "output_incl_thinking": price_out},
               "budget_usd": budget_usd, "estimated_spend_usd": round(spent, 4),
               "stopped": stopped, "rings": results}
    if out_dir.exists():                  # only once at least one ring produced a trace
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                              encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check-models", action="store_true")
    ap.add_argument("--rings", default="")
    ap.add_argument("--budget-usd", type=float, default=1.50)
    ap.add_argument("--price-in", type=float, default=PRICE_IN_PER_M)
    ap.add_argument("--price-out", type=float, default=PRICE_OUT_PER_M)
    ap.add_argument("--out-dir", help="trace folder (default: live_run/<UTC timestamp>)")
    args = ap.parse_args()

    loaded = load_dotenv()
    pin_demo_sample()
    route = rfd.configure_model_access()
    print(f"[auth] route={route}; loaded from .env: {loaded or 'nothing'}")
    models = available_models()
    target = rfd.MODEL
    print(f"[models.list] {len(models)} models; {target} available: {target in models}")
    if target not in models:
        print("[stop] model not available; nothing was run")
        return 2
    if args.check_models:
        return 0
    rings = [r.strip() for r in args.rings.split(",") if r.strip()]
    if not rings:
        ap.error("--rings is required for a live run")
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else OUT_DIR / dt.datetime.now(
        dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary = asyncio.run(run(rings, args.budget_usd, args.price_in, args.price_out, out_dir))
    print(json.dumps(summary, indent=2, default=str))
    return 1 if summary["stopped"] or any("error" in r for r in summary["rings"]) else 0


if __name__ == "__main__":
    sys.exit(main())
