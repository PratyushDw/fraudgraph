"""FraudGraph analyst console — Streamlit app over DuckDB (Demo Sample) or BigQuery.

Four tabs: overview, ring queue, ring detail (money-flow subgraph, a preview of the
find_ring_cycles graph tool, the stored case file with its verifier checks, and the
analyst decision that resumes a paused session) and the CPU-vs-GPU benchmark.

By default (`FRAUDGRAPH_BACKEND=duckdb`, or no `FRAUDGRAPH_PROJECT_ID`) everything runs
locally over the committed Demo Sample (`data/demo_sample/`), with no credentials and
no network calls. With `GEMINI_API_KEY` (or Vertex AI credentials) set, the
"Generate fresh case file" button runs the agents live.
"""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import env  # noqa: E402

env.load_dotenv()      # optional gitignored .env (e.g. GEMINI_API_KEY); real env vars win

from app.agents.fraud_desk.agent import MODEL  # noqa: E402
from app.console import helpers  # noqa: E402
from app.mcp_server.graph_tools import find_ring_cycles  # noqa: E402
from app.storage import get_backend  # noqa: E402

st.set_page_config(page_title="FraudGraph — Analyst Console", page_icon="🕸️",
                   layout="wide")

st.title("🕸️ FraudGraph — Fraud-Ring Investigation Desk")

try:
    backend = get_backend()
    meta = helpers.dataset_meta(backend)
    connected = True
except Exception as exc:  # noqa: BLE001
    backend = None
    meta = {"backend": "unavailable", "is_demo_sample": False, "label": "unavailable"}
    connected = False
    st.error(f"Warehouse not reachable ({exc}). Check FRAUDGRAPH_BACKEND / data directory.")

st.caption(
    f"GPU ring detection (cuDF / cuGraph) · ADK 2.3 workflow ({MODEL}) + FastMCP graph tools "
    f"· deterministic verifier · warehouse: {meta['label']}"
)

if connected and meta["backend"] == "duckdb":
    st.info(
        f"**{meta['label']}** — local mode (DuckDB), no credentials needed. Five rings "
        "have verified case files from the live run; open them in Ring detail. To "
        "generate new ones, set `GEMINI_API_KEY` (or the Vertex AI variables). Anything "
        "you record here is saved to `data/local/` (gitignored), not to the committed "
        "Demo Sample."
    )

tab_overview, tab_queue, tab_detail, tab_bench = st.tabs(
    ["📊 Overview", "📋 Ring queue", "🔬 Ring detail", "⚡ Benchmark"]
)


# --------------------------------------------------------------- Overview
with tab_overview:
    if connected:
        try:
            kpis = helpers.fetch_overview_kpis(backend=backend)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rings in warehouse", f"{kpis['rings']:,}")
            c2.metric("Internal ring exposure", f"₹{kpis['exposure']:,.0f}")
            c3.metric("High-risk rings", f"{kpis['high_risk']:,}",
                      help=f"risk ≥ {helpers.RISK_THRESHOLD}")
            c4.metric("Case files · decisions",
                      f"{kpis['case_files']} · {kpis['decisions']}")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"KPIs unavailable: {exc}")

        st.divider()
        left, right = st.columns(2)
        with left:
            st.subheader("⚡ GPU speedup")
            try:
                bench_summary = helpers.summarize_benchmarks(
                    helpers.fetch_cold_benchmarks(backend=backend)
                )
                head = bench_summary["headline"]
                if head is not None:
                    st.metric(
                        f"5 matched stages at {head['label']} edges",
                        f"GPU {head['gpu_5_s']:.1f}s  vs  CPU {head['cpu_5_s']:.1f}s",
                        f"{head['speedup_5']:.1f}× faster",
                    )
                    six_note = ""
                    if head["gpu_6_s"] is not None and head["cpu_6_s"] is not None:
                        six_note = (f" All 6 stages incl. Louvain: GPU {head['gpu_6_s']:.1f}s "
                                    f"vs CPU {head['cpu_6_s']:.1f}s ({head['speedup_6']:.0f}×).")
                    st.caption(
                        "Same Colab T4 VM, cold runs, latest run per scale. Stages: load, "
                        "ETL, graph build, WCC, PageRank. Louvain is left out because "
                        "cuGraph's Louvain merged nothing at 1M (every account its own "
                        f"community), so its time isn't comparable.{six_note}"
                    )
                else:
                    st.info("No paired CPU/GPU benchmark rows found.")
            except Exception as exc:  # noqa: BLE001
                st.info(f"Benchmark figures unavailable: {exc}")

        with right:
            st.subheader("🎯 Detection quality vs ground truth")
            try:
                pr = helpers.fetch_detection_quality(backend=backend)
                m1, m2 = st.columns(2)
                m1.metric("Precision", f"{pr['precision']:.1%}")
                m2.metric("Recall", f"{pr['recall']:.1%}")
                if meta["is_demo_sample"]:
                    st.caption(
                        f"Computed over the 22 Demo Sample rings only (risk ≥ "
                        f"{helpers.RISK_THRESHOLD}). These rings were picked to cover every "
                        "topology, which inflates recall. On the full seeded 1M graph: "
                        "77.3% precision, 33.9% recall (synthetic data)."
                    )
                else:
                    st.caption(
                        f"Accounts flagged in a ring (risk ≥ {helpers.RISK_THRESHOLD}) "
                        "scored against generator ground truth on synthetic data."
                    )
            except Exception as exc:  # noqa: BLE001
                st.info(f"Precision/recall unavailable: {exc}")

        st.divider()
        st.subheader("Recent analyst decisions")
        try:
            st.dataframe(helpers.fetch_recent_decisions(backend=backend),
                         width="stretch", hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.info(f"No decisions yet: {exc}")
    else:
        st.info("Connect a warehouse backend to populate the overview.")


# --------------------------------------------------------------- Ring queue
with tab_queue:
    st.subheader("Investigation queue — ranked by exposure × risk")
    if connected:
        try:
            queue = helpers.fetch_ring_queue(backend=backend)
            st.dataframe(
                queue, width="stretch", hide_index=True,
                column_config={
                    "total_amount": st.column_config.NumberColumn(
                        "total_amount (₹)", format="%.0f"
                    )
                },
            )
            st.caption(f"{len(queue)} rings · open the Ring detail tab to inspect one.")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Queue unavailable: {exc}")
    else:
        st.info("Connect a warehouse backend to load the ring queue.")


# --------------------------------------------------------------- Ring detail
with tab_detail:
    if connected:
        try:
            rings = helpers.fetch_ring_queue(backend=backend)
            if rings.empty:
                st.info("No detected rings in the warehouse.")
            else:
                labels = {
                    f"{r.ring_id}  ·  {r.pattern_label}  ·  risk {r.risk_score}": r.ring_id
                    for r in rings.itertuples()
                }
                pick = st.selectbox("Select a ring to investigate", list(labels))
                ring_id = labels[pick]
                summ = helpers.fetch_ring_summary_row(ring_id, backend=backend)

                if summ is not None:
                    cols = st.columns(5)
                    cols[0].metric("Pattern", str(summ["pattern_label"]))
                    cols[1].metric("Risk", f"{summ['risk_score']}")
                    cols[2].metric("Accounts", f"{int(summ['n_accounts'])}")
                    cols[3].metric("Exposure", f"₹{float(summ['total_amount']):,.0f}")
                    cols[4].metric("Cyclicity", f"{float(summ['cyclicity']):.2f}")

                    gcol, ccol = st.columns([1, 1])
                    with gcol:
                        st.subheader("Money-flow subgraph")
                        try:
                            members, edges_df = helpers.fetch_ring_subgraph(
                                ring_id, backend=backend
                            )
                            if members:
                                fig = helpers.draw_subgraph(edges_df, members)
                                try:
                                    st.pyplot(fig)
                                finally:
                                    plt.close(fig)
                            else:
                                st.info("No detected members for this ring.")
                        except Exception as exc:  # noqa: BLE001
                            st.warning(f"Subgraph unavailable: {exc}")

                        with st.expander("🔍 Graph-tools preview: find_ring_cycles "
                                         "(same function the MCP server exposes, run "
                                         "in-process, $0)"):
                            cycle_info = find_ring_cycles(ring_id)
                            st.caption(
                                f"Cycles found: **{cycle_info.get('cycles_found', 0)}** · "
                                f"Internal txns: **{cycle_info.get('internal_txns', 0)}** · "
                                "Internal volume: "
                                f"**₹{cycle_info.get('internal_amount', 0.0):,.2f}**"
                            )
                            if cycle_info.get("cycles"):
                                top = cycle_info["cycles"][0]
                                path = " → ".join(top["accounts"])
                                st.code(
                                    f"{top['n_hops']}-hop cycle (bottleneck "
                                    f"₹{top['bottleneck_amount']:,.2f}):\n{path}"
                                )

                    with ccol:
                        st.subheader("Case file")
                        persisted = helpers.fetch_persisted_case_file(ring_id, backend=backend)
                        gen = st.button(
                            "🤖 Generate fresh case file (live agent)",
                            help="Runs the ADK workflow (triage → investigator → casefile "
                                 "→ verifier) using GEMINI_API_KEY or Vertex AI.",
                        )
                        if gen:
                            if not helpers.live_generation_configured():
                                st.warning(
                                    "No live model credentials configured. Set "
                                    "`GEMINI_API_KEY` (or `GOOGLE_GENAI_USE_VERTEXAI=TRUE` "
                                    "with `FRAUDGRAPH_PROJECT_ID`) to generate a new case "
                                    "file."
                                )
                            else:
                                with st.spinner(
                                    "Running triage → investigator → case-file agents…"
                                ):
                                    try:
                                        import asyncio

                                        from app.agents.run_fraud_desk import generate_case_file

                                        res = asyncio.run(generate_case_file(ring_id))
                                        if not res["verified"]:
                                            failed = [
                                                c["name"]
                                                for c in res["verification"].get("checks", [])
                                                if not c["passed"]
                                            ]
                                            st.error(
                                                f"Verifier rejected the case file: {failed}"
                                            )
                                        else:
                                            st.session_state[f"cf_{ring_id}"] = res
                                            st.success(
                                                f"Verified · {len(res['txn_ids'])} cited txns "
                                                "checked against the warehouse."
                                            )
                                    except Exception as exc:  # noqa: BLE001
                                        st.warning(
                                            f"Live agent unavailable ({exc}). "
                                            "Showing persisted case file if available."
                                        )

                        pending = st.session_state.get(f"cf_{ring_id}")
                        casefile_md = None
                        if pending:
                            casefile_md = pending["verification"]["narrative_md"]
                        elif persisted is not None:
                            casefile_md = persisted["narrative_md"]
                            ev_count = len(persisted.get("evidence_txn_ids") or [])
                            st.caption(
                                f"Persisted case file · model: `{persisted['model']}` · "
                                f"status: **{persisted['status']}** · action: "
                                f"`{persisted['recommended_action']}` · "
                                f"{ev_count} evidence txns"
                            )

                        if casefile_md:
                            with st.container(height=380, border=True):
                                st.markdown(helpers.escape_markdown_dollars(casefile_md))

                        if persisted is not None and not pending:
                            v_res, source = helpers.reverify_stored_case(
                                persisted, float(summ["total_amount"]), backend=backend
                            )
                            passed_n = sum(1 for c in v_res.checks if c.passed)
                            what = ("on the original agent output from its live-run trace"
                                    if source == "original" else
                                    "on the stored row; ring total and evidence sum taken "
                                    "from the warehouse")
                            label = (
                                f"{'✅' if v_res.passed else '⚠️'} Deterministic verifier: "
                                f"{passed_n}/{len(v_res.checks)} checks passed {what} ($0)"
                            )
                            with st.expander(label):
                                checks_df = pd.DataFrame([
                                    {"check": c.name,
                                     "status": "PASS" if c.passed else "FAIL",
                                     "detail": c.detail}
                                    for c in v_res.checks
                                ])
                                st.dataframe(checks_df, width="stretch", hide_index=True)

                        if pending and pending.get("awaiting_decision"):
                            st.markdown("**Analyst decision (resumes paused ADK session)**")
                            note = st.text_input(
                                "Note", key=f"note_{ring_id}",
                                placeholder="rationale recorded with the decision",
                            )
                            d1, d2, d3 = st.columns(3)
                            decision = None
                            if d1.button("✅ Approve (freeze)", key=f"ap_{ring_id}"):
                                decision = "approve"
                            if d2.button("⤴️ Escalate", key=f"es_{ring_id}"):
                                decision = "escalate"
                            if d3.button("❌ Reject", key=f"rj_{ring_id}"):
                                decision = "reject"
                            if decision:
                                try:
                                    import asyncio

                                    from app.agents.run_fraud_desk import submit_decision

                                    out = asyncio.run(
                                        submit_decision(
                                            pending["session_id"], pending["interrupt_id"],
                                            decision,
                                            note or f"decided via console ({decision})",
                                        )
                                    )
                                    st.session_state.pop(f"cf_{ring_id}", None)
                                    st.success(
                                        f"Decision '{decision}' recorded: {out['outcome']}"
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    st.error(f"Could not record decision: {exc}")
                        elif not casefile_md:
                            st.info(
                                "No stored case file for this ring. Five Demo Sample rings "
                                "(one per fraud topology) have one from the live run. Set "
                                "`GEMINI_API_KEY` and click *Generate* above to run the "
                                "agents on this ring."
                            )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Ring detail unavailable: {exc}")
    else:
        st.info("Connect a warehouse backend to investigate rings.")


# --------------------------------------------------------------- Benchmark
with tab_bench:
    st.subheader("CPU vs GPU — same Colab T4 VM, cold runs")
    if connected:
        try:
            cold_rows = helpers.fetch_cold_benchmarks(backend=backend)
            bench_summary = helpers.summarize_benchmarks(cold_rows)
            per_size = bench_summary["per_size"]
            if not per_size:
                st.info("No benchmark rows in the warehouse.")
            else:
                cc1, cc2 = st.columns([2, 1])
                fig = helpers.draw_benchmark_chart(per_size)
                try:
                    cc1.pyplot(fig)
                finally:
                    plt.close(fig)
                cc2.dataframe(bench_summary["table"], width="stretch", hide_index=True)
                st.caption(
                    "Latest cold run per scale on the same Colab T4 VM (`SEED = 42`). The "
                    "chart and the 5-stage columns cover load, ETL, graph build, WCC and "
                    "PageRank; the 6-stage columns add Louvain, which merged nothing on the "
                    "GPU at 1M. The CPU baseline wasn't run at 20M (not enough Colab RAM)."
                )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Benchmark unavailable: {exc}")
    else:
        st.info("Connect a warehouse backend to load the benchmark.")
