"""Backend-agnostic queries, formatting, reverification and charts for the console.

Every query runs through `app/storage/backend.py` (DuckDB over `data/demo_sample/` by
default, or BigQuery when configured), with bound `@name` parameters and `in_list()`
for list membership — never f-string value interpolation.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
from typing import Any

import pandas as pd

from app.agents.verifier import VerificationResult, verify_case_file
from app.storage import Backend, get_backend

RISK_THRESHOLD = 60
QUEUE_LIMIT = 100
DECISIONS_LIMIT = 10
FIVE_STAGES = ("load_parquet", "etl_features", "graph_build", "wcc", "pagerank")
SIX_STAGES = (*FIVE_STAGES, "louvain")

# Match fenced ```...``` blocks or inline `...` code spans first so dollar signs inside
# code spans stay literal while bare `$` in prose is escaped for Streamlit's KaTeX parser.
_CODE_OR_DOLLAR = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)|(?<!\\)\$")


def escape_markdown_dollars(markdown: str) -> str:
    """Escape bare `$` outside Markdown code spans so Streamlit doesn't render prose as math."""
    if not markdown or "$" not in markdown:
        return markdown or ""

    def _sub(match: re.Match[str]) -> str:
        code = match.group(1)
        return code if code is not None else r"\$"

    return _CODE_OR_DOLLAR.sub(_sub, markdown)


def dataset_meta(backend: Backend | None = None) -> dict[str, Any]:
    """Identify whether the console is reading the committed Demo Sample or BigQuery."""
    be = backend or get_backend()
    if be.name != "duckdb":
        project = getattr(be, "project_id", "") or "default-project"
        dataset = getattr(be, "dataset", "fraudgraph")
        return {"backend": "bigquery", "is_demo_sample": False,
                "label": f"BigQuery ({project}.{dataset})"}
    data_dir = pathlib.Path(getattr(be, "data_dir", ""))
    manifest_path = data_dir / "manifest.json"
    label = f"DuckDB ({data_dir})"
    is_demo = False
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            label = str(manifest.get("label") or label)
            is_demo = "demo sample" in label.lower()
        except (OSError, json.JSONDecodeError):
            pass
    return {"backend": "duckdb", "is_demo_sample": is_demo, "label": label,
            "data_dir": str(data_dir)}


def live_generation_configured() -> bool:
    """True when Gemini API or Vertex AI credentials are present in the environment."""
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return True
    use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true")
    has_proj = bool(os.environ.get("FRAUDGRAPH_PROJECT_ID")
                    or os.environ.get("GOOGLE_CLOUD_PROJECT"))
    return use_vertex and has_proj


def fetch_overview_kpis(threshold: int = RISK_THRESHOLD,
                        backend: Backend | None = None) -> dict[str, Any]:
    be = backend or get_backend()
    rf = be.query(
        "SELECT COUNT(*) AS rings, COALESCE(SUM(total_amount), 0) AS exposure, "
        "COALESCE(SUM(CASE WHEN risk_score >= @threshold THEN 1 ELSE 0 END), 0) AS high_risk "
        "FROM {ring_features}",
        threshold=int(threshold),
    )[0]
    cf = be.query("SELECT COUNT(*) AS n FROM {case_files}")[0]["n"]
    dec = be.query("SELECT COUNT(*) AS n FROM {analyst_decisions}")[0]["n"]
    return {"rings": int(rf["rings"]), "exposure": float(rf["exposure"]),
            "high_risk": int(rf["high_risk"]), "case_files": int(cf),
            "decisions": int(dec)}


def fetch_detection_quality(threshold: int = RISK_THRESHOLD,
                            backend: Backend | None = None) -> dict[str, Any]:
    be = backend or get_backend()
    row = be.query(
        "WITH flagged AS ("
        "  SELECT DISTINCT ra.account_id "
        "  FROM {ring_assignments} ra "
        "  JOIN {ring_features} rf ON ra.ring_id = rf.ring_id "
        "  WHERE ra.method <> 'ground_truth' AND rf.risk_score >= @threshold"
        ") "
        "SELECT "
        "  COALESCE(SUM(CASE WHEN a.is_mule_gt AND f.account_id IS NOT NULL "
        "               THEN 1 ELSE 0 END), 0) AS tp, "
        "  COALESCE(SUM(CASE WHEN NOT a.is_mule_gt AND f.account_id IS NOT NULL "
        "               THEN 1 ELSE 0 END), 0) AS fp, "
        "  COALESCE(SUM(CASE WHEN a.is_mule_gt AND f.account_id IS NULL "
        "               THEN 1 ELSE 0 END), 0) AS fn "
        "FROM {accounts} a "
        "LEFT JOIN flagged f ON a.account_id = f.account_id",
        threshold=int(threshold),
    )[0]
    tp, fp, fn = int(row["tp"]), int(row["fp"]), int(row["fn"])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall}


def fetch_recent_decisions(limit: int = DECISIONS_LIMIT,
                           backend: Backend | None = None) -> pd.DataFrame:
    be = backend or get_backend()
    rows = be.query(
        "SELECT ring_id, decision, note, decided_at FROM {analyst_decisions} "
        "ORDER BY decided_at DESC, ring_id LIMIT @limit",
        limit=int(limit),
    )
    return pd.DataFrame(rows, columns=["ring_id", "decision", "note", "decided_at"])


def fetch_ring_queue(limit: int = QUEUE_LIMIT,
                     backend: Backend | None = None) -> pd.DataFrame:
    be = backend or get_backend()
    rows = be.query(
        "SELECT ring_id, pattern_label, risk_score, n_accounts, n_txns, "
        "ROUND(total_amount, 0) AS total_amount, "
        "ROUND(cyclicity, 3) AS cyclicity, ROUND(fanin_ratio, 3) AS fanin_ratio "
        "FROM {ring_features} "
        "ORDER BY risk_score * total_amount DESC, ring_id LIMIT @limit",
        limit=int(limit),
    )
    cols = ["ring_id", "pattern_label", "risk_score", "n_accounts", "n_txns",
            "total_amount", "cyclicity", "fanin_ratio"]
    return pd.DataFrame(rows, columns=cols)


def fetch_ring_summary_row(ring_id: str,
                           backend: Backend | None = None) -> dict[str, Any] | None:
    be = backend or get_backend()
    rows = be.query(
        "SELECT ring_id, n_accounts, n_txns, total_amount, density, cyclicity, "
        "fanin_ratio, burstiness, pattern_label, risk_score "
        "FROM {ring_features} WHERE ring_id = @ring_id",
        ring_id=ring_id,
    )
    return rows[0] if rows else None


def fetch_ring_subgraph(ring_id: str,
                        backend: Backend | None = None) -> tuple[list[str], pd.DataFrame]:
    be = backend or get_backend()
    member_rows = be.query(
        "SELECT DISTINCT account_id FROM {ring_assignments} "
        "WHERE ring_id = @ring_id AND method <> 'ground_truth' ORDER BY account_id",
        ring_id=ring_id,
    )
    members = [r["account_id"] for r in member_rows]
    if not members:
        return [], pd.DataFrame(columns=["src_account", "dst_account", "amount"])
    edge_rows = be.query(
        "SELECT src_account, dst_account, SUM(amount) AS amount "
        "FROM {transactions} "
        f"WHERE {be.in_list('src_account', 'm')} AND {be.in_list('dst_account', 'm')} "
        "GROUP BY src_account, dst_account ORDER BY src_account, dst_account",
        m=members,
    )
    return members, pd.DataFrame(edge_rows, columns=["src_account", "dst_account", "amount"])


def fetch_persisted_case_file(ring_id: str,
                              backend: Backend | None = None) -> dict[str, Any] | None:
    be = backend or get_backend()
    rows = be.query(
        "SELECT ring_id, created_at, pattern, narrative_md, evidence_txn_ids, "
        "recommended_action, model, status "
        "FROM {case_files} WHERE ring_id = @ring_id "
        "ORDER BY created_at DESC LIMIT 1",
        ring_id=ring_id,
    )
    return rows[0] if rows else None


def reverify_persisted_case(case_row: dict[str, Any], ring_total_amount: float,
                            backend: Backend | None = None) -> VerificationResult:
    """Verifier run on a stored case_files row rebuilt with its summary ($0). The ring
    total and evidence sum are filled in from the warehouse, so those two checks can't
    fail here; the citations, Evidence Table rows and the stated Financial Exposure
    still test what was stored. Prefer reverify_stored_case()."""
    be = backend or get_backend()
    ev_ids = list(case_row.get("evidence_txn_ids") or [])
    ev_sum = 0.0
    if ev_ids:
        tx_rows = be.query(
            f"SELECT amount FROM {{transactions}} WHERE {be.in_list('txn_id', 'ids')}",
            ids=ev_ids,
        )
        ev_sum = round(sum(float(r["amount"]) for r in tx_rows), 2)
    summary_block = json.dumps({
        "ring_id": case_row["ring_id"],
        "pattern": case_row["pattern"],
        "recommended_action": case_row["recommended_action"],
        "evidence_txn_ids": ev_ids,
        "ring_total_amount": round(float(ring_total_amount), 2),
        "evidence_amount_sum": ev_sum,
    })
    reconstructed = f"{case_row.get('narrative_md') or ''}\n\n```json\n{summary_block}\n```\n"
    return verify_case_file(reconstructed, target_ring_id=case_row["ring_id"], backend=be)


def find_live_trace(case_row: dict[str, Any],
                    backend: Backend | None = None) -> dict[str, Any] | None:
    """Newest live-run trace (data_dir/live_run/<run>/<ring>.json) whose original case
    file cites exactly this row's evidence. DuckDB only; BigQuery rows have no traces."""
    be = backend or get_backend()
    data_dir = getattr(be, "data_dir", None)
    if not data_dir:
        return None
    from app.agents.verifier import parse_summary

    ring_id = case_row["ring_id"]
    evidence = list(case_row.get("evidence_txn_ids") or [])
    for path in sorted(pathlib.Path(data_dir).glob(f"live_run/*/{ring_id}.json"), reverse=True):
        try:
            trace = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        summary, _ = parse_summary(trace.get("casefile_md") or "")
        if summary is not None and summary.evidence_txn_ids == evidence:
            return trace
    return None


def reverify_stored_case(case_row: dict[str, Any], ring_total_amount: float,
                         backend: Backend | None = None) -> tuple[VerificationResult, str]:
    """Re-run the verifier on a stored case file ($0). Uses the original agent output from
    its live-run trace when there is one, so every check tests what the model wrote;
    otherwise rebuilds the summary from the stored row ("reconstructed"), where the ring
    total and evidence sum come from the warehouse and only the prose and table are tested."""
    trace = find_live_trace(case_row, backend=backend)
    if trace is not None:
        res = verify_case_file(trace["casefile_md"], target_ring_id=case_row["ring_id"],
                               backend=backend or get_backend())
        return res, "original"
    return reverify_persisted_case(case_row, ring_total_amount, backend=backend), "reconstructed"


def fetch_cold_benchmarks(backend: Backend | None = None) -> list[dict[str, Any]]:
    """Cold benchmark rows deduplicated to the latest run_id per (n_edges, engine, operation)."""
    be = backend or get_backend()
    return be.query(
        "SELECT n_edges, engine, operation, wall_seconds, status, run_id "
        "FROM {benchmarks} "
        "WHERE NOT warm "
        "QUALIFY ROW_NUMBER() OVER ("
        "  PARTITION BY n_edges, engine, operation ORDER BY run_id DESC"
        ") = 1 "
        "ORDER BY n_edges, engine, operation"
    )


def _stage_total(rows: list[dict[str, Any]],
                 stages: tuple[str, ...]) -> tuple[float | None, str]:
    by_op = {r["operation"]: r for r in rows if r["operation"] in stages}
    if not by_op:
        return None, "not run"
    if any(str(r.get("status") or "").startswith("DNF") for r in by_op.values()):
        return None, "DNF"
    if len(by_op) < len(stages) or any(r.get("wall_seconds") is None for r in by_op.values()):
        return None, "partial"
    return round(sum(float(r["wall_seconds"]) for r in by_op.values()), 3), "ok"


def _fmt_stage(seconds: float | None, status: str) -> str:
    if status == "ok" and seconds is not None:
        return f"{seconds:.1f}s"
    if status == "DNF":
        return "DNF"
    return "—"


def summarize_benchmarks(cold_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute 5-stage (matched, no Louvain) and 6-stage totals without double-counting runs."""
    sizes = sorted({int(r["n_edges"]) for r in cold_rows if r.get("operation") in SIX_STAGES})
    table_rows: list[dict[str, str]] = []
    per_size: list[dict[str, Any]] = []
    for n in sizes:
        gpu_rows = [r for r in cold_rows if int(r["n_edges"]) == n and r["engine"] == "gpu"]
        cpu_rows = [r for r in cold_rows if int(r["n_edges"]) == n and r["engine"] == "cpu"]
        g5, g5_st = _stage_total(gpu_rows, FIVE_STAGES)
        c5, c5_st = _stage_total(cpu_rows, FIVE_STAGES)
        g6, g6_st = _stage_total(gpu_rows, SIX_STAGES)
        c6, c6_st = _stage_total(cpu_rows, SIX_STAGES)
        sp5 = round(c5 / g5, 1) if (g5 and c5 and g5_st == "ok" and c5_st == "ok") else None
        sp6 = round(c6 / g6, 1) if (g6 and c6 and g6_st == "ok" and c6_st == "ok") else None
        label = f"{int(n / 1e6)}M" if n >= 1_000_000 else f"{n:,}"
        per_size.append({
            "n_edges": n, "label": label,
            "gpu_5_s": g5, "gpu_5_status": g5_st, "cpu_5_s": c5, "cpu_5_status": c5_st,
            "speedup_5": sp5,
            "gpu_6_s": g6, "gpu_6_status": g6_st, "cpu_6_s": c6, "cpu_6_status": c6_st,
            "speedup_6": sp6,
        })
        table_rows.append({
            "edges": label,
            "GPU (5-stage)": _fmt_stage(g5, g5_st),
            "CPU (5-stage)": _fmt_stage(c5, c5_st),
            "speedup (5-stage)": f"{sp5:.1f}×" if sp5 is not None else "—",
            "GPU (6-stage)": _fmt_stage(g6, g6_st),
            "CPU (6-stage)": _fmt_stage(c6, c6_st),
        })
    comparable = [p for p in per_size if p["speedup_5"] is not None]
    headline = comparable[-1] if comparable else None
    cols = ["edges", "GPU (5-stage)", "CPU (5-stage)", "speedup (5-stage)",
            "GPU (6-stage)", "CPU (6-stage)"]
    return {"per_size": per_size, "headline": headline,
            "table": pd.DataFrame(table_rows, columns=cols)}


def draw_subgraph(edges_df: pd.DataFrame, members: list[str] | None = None):
    import matplotlib.pyplot as plt
    import networkx as nx

    g = nx.from_pandas_edgelist(edges_df, "src_account", "dst_account",
                                edge_attr="amount", create_using=nx.DiGraph())
    g.add_nodes_from(members or [])        # members without internal flows still show
    fig, ax = plt.subplots(figsize=(7, 5))
    if g.number_of_nodes():
        pos = nx.spring_layout(g, seed=42, k=0.9)
        nx.draw_networkx_nodes(g, pos, node_color="#76B900", node_size=520,
                               edgecolors="#3E6606", ax=ax)
        nx.draw_networkx_edges(g, pos, edge_color="#5F6368", width=1.4,
                               arrows=True, arrowsize=12, ax=ax,
                               connectionstyle="arc3,rad=0.08")
        nx.draw_networkx_labels(g, pos, font_size=7, ax=ax)
    ax.set_title(f"Ring subgraph — {g.number_of_nodes()} members, "
                 f"{g.number_of_edges()} internal flows")
    ax.axis("off")
    return fig


def draw_benchmark_chart(per_size: list[dict[str, Any]]):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(per_size))
    for off, (eng, color) in enumerate([("cpu", "#5F6368"), ("gpu", "#76B900")]):
        vals, hatch = [], []
        for item in per_size:
            sec = item[f"{eng}_5_s"]
            status = item[f"{eng}_5_status"]
            if status == "DNF":
                vals.append(1800.0)
                hatch.append(True)
            elif sec is not None:
                vals.append(float(sec))
                hatch.append(False)
            else:
                vals.append(0.0)
                hatch.append(False)
        bars = ax.bar(x + (off - 0.5) * 0.4, vals, width=0.38, color=color, label=eng.upper())
        for i, (v, h) in enumerate(zip(vals, hatch)):
            if v > 0:
                bars[i].set_hatch("//" if h else None)
                label = "DNF" if h else f"{v:.1f}s"
                ax.text(x[i] + (off - 0.5) * 0.4, v, label, ha="center", va="bottom",
                        fontsize=8)
            elif eng == "cpu" and per_size[i]["cpu_5_status"] == "not run":
                anchor = per_size[i]["gpu_5_s"] or 1.0
                ax.text(x[i] + (off - 0.5) * 0.4, anchor, "CPU\nnot run", ha="center",
                        va="bottom", fontsize=7.5, color="#5F6368")
    ax.set_yscale("log")
    ax.set_xticks(x, [p["label"] for p in per_size])
    ax.set_ylabel("end-to-end wall seconds, 5 matched stages (log)")
    ax.set_xlabel("transaction edges")
    ax.set_title("FraudGraph pipeline — 5 matched stages: GPU (cuDF+cuGraph) vs CPU")
    ax.legend()
    return fig
