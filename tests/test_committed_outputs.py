"""Checks on the committed Colab T4 outputs ($0, offline): the results CSV the README
quotes, and the Demo Sample fixture in data/demo_sample/."""

import json

import pandas as pd
import pytest
from nb_harness import REPO
from test_notebook_phase1 import DEMO_SCHEMAS

RESULTS = REPO / "benchmarks" / "t4_colab_results.csv"
DEMO = REPO / "data" / "demo_sample"


@pytest.fixture(scope="module")
def results():
    return pd.read_csv(RESULTS).set_index("scale")


def test_results_cover_three_scales_from_one_notebook_version(results):
    assert list(results.index) == ["1m", "10m", "20m"]
    assert results.notebook_version.nunique() == 1
    assert results.seed.eq(42).all() and results.data_matches_expected.all()
    assert results.leiden_seeded.all() and results.leiden_repeatable.all()
    assert results.hub_drop_top.tolist() == [8, 77, 155]


def test_reporting_rule_applied(results):
    large = results.loc[["10m", "20m"]]
    floor_met = (large.precision >= 0.80).all()
    assert results.loc["1m", "detection_reported"]
    assert large.detection_reported.eq(floor_met).all()


def test_readme_numbers_match_results(results):
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    r1, r10, r20 = results.loc["1m"], results.loc["10m"], results.loc["20m"]
    # Headline: five matched stages (six-stage total minus Louvain on each engine).
    g5 = {s: results.loc[s, "gpu_e2e_6stage_s"] - results.loc[s, "gpu_louvain_s"]
          for s in ("1m", "10m", "20m")}
    c5 = {s: results.loc[s, "cpu_e2e_6stage_s"] - results.loc[s, "cpu_louvain_s"]
          for s in ("1m", "10m")}
    expected = [f"{g5[s]:.1f}s" for s in g5] + [f"{c5[s]:.1f}s" for s in c5]
    expected += [f"{c5[s] / g5[s]:.1f}×" for s in c5]
    # Secondary: the six-stage totals the chart shows.
    expected += [f"{r1.gpu_e2e_6stage_s:.1f}s", f"{r1.cpu_e2e_6stage_s:.1f}s",
                 f"{r10.gpu_e2e_6stage_s:.1f}s", f"{r10.cpu_e2e_6stage_s:.1f}s",
                 f"{r20.gpu_e2e_6stage_s:.1f}s", f"({r1.speedup_6stage:.0f}×)",
                 f"({r10.speedup_6stage:.0f}×)"]
    expected.append(f"precision {r1.precision:.2f}, recall {r1.recall:.2f}")
    for text in expected:
        assert text in readme, text


def test_demo_sample_fixture():
    manifest = json.loads((DEMO / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["label"] == "Demo Sample (subset of 1M graph)"
    assert sorted(manifest["topologies_covered"]) == ["CHAIN", "CYCLE", "DISPERSE",
                                                       "DORMANT", "SMURF"]
    tables = {n: pd.read_parquet(DEMO / f"{n}.parquet") for n in DEMO_SCHEMAS}
    for name, cols in DEMO_SCHEMAS.items():
        assert list(tables[name].columns) == cols, name
    for name, n in manifest["rows"].items():
        assert len(tables[name]) == n, name
    acc, tx = tables["accounts"], tables["transactions"]
    assert tx.src_account.isin(acc.account_id).all() and tx.dst_account.isin(acc.account_id).all()
    detected = tables["ring_assignments"].query("method == 'leiden'")
    assert set(detected.ring_id) == set(tables["ring_features"].ring_id)
    assert sum(p.stat().st_size for p in DEMO.glob("*.parquet")) < 2_000_000


# Stage 2: case files from the spend-approved live run ------------------------------
LIVE = DEMO / "live_run"


def _latest_traces():
    """ring_id -> newest trace (run folders are named by UTC timestamp)."""
    traces = {}
    for path in sorted(LIVE.glob("*/R-*.json")):
        traces[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return traces


def test_stored_case_files_reverify_and_match_their_traces():
    from app.agents.verifier import verify_case_file
    from app.storage import get_backend

    be = get_backend()
    stored = be.query("SELECT ring_id, pattern, recommended_action, evidence_txn_ids, model, "
                      "status FROM {case_files}")
    traces = _latest_traces()
    assert stored, "Stage 2 case files missing"
    assert len({r["ring_id"] for r in stored}) == len(stored)            # no duplicates
    for row in stored:
        trace = traces[row["ring_id"]]
        res = verify_case_file(trace["casefile_md"], row["ring_id"])
        assert res.passed, (row["ring_id"], res.failed())
        assert row["pattern"] == res.summary["pattern"]
        assert row["recommended_action"] == res.summary["recommended_action"]
        assert list(row["evidence_txn_ids"]) == res.summary["evidence_txn_ids"]
        assert row["model"] == trace["model"] == "gemini-3.8-flash"
        assert trace["mcp_tools_called"] == ["find_ring_cycles", "find_shared_device_neighbors",
                                             "trace_fund_hops"]


def test_every_stored_case_file_has_one_decision():
    from app.storage import get_backend

    be = get_backend()
    cases = {r["ring_id"]: r["status"] for r in be.query("SELECT ring_id, status FROM "
                                                         "{case_files}")}
    decisions = be.query("SELECT ring_id, decision, note FROM {analyst_decisions}")
    assert sorted(d["ring_id"] for d in decisions) == sorted(cases)
    status = {"approve": "approved", "reject": "rejected", "escalate": "escalated"}
    for d in decisions:
        assert cases[d["ring_id"]] == status[d["decision"]]
        assert d["note"].startswith("Sample decision")


def test_live_traces_hold_no_ground_truth_or_secrets():
    for path in LIVE.glob("*/*.json"):
        text = path.read_text(encoding="utf-8")
        assert not any(m in text for m in ("is_mule_gt", "is_fraud_gt", "GT-", "AIza")), path
