"""Offline checks for notebooks/01_gpu_pipeline_benchmark.ipynb ($0, no GPU, no GCP).

Static checks pin the settings fixed before the seeded Colab rerun. The smoke run
executes every code cell on a small seeded graph with pandas/NetworkX stand-ins for
cuDF/cuGraph (see nb_harness.py) and checks the files the Colab run will produce.
"""

import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from nb_harness import REPO, cell_source, load_cells, run_notebook

sys.path.insert(0, str(REPO / "generator"))
import generate as gen  # noqa: E402

DEMO_SCHEMAS = {  # column order of the matching tables in infra/schemas.sql
    "accounts": ["account_id", "created_at", "geo", "base_risk", "is_mule_gt"],
    "transactions": ["txn_id", "ts", "src_account", "dst_account", "amount", "channel",
                     "device_id", "is_fraud_gt"],
    "ring_assignments": ["account_id", "ring_id", "method", "run_id"],
    "ring_features": ["ring_id", "n_accounts", "n_txns", "total_amount", "density",
                      "cyclicity", "fanin_ratio", "burstiness", "pattern_label",
                      "risk_score"],
    "benchmarks": ["run_id", "engine", "operation", "n_edges", "wall_seconds", "warm",
                   "hardware", "library_versions", "status"],
}


def config_namespace():
    ns = {}
    exec(cell_source("config"), ns)
    return ns


def injector_counts(edges, seed=42, days=90):
    """Replay the generator's RNG up to fraud injection (cheap: no background rows)."""
    rng = np.random.default_rng(seed)
    n_bg = max(2000, edges // 20)
    day_p = gen.DOW_W[np.arange(days) % 7]
    day_p = day_p / day_p.sum()
    rng.pareto(1.16, n_bg)
    rng.pareto(1.05, n_bg)
    inj = gen.FraudInjector(rng, n_bg, days, day_p)
    inj.inject(edges, 1.0)
    return {"accounts_total": inj.next_account, "accounts_mule": len(inj.accounts),
            "fraud_txns": sum(1 for r in inj.rows if r[6])}


# ---------------------------------------------------------------- static checks

def test_fixed_settings():
    ns = config_namespace()
    assert ns["WRITE_TO_BQ"] is False
    assert ns["SEED"] == 42
    assert ns["DATA_SOURCE"] == "generate"
    assert (ns["HUB_CUT_FLOOR"], ns["HUB_CUT_RATE"]) == (8, 0.00015)
    assert ns["HUB_CUT_RULE"] == "max(8, int(n_accounts * 0.00015))"
    assert ns["RISK_THRESHOLD"] == 60
    assert ns["PRECISION_FLOOR"] == 0.80
    assert set(ns["EXPECTED"]) == {"1m", "10m", "20m"}


@pytest.mark.parametrize("scale,edges,hubs", [("1m", 1_000_000, 8),
                                               ("10m", 10_000_000, 77),
                                               ("20m", 20_000_000, 155)])
def test_expected_counts_and_hub_cut_match_generator(scale, edges, hubs):
    ns = config_namespace()
    counts = injector_counts(edges)
    assert ns["EXPECTED"][scale] == counts
    assert ns["hub_cut"](counts["accounts_total"]) == hubs


def test_generator_hash_pinned_in_notebook():
    digest = hashlib.sha256((REPO / "generator" / "generate.py").read_bytes()).hexdigest()
    assert config_namespace()["GENERATOR_SHA256"] == digest


def test_leiden_seeded_and_pagerank_layout():
    assert "cugraph.leiden(dg.graph, random_state=SEED)" in cell_source("detect")
    assert "store_transposed=True" in cell_source("graph-gpu")


def test_rapids_install_matches_preinstalled_cuda():
    src = cell_source("installs")
    assert "cu12" not in src and "cu13" not in src     # CUDA major is detected, not assumed
    assert "-c constraints.txt" in src                  # pandas/numpy pinned during installs


def test_no_hardcoded_gcp_project_or_retired_scale():
    text = "\n".join(src for _, _, src in load_cells())
    assert '"50m"' not in text
    # GCP project and bucket come only from env vars with empty defaults (no hardcoded ids).
    assert 'PROJECT_ID = os.environ.get("FRAUDGRAPH_PROJECT_ID", "")' in text
    assert 'BUCKET = os.environ.get("FRAUDGRAPH_BUCKET", "")' in text
    assert "fraudgraph-data-" not in text


# ---------------------------------------------------------------- smoke run

@pytest.fixture(scope="module")
def nb_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("colab")
    gen_dir = work / "fraudgraph_repo" / "generator"
    gen_dir.mkdir(parents=True)
    shutil.copy(REPO / "generator" / "generate.py", gen_dir / "generate.py")
    subprocess.run([sys.executable, str(gen_dir / "generate.py"), "--edges", "1e5",
                    "--out", str(work / "data" / "1m"), "--seed", "42"],
                   check=True, capture_output=True)
    ns = run_notebook(work, overrides={"N_EDGES": 100_000})
    return work, ns


def outputs(work):
    return work / "fraudgraph_outputs"


def test_summary_and_results_csv(nb_run):
    work, ns = nb_run
    out = outputs(work)
    summary = json.loads((out / "benchmarks" / "parts" / "1m_summary.json").read_text())
    assert summary["hub_drop_top"] == 8                 # floor applies to small graphs
    assert summary["leiden_seeded"] is True
    assert summary["generator_sha256"] == ns["GENERATOR_SHA256"]
    assert 0.0 <= summary["precision"] <= 1.0 and 0.0 <= summary["recall"] <= 1.0
    assert summary["leiden_repeatable"] is True         # stand-in is deterministic
    assert summary["gpu_e2e_6stage_s"] > 0 and summary["cpu_e2e_status"] == "ok"

    results = pd.read_csv(out / "benchmarks" / "t4_colab_results.csv")
    assert list(results.scale) == ["1m"]
    for col in ("provenance", "hub_cut_rule", "hub_drop_top", "precision", "recall",
                "leiden_repeatable", "reporting_policy", "cudf_version",
                "cugraph_version", "gpu_name", "speedup_6stage"):
        assert col in results.columns, col
    assert results.reporting_policy[0] == "detection (canonical 1M)"
    assert (out / "assets" / "benchmark_chart.png").stat().st_size > 0
    assert (work / "fraudgraph_outputs.zip").exists()


def test_demo_sample_tables(nb_run):
    work, _ = nb_run
    demo = outputs(work) / "data" / "demo_sample"
    tables = {name: pd.read_parquet(demo / f"{name}.parquet") for name in DEMO_SCHEMAS}
    for name, cols in DEMO_SCHEMAS.items():
        assert list(tables[name].columns) == cols, name

    manifest = json.loads((demo / "manifest.json").read_text())
    assert manifest["label"] == "Demo Sample (subset of 1M graph)"
    total = sum(p.stat().st_size for p in demo.glob("*.parquet"))
    assert total <= 2_000_000

    tx, acc = tables["transactions"], tables["accounts"]
    ra, rf = tables["ring_assignments"], tables["ring_features"]
    assert tx.txn_id.is_unique
    assert set(tx.src_account) | set(tx.dst_account) <= set(acc.account_id)
    detected = ra[ra.method == "leiden"]
    assert set(detected.ring_id) == set(rf.ring_id)
    assert len(rf) == manifest["rings"]
    assert set(ra.method) <= {"leiden", "ground_truth"}

    # every ring-internal transaction of the source graph is in the sample
    source = pd.read_parquet(work / "data" / "1m" / "transactions")
    ring_of = dict(zip(detected.account_id, detected.ring_id, strict=True))
    s, d = source.src_account.map(ring_of), source.dst_account.map(ring_of)
    internal = set(source.loc[s.notna() & (s == d), "txn_id"])
    assert internal and internal <= set(tx.txn_id)
    # and some 1-hop neighbour traffic (neither endpoint a ring member) is included
    assert (~tx.src_account.isin(ring_of) & ~tx.dst_account.isin(ring_of)).any()


def test_repeat_session_records_cross_session_match(nb_run):
    work, ns = nb_run
    run_notebook(work, overrides={"N_EDGES": 100_000, "RUN_ID": ns["RUN_ID"] + "-repeat"},
                 start_at="config", ns=dict(ns))
    parts = outputs(work) / "benchmarks" / "parts"
    summary = json.loads((parts / "1m_summary.json").read_text())
    assert summary["cross_session_match"] is True
    assert summary["cross_session_prev_run_id"] == ns["RUN_ID"]
    assert (parts / "1m_history.jsonl").exists()


@pytest.mark.parametrize("p10,p20,mode,reported", [(0.85, 0.81, "option_c", True),
                                                   (0.85, 0.79, "option_a", False),
                                                   (0.42, 0.90, "option_a", False)])
def test_reporting_rule_for_large_scales(nb_run, p10, p20, mode, reported):
    work, ns = nb_run
    parts = outputs(work) / "benchmarks" / "parts"
    base = json.loads((parts / "1m_summary.json").read_text())
    fakes = []
    for scale, p in (("10m", p10), ("20m", p20)):
        path = parts / f"{scale}_summary.json"
        path.write_text(json.dumps({**base, "scale": scale, "precision": p,
                                    "n_edges": int(scale[:-1]) * 1_000_000}))
        fakes.append(path)
    try:
        scratch = dict(ns)
        run_notebook(work, start_at="assemble", ns=scratch,
                     cells=[("assemble", cell_source("assemble"))])
        assert scratch["MODE"] == mode
        results = pd.read_csv(outputs(work) / "benchmarks" / "t4_colab_results.csv")
        large = results[results.scale.isin(["10m", "20m"])]
        assert list(large.detection_reported) == [reported, reported]
        assert results.loc[results.scale == "1m", "detection_reported"].item()
    finally:
        for path in fakes:
            path.unlink()


def test_no_numpy_only_scalar_calls():
    # Reductions return numpy scalars on pandas but may return plain Python ones elsewhere
    # (the Colab Run B comparison failed on `.item()`); only py_scalar may call .item().
    for cid, _, src in load_cells():
        lines = [ln for ln in src.splitlines() if ".item()" in ln]
        assert all("hasattr(v, \"item\")" in ln for ln in lines), (cid, lines)


def test_cpu_baseline_guard_present():
    src = cell_source("harness")
    assert "is_proxy_object" in src and "backend_priority" in src


def test_gpu_only_run_like_20m(nb_run, tmp_path):
    # 20M runs without the CPU baseline: stages, chart, summary and assemble must still work.
    work, _ = nb_run
    shutil.copytree(work / "fraudgraph_repo", tmp_path / "fraudgraph_repo")
    shutil.copytree(work / "data", tmp_path / "data")
    ns = run_notebook(tmp_path, overrides={"N_EDGES": 100_000, "RUN_CPU_BASELINE": False,
                                           "RUN_WARM_CPU": False})
    s = json.loads((tmp_path / "fraudgraph_outputs/benchmarks/parts/1m_summary.json")
                   .read_text())
    assert s["cpu_e2e_6stage_s"] is None and s["cpu_e2e_status"] == "not run"
    assert s["speedup_6stage"] is None and isinstance(s["gpu_e2e_6stage_s"], float)
    assert isinstance(s["leiden_repeatable"], bool) and isinstance(s["precision"], float)
    assert (tmp_path / "fraudgraph_outputs/assets/benchmark_chart.png").exists()
    assert ns["MODE"] == "pending"


def test_detection_graph_build_is_deterministic(nb_run):
    # Rebuilding gives byte-identical integer edge lists, sorted ids, one edge per pair.
    _, ns = nb_run
    a, info = ns["build_detection_graph"](ns["edges_g"], ns["HUB_DROP_TOP"])
    b, _ = ns["build_detection_graph"](ns["edges_g"], ns["HUB_DROP_TOP"])
    assert sorted(a.graph.g.edges(data="weight")) == sorted(b.graph.g.edges(data="weight"))
    assert a.vertex_ids.equals(b.vertex_ids)
    assert a.vertex_ids.account_id.is_monotonic_increasing
    assert a.graph.g.number_of_edges() == info["detection_undirected_edges"]
    assert "renumber=False" in cell_source("detect")
    parts, _ = ns["leiden"](a)
    assert parts["vertex"].map(type).eq(str).all()     # partition keyed by account_id


def test_rebuilt_graph_partition_identical(nb_run):
    work, _ = nb_run
    s = json.loads((outputs(work) / "benchmarks/parts/1m_summary.json").read_text())
    assert s["partition_identical"] is True and s["leiden_repeatable"] is True
    assert s["notebook_version"] == "2026-12-11-deterministic-graph"


def test_cross_session_range_includes_previous_run_b(nb_run, tmp_path):
    # A previous session's Run B and stored range must widen this session's range.
    _, ns = nb_run
    parts = tmp_path / "fraudgraph_outputs/benchmarks/parts"
    parts.mkdir(parents=True)
    prev = {"run_id": "bench-1m-earlier", "flagged_fingerprint": "x", "precision": 0.5,
            "precision_run_b": 0.01, "precision_min": 0.01, "precision_max": 0.5,
            "recall": 0.5, "recall_run_b": 0.99, "recall_min": 0.5, "recall_max": 0.99}
    (parts / "1m_summary.json").write_text(json.dumps(prev))
    scratch = dict(ns, RANGE=dict(ns["RANGE"]))
    run_notebook(tmp_path, start_at="persist", ns=scratch,
                 cells=[("persist", cell_source("persist"))])
    s = json.loads((parts / "1m_summary.json").read_text())
    assert s["precision_min"] == 0.01 and s["recall_max"] == 0.99
    assert s["cross_session_match"] is False


def test_constraints_written_before_any_install():
    src = cell_source("installs")
    assert src.index('write_text(') < src.index("if missing:")
