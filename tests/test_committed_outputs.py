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
