"""Generator reproducibility: the same seed must give byte-identical tables."""

import subprocess
import sys

import pyarrow.parquet as pq
import pytest
from nb_harness import REPO

TABLES = ("accounts", "transactions", "ring_assignments")


def generate(out, seed=42, edges="1e5"):
    subprocess.run([sys.executable, str(REPO / "generator" / "generate.py"),
                    "--edges", edges, "--out", str(out), "--seed", str(seed)],
                   check=True, capture_output=True)
    return {t: pq.read_table(out / t) for t in TABLES}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("gen")
    return generate(base / "a"), generate(base / "b"), generate(base / "c", seed=7)


def test_same_seed_gives_identical_tables(runs):
    a, b, _ = runs
    for t in TABLES:
        assert a[t].equals(b[t]), t


def test_different_seed_gives_different_transactions(runs):
    a, _, c = runs
    assert not a["transactions"].equals(c["transactions"])


def test_ground_truth_assignments_cover_every_mule(runs):
    a, _, _ = runs
    accounts = a["accounts"].to_pandas()
    gt = a["ring_assignments"].to_pandas()
    assert set(gt.account_id) == set(accounts.loc[accounts.is_mule_gt, "account_id"])
    assert set(gt.method) == {"ground_truth"}
