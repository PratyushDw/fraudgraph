"""Run the GPU benchmark notebook offline, on CPU, for tests.

`cudf` is replaced by pandas and `cugraph` by a small NetworkX-backed stand-in with the
same call signatures the notebook uses. This checks the notebook's plumbing (data
checks, ring extraction, determinism check, exports, reporting rule) without a GPU. It
says nothing about GPU timings or cuGraph's own clustering results.
"""

import json
import os
import pathlib
import re
import sys
import types

import matplotlib
import networkx as nx
import pandas as pd

matplotlib.use("Agg")   # headless: the notebook's plt.show() must never open a window

REPO = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "01_gpu_pipeline_benchmark.ipynb"
SHELL_LINE = re.compile(r"^(\s*)!.*$", re.MULTILINE)


def load_cells(path=NOTEBOOK):
    """Return [(cell_id, cell_type, source)] in notebook order."""
    nb = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return [(c.get("id"), c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def code_cells(path=NOTEBOOK):
    return [(cid, src) for cid, kind, src in load_cells(path) if kind == "code"]


def cell_source(cell_id, path=NOTEBOOK):
    for cid, _, src in load_cells(path):
        if cid == cell_id:
            return src
    raise KeyError(cell_id)


def strip_shell(src):
    """Replace IPython `!cmd` lines with `pass` so the cell is plain Python."""
    return SHELL_LINE.sub(r"\1pass", src)


# ---------------------------------------------------------------- stand-in modules

def fake_cudf():
    mod = types.ModuleType("cudf")
    mod.__version__ = "pandas-standin"
    mod.read_parquet = pd.read_parquet
    mod.concat = pd.concat
    mod.DataFrame = pd.DataFrame
    mod.Series = pd.Series
    return mod


class _Graph:
    def __init__(self, directed=False):
        self.directed = directed
        self.g = None

    def from_cudf_edgelist(self, df, source, destination, edge_attr=None,
                           store_transposed=False, renumber=True, **_):
        if not renumber:  # cuGraph needs integer vertex ids when it does not renumber
            assert all(pd.api.types.is_integer_dtype(df[c]) for c in (source, destination))
        g = nx.DiGraph() if self.directed else nx.Graph()
        weights = (df[edge_attr].astype(float) if edge_attr
                   else pd.Series(1.0, index=df.index))
        g.add_weighted_edges_from(zip(df[source], df[destination], weights, strict=True))
        self.g = g
        self.store_transposed = store_transposed


def _partition_frame(communities):
    rows = [(v, i) for i, comm in enumerate(communities) for v in sorted(comm)]
    return pd.DataFrame(rows, columns=["vertex", "partition"])


def fake_cugraph():
    mod = types.ModuleType("cugraph")
    mod.__version__ = "networkx-standin"
    mod.Graph = _Graph

    def weakly_connected_components(G):
        comps = (nx.weakly_connected_components(G.g) if G.directed
                 else nx.connected_components(G.g))
        df = _partition_frame(list(comps))
        return df.rename(columns={"partition": "labels"})

    def louvain(G):
        comms = nx.community.louvain_communities(G.g, weight="weight", seed=0)
        return _partition_frame(comms), nx.community.modularity(G.g, comms, weight="weight")

    def pagerank(G):
        pr = nx.pagerank(G.g, weight="weight")
        return pd.DataFrame({"vertex": list(pr), "pagerank": list(pr.values())})

    def leiden(G, max_iter=100, resolution=1.0, random_state=None, theta=1.0):
        # Louvain stands in for Leiden here; the notebook logic around it is what's tested.
        comms = nx.community.louvain_communities(G.g, weight="weight", resolution=resolution,
                                                 seed=random_state)
        return _partition_frame(comms), nx.community.modularity(G.g, comms, weight="weight")

    mod.weakly_connected_components = weakly_connected_components
    mod.louvain = louvain
    mod.pagerank = pagerank
    mod.leiden = leiden
    return mod


# ---------------------------------------------------------------- runner

def run_notebook(workdir, overrides=None, start_at=None, ns=None, cells=None):
    """Execute the notebook's code cells in `workdir` and return the namespace.

    overrides: names to set right after the config cell runs (e.g. N_EDGES).
    start_at:  cell id to resume from, reusing `ns` (for repeat-session checks).
    """
    cells = cells or code_cells()
    sys.modules["cudf"] = fake_cudf()
    sys.modules["cugraph"] = fake_cugraph()
    ns = ns if ns is not None else {"__name__": "__notebook__"}
    started = start_at is None
    prev_cwd = os.getcwd()
    os.chdir(workdir)
    try:
        for cid, src in cells:
            if not started:
                if cid != start_at:
                    continue
                started = True
            code = compile(strip_shell(src), f"<cell {cid}>", "exec")
            exec(code, ns)  # the repo's own notebook code
            if cid == "config" and overrides:
                ns.update(overrides)
    finally:
        os.chdir(prev_cwd)
    return ns
