# FraudGraph

Fraud rings don't look like fraud one transaction at a time. A mule account
receiving forty small transfers looks like a shopkeeper; a laundering loop looks
like friends paying each other back. The pattern only shows up when you look at
the *graph* — and running graph algorithms over millions of transactions on a CPU
is too slow for a same-day freeze decision.

FraudGraph does two things about that:

1. **Detects rings on a GPU.** cuDF + cuGraph run five like-for-like stages
   (load, ETL, graph build, WCC, PageRank) over a 10M-edge transaction graph in
   3.2 seconds on a Colab T4, about 45× faster than pandas + NetworkX (142
   seconds) on the same machine. GPU-only ring detection (seeded Leiden and ring
   extraction) adds 4.3 seconds at 10M.
2. **Investigates them with agents.** An ADK workflow (Gemini, `gemini-3.8-flash`
   by default) triages the queue, gathers evidence through parameterized
   warehouse tools and a custom MCP server of graph tools (money cycles, fund
   traces, shared devices), and writes a SAR-style case file. A deterministic
   verifier checks every cited ID, evidence row and total against the warehouse
   before an analyst sees it; the analyst approves, rejects or escalates — the
   agent never acts on its own.

**Console:** deployed on Cloud Run for the hackathon (July 2026) and since taken
down; screenshots below and in `assets/screenshots/`.

Built solo for the Google Gen AI Academy APAC Cohort 2 hackathon, Problem
Statement 2 (NVIDIA acceleration track).

## Results

Fresh seeded run on a Colab T4 VM (11 Dec 2026): its own CPU vs its own GPU,
cold runs, identical logical operations on both engines, `SEED = 42`. Every
number below comes from
[benchmarks/t4_colab_results.csv](benchmarks/t4_colab_results.csv); per-stage
rows are in [benchmarks/t4_colab_stages.csv](benchmarks/t4_colab_stages.csv).

Five matched stages: load, ETL/features, graph build, WCC, PageRank.

| edges | GPU (cuDF + cuGraph) | CPU (pandas + NetworkX) | speedup |
|------:|---------------------:|------------------------:|--------:|
|    1M |                 1.2s |                   16.9s |   14.5× |
|   10M |                 3.2s |                  142.0s |   44.6× |
|   20M |                 3.8s | not run (exceeds Colab RAM) |    — |

**Quote the 10M figure.** Across the Colab sessions I ran, the five-stage
speedup was 44.6–50.3× at 10M but 3.7–14.5× at 1M, where GPU start-up cost and
CPU timing noise dominate. Read the speedups as an order of magnitude, not a
constant.

**Why Louvain is left out of the headline.** Louvain is timed on both engines,
and the chart below includes it. But at 1M, cuGraph's Louvain collapsed to
singletons on this graph (51,693 communities for 51,693 accounts, modularity
−0.015), so it finished almost at once with nothing merged, while NetworkX's
Louvain ran for 15s at 1M and 237s at 10M. Timing those against each other
isn't like-for-like. (Community counts weren't recorded at 10M and 20M.) With
Louvain included, all six stages take 1.3s vs 31.9s at 1M (25×), 3.7s vs 379.4s
at 10M (104×), and 8.8s on the GPU at 20M.

**Detection quality** at 1M edges, against the generator's ground-truth labels
(risk score ≥ 60): **precision 0.77, recall 0.34** — 761 accounts flagged in 28
rings, 588 of them true mules out of 1,734. The detection settings (hub cut
`max(8, int(n_accounts × 0.00015))`, risk threshold, ring-size window) were
fixed before the run and not tuned on ground truth.

- **Repeatable:** at all three scales the notebook rebuilds the detection graph
  from scratch and reruns seeded Leiden; the partition and the flagged accounts
  were identical both times.
- **10M and 20M are reported as compute benchmarks only.** The rule set before
  the run was to publish 10M/20M detection metrics only if both cleared
  precision 0.80; 10M came in at 0.76, so neither is quoted here (the measured
  values are in the CSV).
- **Recall is the known weak spot.** Dispersal-mule accounts connect to a
  shared source rather than to each other, so community detection alone can't
  see them as a group. That's the first thing I'd attack with more time.

For the record, the hackathon submission showed GPU 2.5s / CPU 20.4s at 1M,
7.0s / 380.6s at 10M and precision 0.92 / recall 0.40 (submitted run, 5 Jul 2026
console screenshot). That run used unseeded Leiden, so the committed notebook
does not reproduce it; the numbers above are what it does reproduce.

Ring detection runs seeded **Leiden** on a graph with the top-degree merchant
hubs removed, since those hubs are what stop Louvain from merging anything. The
graph is built deterministically (vertex ids in sorted account order, no cuGraph
renumbering), which is what makes the seeded run repeatable.

![Benchmark](assets/benchmark_chart.png)

*Chart: all six stages, Louvain included, as produced by the executed notebook.*

## Console (July 2026 hackathon build)

Screenshots from the Cloud Run deployment, with agents on Gemini 2.5 Flash
(submitted run, 5 Jul 2026 console screenshots). The ring IDs and figures in
them come from that run, not the seeded run above.

| Ring queue | Ring detail + money-flow subgraph | Case file |
|---|---|---|
| ![Ring queue](assets/screenshots/02_ring_queue.png) | ![Ring detail](assets/screenshots/03_ring_detail_subgraph.png) | ![Case file](assets/screenshots/04_casefile_narrative.png) |

## Architecture

![Architecture](assets/architecture.svg)

- **Warehouse:** one storage layer ([app/storage/backend.py](app/storage/backend.py))
  over DuckDB (the committed Demo Sample, no credentials) or BigQuery. The
  hackathon ran on BigQuery and Cloud Run, since torn down.
- **Model:** Gemini through the Gemini API or Vertex AI; `FRAUDGRAPH_MODEL`
  (default `gemini-3.8-flash`) with a low thinking level. The July build ran
  Gemini 2.5 Flash.
- **NVIDIA:** cuDF for the ETL/feature stage, cuGraph for WCC / Louvain /
  PageRank / Leiden, on a Colab T4
- **Agents:** google-adk 2.3 workflow: triage → investigator → case-file →
  verify → analyst approval → record decision. Each agent gets only the tools it
  needs. The four warehouse lookups are parameterized queries
  ([warehouse_tools.py](app/agents/warehouse_tools.py)); the Investigator also
  gets a read-only FastMCP server ([graph_tools.py](app/mcp_server/graph_tools.py))
  with `find_ring_cycles`, `trace_fund_hops` and `find_shared_device_neighbors`.
  No tool exposes the generator's ground-truth labels.

The case file is boxed in by [verifier.py](app/agents/verifier.py), a deterministic
gate that fails closed. It rejects a case file that cites nothing, cites an ID that
doesn't exist (any length), cites a transaction or account unconnected to the ring,
has an Evidence Table row that differs from the warehouse, or states a ring total
or evidence sum off by more than 0.01. Pattern and recommended action come from a
structured block, not from prose. A verified case file pauses the workflow; the
paused session is stored (SQLite), so the analyst's decision can come later and
resumes the same workflow, which then writes the case file and the decision.

**Live run (11 Dec 2026, `gemini-3.8-flash`, thinking level low):** five Demo Sample
rings, one per injected fraud pattern. Every Investigator called all three MCP graph
tools, and every cited ID, evidence row and ring total checked out. On the first pass
the verifier still rejected four of five case files: the model had added up its own
evidence amounts wrong (off by 0.08 to 80,050). The Case-File agent now gets an exact
`sum_transaction_amounts` tool instead, and the rerun verified all four. The five
verified case files and their sample decisions are in `data/demo_sample/`, with the
traces of both runs in `data/demo_sample/live_run/` (about $1.47 of API usage).

## Data

All data is synthetic, produced by [generator/generate.py](generator/generate.py).
Background traffic follows realistic shapes — power-law account activity,
log-normal amounts, day/night and weekly rhythm, a UPI-like channel mix — with
five fraud topologies injected on top: smurfing fan-in, dispersal fan-out,
cyclic laundering rings, mule chains, and dormant-burst accounts. Distributions
are modeled on PaySim (Lopez-Rojas, Elmir & Axelsson, 2016); no PaySim data is
included.

Real transaction data is essentially never public, which is why this domain
standardizes on synthetic generation. Controlling the generator also means the
fraud is labelled, so the precision/recall numbers above are measured, not
estimated. None of the amounts or rates here represent real-world statistics.

**Demo Sample (subset of 1M graph)** — [data/demo_sample/](data/demo_sample/) is
a small, coherent slice of the seeded 1M run, exported by the notebook: 22
detected rings covering all five fraud topologies (plus two that match no
single topology: one 4% mules, one 43%), every transaction inside those rings,
capped traffic to their direct neighbours — 10,307 accounts and 22,142
transactions in 0.7 MB of Parquet. Rings were picked for topology coverage, so
some score below the flagging threshold. Ground-truth columns are kept for
offline evaluation only; [manifest.json](data/demo_sample/manifest.json)
records how it was built.

## Running it yourself

```bash
pip install -r requirements.txt

# 1. Generate a transaction graph (any machine, no GPU needed; 1M edges ~ 2s)
python generator/generate.py --edges 1e6 --out data/1m --seed 42

# 2. GPU pipeline + benchmark: open notebooks/01_gpu_pipeline_benchmark.ipynb
#    on Colab with a T4 runtime, set SCALE ("1m" | "10m" | "20m") and Run all,
#    one scale per session (Runtime -> Restart session in between). No GCP
#    needed: results are written to fraudgraph_outputs/ and downloaded as a zip.

# 3. GCP setup (BigQuery dataset + tables, bucket, service account)
export PROJECT_ID=<project> BUCKET=<unique-bucket-name>
bash infra/setup.sh
gcloud storage cp -r data/1m gs://$BUCKET/raw/1m
SCALE=1m bash infra/load_bq.sh

# 4. Agents, locally, over the Demo Sample (DuckDB; needs only a Gemini API key,
#    set GEMINI_API_KEY in the environment or in a gitignored .env file)
python app/agents/run_fraud_desk.py --ring-id R-bench-1m-20261211T153635-78
#    a verified case file pauses for a decision; resume it with the printed
#    --resume <session> --interrupt-id <id> --decision approve|reject|escalate

# 5. Console, locally
streamlit run app/console/streamlit_app.py
```

Deploying the console to Cloud Run is optional (the hackathon GCP resources —
GCS bucket, BigQuery dataset, and Cloud Run service — were torn down after the
event). To deploy against your own GCP project from the repo root:

```bash
gcloud run deploy fraudgraph-console --source . --region asia-south1 \
  --service-account "fraudgraph-app@${PROJECT_ID}.iam.gserviceaccount.com" \
  --set-env-vars "FRAUDGRAPH_PROJECT_ID=${PROJECT_ID},GOOGLE_CLOUD_PROJECT=${PROJECT_ID}" \
  --allow-unauthenticated --memory 1Gi
```

## Repo layout

```
generator/generate.py                     synthetic transaction-graph generator
notebooks/01_gpu_pipeline_benchmark.ipynb GPU pipeline + CPU-vs-GPU benchmark
benchmarks/                               seeded Colab T4 results (per scale, per stage)
data/demo_sample/                         Demo Sample (subset of 1M graph), Parquet
app/agents/                               ADK workflow, warehouse tools, verifier, runner
app/mcp_server/graph_tools.py             FastMCP graph-tools server (read-only, stdio)
app/storage/backend.py                    DuckDB / BigQuery storage layer
scripts/stage2_live_run.py                the spend-approved live run behind the Demo Sample case files
app/console/streamlit_app.py              analyst console (Cloud Run)
infra/                                    BigQuery DDL + one-shot setup scripts
assets/                                   architecture diagram, benchmark chart
tests/                                    offline tests (pytest, no GPU / GCP)
Dockerfile                                console container
```

## License

MIT — see [LICENSE](LICENSE).
