# Veyra — Production Cold-to-Warm Recommendation Engine

[![PyPI](https://img.shields.io/pypi/v/veyra-recsys)](https://pypi.org/project/veyra-recsys/)
[![Python](https://img.shields.io/pypi/pyversions/veyra-recsys)](https://pypi.org/project/veyra-recsys/)
[![CI](https://github.com/shashishekhar37/veyra/actions/workflows/ci.yml/badge.svg)](https://github.com/shashishekhar37/veyra/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/shashishekhar37/veyra/blob/main/LICENSE)

```bash
pip install "veyra-recsys[all]"
veyra-download --dataset synthetic-customer --output-dir data/demo   # 2,500 users, 1,200 items
veyra-train --data-dir data/demo --artifacts-dir artifacts            # about 10 s and under 1 GB RAM
veyra-serve --artifacts-dir artifacts                                 # http://127.0.0.1:8000
curl "http://127.0.0.1:8000/recommend/cust_00001?k=5"
```

No Docker needed: `veyra-serve` uses in-process Redis and Qdrant unless `VEYRA_REDIS_URL` or
`VEYRA_QDRANT_URL` is set. **macOS:** LightGBM needs the OpenMP runtime, which pip cannot
install; run `brew install libomp` once before `veyra-train`.

**Veyra** is a domain-agnostic, sub-30ms open-source recommendation engine built for streaming media (video, music, podcasts), e-commerce, and custom enterprise customer/catalog workloads.

- **Zero-JVM Offline Stack:** Powered by `polars` and `duckdb` with strict chronological train/val/test splits (never random splits).
- **Cold-to-Warm Modeling:** Combines a ZCA-whitened residual content-aware multinomial VAE (`ContentVAE`), a dual-encoder `TwoTower` retriever, and a `LightGBMRanker` sharing one unified 12-feature contract.
- **Zero-Skew ONNX Serving:** Exports the PyTorch `UserTower`, the `ContentVAE` user encoder and the `LightGBMRanker` to ONNX Runtime (PyTorch's `torch.export`-based exporter) with automated `< 1e-5` max absolute drift parity verification.
- **Sub-30ms Closed-Loop API:** Async `FastAPI` + `Redis 7.4` (sessions, metadata, trending fallback, `veyra:events` Redis Stream) + `Qdrant` (two named HNSW vectors: two-tower cosine + VAE dot product) + vectorized MMR re-ranking, deduplication, and epsilon-greedy exploration. The MovieLens 1M quickstart runs on a laptop in about 1.2 GB of RAM; larger catalogs need more (see [Benchmarks](#benchmarks)).
- **Clean Python Library with lean installs:** Import `ContentVAE`, `TwoTower`, `LightGBMRanker`, `ONNXExporter`, `RerankPipeline`, `DataContract`, and vectorized metrics independently of Docker. The serving install has no PyTorch, LightGBM or Polars (≈190 MB vs ≈1.2 GB for everything).

> **Status: alpha (0.1.x).** APIs may change between minor releases. See
> [Benchmarks](#benchmarks) for results on MovieLens, including open problems.

---

## Architecture

![How Veyra makes recommendations: your data trains three models offline; item vectors and live state are kept in Qdrant and Redis; each request finds, ranks and mixes candidates into a top-20 list; every click updates the live state without retraining](https://raw.githubusercontent.com/shashishekhar37/veyra/main/docs/diagrams/overview.svg)

### Components

Veyra has two halves that share one feature contract and one set of exported models. The
offline half (`veyra-recsys[train]`) trains on a Parquet dataset and exports ONNX models; the online
half (`veyra-recsys[serve]`) serves them without PyTorch or LightGBM installed.

![Veyra architecture: offline training exports models and data to Qdrant and Redis; online serving reads them](https://raw.githubusercontent.com/shashishekhar37/veyra/main/docs/diagrams/architecture.svg)

**Models.** `ContentVAE` learns user and item representations from interactions, with a
content branch (ZCA-whitened text embeddings) so that items with no interactions still get a
representation. The two-tower retriever combines content, VAE and item statistics into one
vector space. The LightGBM ranker re-scores retrieved candidates with 12 features shared by
training and serving (`veyra.models.features`).

Diagram sources live in [`docs/diagrams/`](https://github.com/shashishekhar37/veyra/tree/main/docs/diagrams) as Mermaid files; after editing
one, regenerate the SVGs with `python scripts/render_diagrams.py`.

### Request path

![Request path for GET /recommend: session lookup, user encoding, two parallel Qdrant queries, ranking, re-ranking, with a trending fallback](https://raw.githubusercontent.com/shashishekhar37/veyra/main/docs/diagrams/request-path.svg)

The `two_tower` vector carries cold items (it is built from content), and the `collab` vector
gives warm users high recall (it reproduces the ContentVAE score). See
[Benchmarks](#benchmarks) for why both are needed.

### Feedback loop

![Feedback loop: POST /feedback appends to a Redis stream; the stream worker updates sessions, trending scores and VAE latents](https://raw.githubusercontent.com/shashishekhar37/veyra/main/docs/diagrams/feedback-loop.svg)

---

## 3-Minute Single-Laptop Quickstart

Veyra runs end-to-end on a single laptop in **under 3 minutes** (and under 4GB RAM):

```bash
git clone https://github.com/shashishekhar37/veyra.git
cd veyra
make quickstart
```

What `make quickstart` does:
1. Creates a Python 3.12 virtualenv (using `uv` if installed, or `venv`) and installs `veyra` in editable mode.
2. Prepares the dev dataset (`movielens --scale dev` via MovieLens 1M). If the download fails because the machine is offline, it falls back to the **synthetic** `synthetic-customer` dataset and prints a warning; check `data/dev/manifest.json` → `dataset_name` to see which one you trained on.
3. Trains `ContentVAE` -> `TwoTower` -> `LightGBMRanker` and exports `user_encoder.onnx` + `ranker.onnx` after asserting `< 1e-5` parity.
4. Starts the single-laptop Docker Compose stack (`redis:7.4-alpine`, `qdrant/qdrant`, `api`) if Docker is available — or runs a live smoke verification in embedded local mode if Docker is not running.

### Supported Built-In Dataset Adapters (`src/veyra/data/adapters/`)

| Command | Dataset | Domain & Use Case | Data license |
| :--- | :--- | :--- | :--- |
| `veyra-download --dataset movielens --scale dev` | MovieLens 1M (`ml-1m`, zero auth) | Streaming video warm/cold baseline | [GroupLens terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) (research use, no redistribution) |
| `veyra-download --dataset movielens --scale production` | MovieLens 25M (`ml-25m`, out-of-core DuckDB) | Large-scale streaming benchmark | [GroupLens terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html) |
| `veyra-download --dataset amazon-video` | UCSD Amazon Reviews 2023: `Digital_Music` (dev) / `Movies_and_TV` (production) | Text-rich cold-start `ContentVAE` benchmark | [McAuley Lab](https://amazon-reviews-2023.github.io/) (research use) |
| `veyra-download --dataset retailrocket` | RetailRocket Clickstream (`view`/`addtocart`/`transaction`) | E-commerce customer funnel & sessions | [CC BY-NC-SA 4.0](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) |
| `veyra-download --dataset synthetic-customer` | Synthetic Enterprise Customer/Catalog | Instant 100% offline testing | Generated locally (Apache-2.0) |

All adapters accept `--raw-dir <path>` for pre-downloaded local dumps and enforce `DataContract.validate()` + strict chronological train/val/test splits via `TemporalSplitter`.

Veyra does **not** redistribute any third-party dataset. Each adapter downloads data directly from its publisher; you are responsible for complying with that dataset's terms.

### Common Make Targets

| Command | Description |
| :--- | :--- |
| `make install` | Create `.venv` and install `veyra` + dev tools (`ruff`, `pytest`) |
| `make download-dev` | Prepare MovieLens `dev` (`DATASET=synthetic-customer` for enterprise synthetic data) |
| `make train` | Train `ContentVAE` + `TwoTower` + `LightGBMRanker` and export verified ONNX artifacts |
| `make export-onnx` | Batch-upsert item vectors to Qdrant and metadata/sessions/trending to Redis |
| `make serve` | Launch `redis:7.4-alpine`, `qdrant/qdrant`, and `api` via `docker compose up --build -d` |
| `make serve-local` | Run FastAPI directly on `http://localhost:8000` with embedded Qdrant & local Redis (zero Docker) |
| `make test` | Run `ruff check .` and full `pytest` suite |
| `make benchmark` | Fast offline smoke benchmark on synthetic data (pipeline check only) |
| `make benchmark-movielens` | The README's MovieLens 1M benchmark: 3 training seeds, all test users, 95% CIs |

---

## Using Veyra as a Standalone Python Library

Install from [PyPI](https://pypi.org/project/veyra-recsys/) — no Docker required. The package is
named **`veyra-recsys`** because `veyra` belongs to an unrelated project; the import name is
still `import veyra`. Pick the extras you need:

| Install | What you get |
| :--- | :--- |
| `pip install veyra-recsys` | Core: metrics, MMR re-ranking, ranker feature builder, export manifest (NumPy + Pydantic only) |
| `pip install "veyra-recsys[data]"` | + 3-file Parquet contract, validation, strict temporal splits (Polars + DuckDB) |
| `pip install "veyra-recsys[train]"` | + dataset adapters, `ContentVAE` / `TwoTower` / `LightGBMRanker` training, ONNX export (PyTorch, LightGBM) |
| `pip install "veyra-recsys[serve]"` | + FastAPI service dependencies: ONNX Runtime, Qdrant and Redis clients |
| `pip install "veyra-recsys[all]"` | Everything |

To work on Veyra itself, install from a clone instead: `pip install -e ".[dev]"` (everything
plus test and lint tools).

The install adds four commands: `veyra-download` and `veyra-train` (need `[train]`),
`veyra-serve` (runs the API, needs `[serve]`) and `veyra-seed` (loads a model version into
external Qdrant and Redis, needs `[serve]`). Run any of them with `--help`. If an extra is
missing, the command prints the `pip install` line that adds it. The API lives in
`veyra.serve`, so `uvicorn veyra.serve.main:app` also works. Before 0.1.1 it was
`services.api.main:app`; that name still works from a clone.

Importing a class whose extra is missing raises an error naming the extra to install.
The example below needs `".[train]"`:

```python
from pathlib import Path
from veyra import (
    DataContract,
    TemporalSplitter,
    ContentVAE,
    ContentVAEConfig,
    ContentVAETrainer,
    TwoTower,
    TwoTowerConfig,
    LightGBMRanker,
    ONNXExporter,
    RerankPipeline,
    RerankConfig,
    evaluate_recommendations,
)
from veyra.data.download import prepare_synthetic_customer
from veyra.train import run_training_pipeline

# 1. Generate or validate any 3-file Parquet dataset
prepare_synthetic_customer(Path("data/demo"))
manifest = DataContract("data/demo").validate()

# 2. Train ContentVAE -> TwoTower -> LightGBMRanker & export verified ONNX models (< 1e-5 drift)
artifacts = run_training_pipeline("data/demo", "artifacts/demo")
print(artifacts.export_manifest.user_encoder_parity)
print(artifacts.export_manifest.ranker_parity)
```

---

## Bring Your Own Data (BYOD Enterprise Customer & Catalog Guide)

Point Veyra at any directory containing **three Parquet files** conforming to the universal contract:

### 1. `entities.parquet` (Users / Customers / Accounts)
| Column | Type | Description |
| :--- | :--- | :--- |
| `entity_id` | `string` | Unique user or customer identifier |
| `entity_type` | `string` | Domain label (e.g., `"customer"`, `"listener"`, `"account"`) |
| `segment` | `string` | Cohort or tier (e.g., `"enterprise"`, `"prosumer"`, `"new_signup"`) |
| `created_at` | `int64` | Account creation epoch timestamp (seconds) |
| `attributes_json` | `string` | JSON blob of optional domain attributes |

### 2. `items.parquet` (Catalog / Products / Content)
| Column | Type | Description |
| :--- | :--- | :--- |
| `item_id` | `string` | Unique catalog item / SKU identifier |
| `title` | `string` | Human-readable display title |
| `category` | `string` | Primary category or genre (used for MMR diversity & category affinity) |
| `tags` | `list<string>` | Descriptive tags or facets |
| `created_at` | `int64` | Catalog launch epoch timestamp (seconds) |
| `content_embedding` | `list<float32>` | Fixed-dimension dense content vector (e.g., text/image/SKU embedding, no NaNs) |
| `popularity_score` | `float32` | Prior popularity signal in `[0, 1]` (`0.0` for brand-new cold items). **Compute it only from data available before your training cutoff**: counting later interactions leaks future popularity into the models. Built-in adapters recompute it from the training split automatically |
| `metadata_json` | `string` | JSON blob of domain metadata (price, duration, brand, etc.) |

### 3. `events.parquet` (Timestamped Interactions)
| Column | Type | Description |
| :--- | :--- | :--- |
| `entity_id` | `string` | Must exist in `entities.parquet` |
| `item_id` | `string` | Must exist in `items.parquet` |
| `event_type` | `string` | Interaction type (`"view"`, `"click"`, `"play"`, `"purchase"`, `"rating"`, etc.) |
| `event_value` | `float32` | Strictly positive interaction strength (`> 0`) |
| `timestamp` | `int64` | Event epoch timestamp (seconds) |
| `session_id` | `string` | Session grouping identifier |

### Validate, Split, Train, and Serve Your Own Data

```python
from veyra import DataContract, TemporalSplitter
from veyra.train import run_training_pipeline

# Validate schema, uniform embedding dimensions, finiteness, and DuckDB foreign keys
manifest = DataContract("data/my_company").validate(dataset_name="my_company")

# Strict chronological train / val / test split (zero temporal leakage)
TemporalSplitter().split_and_save("data/my_company", manifest)

# Train + export verified ONNX models and sync to Qdrant + Redis
run_training_pipeline(
    "data/my_company",
    "artifacts/my_company",
    qdrant_url="http://localhost:6333",
    redis_url="redis://localhost:6379/0",
)
```

For MovieLens 25M (162k users, 62k movies, 20.5M events). Conversion peaks at 5.6 GB of RAM;
the full benchmark (training, two extra baseline models and evaluation) took 30 minutes and
peaked at 10 GB on an Apple M5 Pro, so plan for a 16 GB machine:

```bash
veyra-download --dataset movielens --scale production --output-dir data/ml25m
```

---

## Serving API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Status summary (models loaded, Redis connection, stream worker, catalog size); always HTTP 200 |
| `/livez` | `GET` | Liveness probe: the process is up. Never checks Redis or Qdrant |
| `/readyz` | `GET` | Readiness probe: HTTP 503 until models are loaded, Redis answers and the Qdrant collection is fully seeded |
| `/metrics` | `GET` | Request totals, fallback counts, worker events processed, live P50/P95/P99 latencies |
| `/metrics/prometheus` | `GET` | The same counters and latencies in Prometheus text format |
| `/recommend/{entity_id}` | `GET` | Personalized Top-K (`?k=20&candidates=500&rank_top=50&diversity=0.7&explore_eps=0.05&category=`). `category` is applied inside the Qdrant search |
| `/feedback` | `POST` | Logs real-time interaction to `veyra:events` Redis Stream (`event_value` in `(0, 100]`); background worker updates live session windows. Unknown `item_id`s are recorded in the session but never enter trending |
| `/datasets` | `GET` | Lists trained artifact bundles discovered next to `VEYRA_ARTIFACTS_DIR` |
| `/datasets/switch` | `POST` | Hot-swaps the active bundle and re-seeds Qdrant/Redis. Requires header `X-Veyra-Admin-Token` matching `VEYRA_ADMIN_TOKEN`; without a token it works only in local mode (`VEYRA_USE_LOCAL_STORES=true`) |

**Live updates from `/feedback`.** The stream worker updates each user's session embedding, dedup window and category counts. Users with no training history also get their `ContentVAE` collaborative latent recomputed from their live interactions (via `vae_encoder.onnx`), so new users warm up on both the content and collaborative signals. Users with a training history keep their offline latent until the next retrain, so the ranker never sees a latent built differently from the one it was trained on.

**Trending fades.** Every `VEYRA_TRENDING_DECAY_INTERVAL_S` (default 60 s), one process multiplies all trending scores by `0.5 ** (elapsed / VEYRA_TRENDING_HALF_LIFE_S)` (default half-life 6 h), drops scores below `0.001` and keeps the top `VEYRA_TRENDING_MAX_ITEMS` (default 10,000). A Redis lock keeps multiple API workers from decaying twice. Set `VEYRA_TRENDING_HALF_LIFE_S=0` to turn decay off.

> **Security:** with no settings the API is open, for local development. Set `VEYRA_API_KEY` to
> require an `X-API-Key` header on `/recommend`, `/feedback`, `/datasets` and `/metrics`
> (probes stay open), and `VEYRA_FEEDBACK_RATE_LIMIT_PER_MINUTE` to cap feedback per user across
> replicas (HTTP 429 above it). The browser dashboard at `/` does not send a key, so it only works
> without one. Keep Redis and Qdrant private. See [SECURITY.md](https://github.com/shashishekhar37/veyra/blob/main/SECURITY.md).

```bash
# Fetch Top-20 recommendations
curl "http://localhost:8000/recommend/cust_00001?k=20&diversity=0.7"

# Log live closed-loop feedback (updates Redis session window & dedup window asynchronously)
curl -X POST "http://localhost:8000/feedback" \
  -H "Content-Type: application/json" \
  -d '{"entity_id": "cust_00001", "item_id": "sku_00042", "event_type": "purchase", "event_value": 5.0}'
```

---

## Deploying on Kubernetes

A Helm chart in [`deploy/helm/veyra`](https://github.com/shashishekhar37/veyra/tree/main/deploy/helm/veyra) runs the API as an
autoscaled Deployment against your Redis and Qdrant, with a seed Job per model version,
`/livez` and `/readyz` probes, Prometheus metrics and zero-downtime model upgrades. See the
[Kubernetes guide](https://github.com/shashishekhar37/veyra/blob/main/docs/deploy/kubernetes.md) and, for several clusters, the
[multi-cluster guide](https://github.com/shashishekhar37/veyra/blob/main/docs/deploy/multi-cluster.md).

## Benchmarks

**MovieLens 1M**, reproduced with `make benchmark-movielens` (raw results in
[`benchmarks/results/`](https://github.com/shashishekhar37/veyra/tree/main/benchmarks/results)). Ratings ≥ 3 are treated as positive interactions
(836,478 events, 6,039 users, 3,883 movies), split strictly by time 80/10/10. Every test user is
evaluated. Numbers are the mean ± standard deviation over three training seeds (42, 43, 44),
plus a bootstrapped 95% confidence interval over users for seed 42. Bold marks the best mean.
Hardware: Apple M5 Pro laptop CPU; the full run (train + export + evaluation) takes about 20 s
and peaks at 1.2 GB of RAM.

**Baselines:** *Popularity* ranks by training-interaction count. *Content-KNN* uses cosine
similarity between an item's content embedding (TF-IDF + SVD of title and genres) and the mean
embedding of the user's training items. *Mult-VAE* and *ContentVAE* are Veyra's own VAE without
and with the content branch, scored directly. *Two-Tower (ANN only)* is Veyra's retrieval stage
on its own, before the LightGBM ranker. *Veyra* is the full serving path: candidates from both
retrieval vectors, ranked by the exported LightGBM model. The *cold weight* rows differ only in
how items with no training interactions are ordered among the places the ranker gives them
(see [Ordering cold items](#ordering-cold-items-veyra_cold_collab_weight)); **0.5 is the
default**. Warm results are the same for every cold weight.

### Warm-start: next items for users with history (1210 users)

| Model | NDCG@10 | NDCG@20 | NDCG@20 95% CI (seed 42) | Recall@20 | MRR@20 | Coverage@20 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.211 | 0.201 | 0.189–0.213 | 0.068 | 0.359 | 0.045 |
| Content-KNN | 0.034 | 0.032 | 0.029–0.036 | 0.010 | 0.089 | **0.452** |
| Mult-VAE | 0.226 ± 0.002 | 0.215 ± 0.002 | 0.201–0.225 | 0.080 ± 0.001 | 0.387 ± 0.002 | 0.047 ± 0.001 |
| ContentVAE | 0.224 ± 0.003 | 0.215 ± 0.004 | 0.205–0.228 | 0.080 ± 0.003 | 0.384 ± 0.011 | 0.060 ± 0.009 |
| Two-Tower (ANN only) | 0.037 ± 0.013 | 0.035 ± 0.013 | 0.033–0.043 | 0.014 ± 0.005 | 0.083 ± 0.022 | 0.139 ± 0.021 |
| Veyra (any cold weight) | **0.247 ± 0.006** | **0.239 ± 0.004** | 0.233–0.257 | **0.106 ± 0.004** | **0.433 ± 0.006** | 0.069 ± 0.002 |

### Cold-start items: ranking movies with zero training interactions (79 users, 46 movies)

| Model | NDCG@10 | NDCG@20 | NDCG@20 95% CI (seed 42) | Recall@20 | MRR@20 | Coverage@20 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.071 | 0.101 | 0.060–0.148 | 0.231 | 0.072 | 0.435 |
| Content-KNN | 0.173 | 0.215 | 0.157–0.275 | 0.449 | 0.167 | **1.000** |
| Mult-VAE | 0.122 ± 0.075 | 0.157 ± 0.071 | 0.118–0.195 | 0.344 ± 0.103 | 0.121 ± 0.089 | 0.486 ± 0.013 |
| ContentVAE | 0.164 ± 0.011 | 0.252 ± 0.030 | 0.228–0.318 | 0.665 ± 0.079 | 0.154 ± 0.018 | 0.717 ± 0.078 |
| Two-Tower (ANN only) | 0.255 ± 0.042 | 0.316 ± 0.033 | 0.301–0.409 | **0.728 ± 0.025** | 0.207 ± 0.039 | 0.920 ± 0.050 |
| Veyra, cold weight 0 (ranker order) | **0.275 ± 0.013** | **0.328 ± 0.013** | 0.274–0.383 | 0.720 ± 0.019 | **0.226 ± 0.013** | 0.891 ± 0.081 |
| Veyra, cold weight 0.5 (default) | 0.234 ± 0.011 | 0.292 ± 0.010 | 0.248–0.337 | 0.693 ± 0.043 | 0.191 ± 0.013 | 0.775 ± 0.054 |
| Veyra, cold weight 1 (ContentVAE order) | 0.177 ± 0.008 | 0.256 ± 0.020 | 0.231–0.323 | 0.661 ± 0.065 | 0.161 ± 0.011 | 0.717 ± 0.064 |

Popularity cannot order items that have no training interactions, so its cold-start row is an
arbitrary fixed order. **A random order scores Recall@20 ≈ 0.43** on this slice (20 of 46 items).

### What these results say

- **Warm users: Veyra is best on every accuracy metric.** NDCG@20 0.239 vs 0.215 for the VAE
  baselines, with non-overlapping confidence intervals; Recall@20 and MRR@20 are best as well.
  Catalog coverage (0.069) is above the VAE baselines (0.047–0.060) but below Content-KNN.
- **Cold items: on this small catalog the ranker's own order is best.** With cold weight 0,
  NDCG@20 is 0.328, ahead of its own retrieval stage (0.316), ContentVAE (0.252) and Content-KNN
  (0.215). The default weight 0.5 gives 0.292, a cost of 0.036 that buys a large gain on
  MovieLens 25M (below).
  Compared per user against retrieval alone, pooled over the three seeds, the ranker adds
  +0.010 NDCG@20 (95% CI −0.032 to +0.057; 37 users better, 40 worse). It no longer *hurts* cold
  items, but this slice is too small to show that it helps.
- **Cold-start conclusions rest on 46 movies and 79 users.** The confidence intervals
  are wide; treat differences smaller than the intervals as noise. MovieLens 25M below has
  18,765 cold movies.

### MovieLens 25M (one seed, 5,000 sampled test users)

Same protocol on 20.5M events (162,494 users, 62,423 movies, 18,765 cold test movies), seed 42.
A random sample of 5,000 test users is evaluated, because scoring every user against the full
catalog does not fit in laptop memory; confidence intervals are over those users.

| Model | Warm NDCG@20 (95% CI) | Warm Recall@20 | Warm MRR@20 | Cold NDCG@20 (95% CI) | Cold Recall@20 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.275 (0.268–0.282) | 0.074 | 0.513 | 0.001 | 0.001 |
| Content-KNN | 0.020 | 0.014 | 0.042 | 0.043 | 0.044 |
| Mult-VAE | 0.291 (0.284–0.299) | 0.083 | 0.520 | 0.001 | 0.000 |
| ContentVAE | 0.297 (0.290–0.305) | 0.086 | 0.517 | **0.181 (0.175–0.186)** | **0.225** |
| Two-Tower (ANN only) | 0.173 | 0.048 | 0.315 | 0.021 | 0.020 |
| Veyra, cold weight 0 (ranker order) | **0.347 (0.339–0.355)** | **0.103** | **0.557** | 0.040 (0.037–0.043) | 0.041 |
| Veyra, cold weight 0.5 (default) | **0.347 (0.339–0.355)** | **0.103** | **0.557** | 0.168 (0.163–0.172) | 0.224 |
| Veyra, cold weight 1 (ContentVAE order) | **0.347 (0.339–0.355)** | **0.103** | **0.557** | 0.165 (0.160–0.170) | 0.222 |

- **Warm users: Veyra's lead grows at scale.** NDCG@20 0.347 vs 0.297 for ContentVAE (+17%),
  with clearly separated confidence intervals. The ranker adds +0.174 NDCG@20 over its retrieval
  input (95% CI +0.168 to +0.179; 3,625 users better, 501 worse).
- **Cold items: the default closes most of the gap to ContentVAE, but not all of it.** Ranking
  18,765 cold movies, Veyra with the default cold weight scores 0.168 against 0.181 for
  ContentVAE alone, up from 0.040 with the ranker's own order. Two fixes got here:
  1. Cold-item retrieval uses both vectors, as serving does. The two-tower cold vectors alone
     find 13% of a user's cold test movies in their top 500, the ContentVAE (`collab`) vector
     61% (cold NDCG@20 0.017 → 0.040).
  2. The ranker orders cold candidates poorly at this scale (it beats two-tower retrieval alone
     by only +0.019 NDCG@20; 644 users better, 786 worse), so the default blends in the
     ContentVAE order (0.040 → 0.168).
- Peak memory 11 GB, about 30 minutes end to end on a laptop; ONNX parity within 6e-7; engine
  P99 latency 16 ms with in-process Qdrant (no HNSW index in local mode).

### Ordering cold items (`VEYRA_COLD_COLLAB_WEIGHT`)

Items with no training interactions ("cold") are where the two datasets disagree:

| Cold NDCG@20 | MovieLens 1M (3 seeds) | MovieLens 25M |
| :--- | ---: | ---: |
| Cold weight 0: the ranker's order | **0.328** | 0.040 |
| Cold weight 0.5 (default): blend of both orders | 0.292 | **0.168** |
| Cold weight 1: ContentVAE's order | 0.256 | 0.165 |
| ContentVAE alone, for reference | 0.252 | 0.181 |

The ranker always decides *where* cold items go in a list (how many, and between which warm
items); the weight decides *which* cold item fills each of those places, by blending the
ranker's ranking of the cold items with ContentVAE's. Warm items are never moved, so warm
results do not change. The same function (`veyra.models.blend_cold_item_order`) runs in the API
and in the benchmark.

The default, 0.5, is a compromise: it gives up 0.036 on MovieLens 1M, whose cold slice is small
(79 users, 46 movies; confidence intervals about ±0.05), to gain 0.128 on MovieLens 25M (4,344
users, 18,765 movies). **For your own catalog, run the benchmark and pick the weight that wins
on your cold slice.**

### How the warm-start gap was closed

Earlier, Veyra trailed the plain VAE on warm users (NDCG@20 0.197 vs 0.215). The ranker was not
the problem: the retrieval stage was. Only 21% of a warm user's test items were in the two-tower
top 500, against 64% for the VAE's own scores, so the ranker never saw most of the right items.

Serving now retrieves from **two Qdrant named vectors** and merges the results:

- `two_tower` (cosine): the two-tower item vectors, as before; strong on cold items.
- `collab` (dot product): `[vae_item_emb, vae_item_bias]`, queried with `[user_vae_latent, 1]`,
  which reproduces the ContentVAE score exactly; strong on warm users.

The top 500 from each (`?collab_candidates=`, default 500; 0 turns it off) are merged, seen items
are removed, and the LightGBM ranker orders the union. Ranker training lists are built the same
way. Warm NDCG@20 went from 0.197 to 0.235. Cold-item NDCG@20 moved from 0.284 to 0.259; per seed
it went down on two seeds and up on one, a change smaller than the seed-to-seed spread (± 0.044),
so it is treated as noise. ANN time per request rose from about 3 ms to 4 ms (two queries).

### How the ranker stopped hurting cold items

After the warm-start fix the ranker scored cold items *below* its own input (NDCG@20 0.259 vs
0.316 for retrieval alone). Scoring the 46 cold movies by each ranker feature on its own showed
why: the VAE score was the strongest feature in the ranker's simulated-cold training lists but
the weakest on real cold movies. Those simulated lists hid the history of long-established
movies, whose content still predicts their popularity; genuinely new movies don't behave that
way. Two changes, in `veyra.train` and `veyra.models.ranker`:

1. **Simulate cold items with the newest items.** All-cold training lists now draw from the 10%
   most recently introduced items (`ranker_cold_pool_fraction`, default 0.1, chosen from
   training-data diagnostics before looking at test results).
2. **Monotone constraints.** The ranker score can no longer decrease as an item gets more
   similar to the user: retrieval score and rank, content similarity, VAE score and genre match
   (`RankerConfig.monotone_increasing`). The ranker can still weigh these signals against each
   other and against popularity, freshness and session features, but it can't invert them when
   it has few examples, which is exactly the cold-item situation.

Ablation, mean ± std over three seeds:

| Ranker training | Warm NDCG@20 | Warm MRR@20 | Cold NDCG@20 | Cold Recall@20 |
| :--- | ---: | ---: | ---: | ---: |
| Before | 0.235 ± 0.004 | 0.425 ± 0.003 | 0.259 ± 0.044 | 0.650 ± 0.059 |
| Newest-item pool only | 0.232 ± 0.007 | 0.426 ± 0.007 | 0.285 ± 0.034 | 0.702 ± 0.072 |
| Monotone constraints only | 0.239 ± 0.007 | 0.434 ± 0.009 | 0.315 ± 0.047 | 0.715 ± 0.050 |
| Both (default) | 0.238 ± 0.006 | 0.433 ± 0.007 | 0.327 ± 0.018 | 0.716 ± 0.030 |

The monotone constraints do most of the work; the newest-item pool mainly makes cold results
steadier across seeds. Every benchmark run also prints the paired ranker-vs-retrieval
difference with its confidence interval (`paired_ranker_vs_retrieval_ndcg_at_20` in the JSON).

### How the ranker was first fixed for cold items

An earlier version of the ranker ranked cold items *worse than random* (cold NDCG@20 0.075). Two
causes, both fixed in `veyra.train._build_ranker_dataset`:

1. **Training lists didn't look like serving.** Negatives were sampled from the top of the
   retrieval list while positives were added wherever retrieval ranked them, so a high retrieval
   score came to mean "probably a negative". The ranker learned to *invert* the retrieval order
   (Spearman −0.75 with the retrieval score on cold items). Each training list is now exactly what
   serving hands the ranker: the user's top-500 retrieved items, minus items already seen.
2. **The ranker never saw a cold item.** Only 0.02% of validation interactions involve one. Some
   training lists now show items with their cold-start representation (content-only embedding,
   popularity 0): an all-cold list for half of the users, and 10% of items in the other lists.

Ablation before the warm-start fix, mean ± std over the three seeds (rates were set before measuring, not tuned on the
test set):

| Ranker training data | Warm NDCG@20 | Warm MRR@20 | Cold NDCG@20 | Cold Recall@20 |
| :--- | ---: | ---: | ---: | ---: |
| Before (sampled negatives) | 0.190 ± 0.002 | 0.401 ± 0.006 | 0.075 ± 0.004 | 0.186 ± 0.024 |
| Serving-matched lists | 0.194 ± 0.008 | 0.397 ± 0.014 | 0.261 ± 0.046 | 0.610 ± 0.071 |
| + simulated cold items | 0.197 ± 0.006 | 0.408 ± 0.006 | 0.284 ± 0.027 | 0.683 ± 0.070 |

Earlier versions of this README reported results on synthetic data only. Results from versions
before the popularity leakage fix in [CHANGELOG.md](https://github.com/shashishekhar37/veyra/blob/main/CHANGELOG.md) overstate quality.

### ONNX numerical parity (`< 1e-5` required, worst of three seeds)

| Exported model | Max absolute drift | Status |
| :--- | ---: | :---: |
| `user_encoder.onnx` (PyTorch `UserTower` vs ONNX Runtime) | `1.34e-07` | PASS |
| `vae_encoder.onnx` (PyTorch `ContentVAE` encoder vs ONNX Runtime) | `2.98e-07` | PASS |
| `ranker.onnx` (native `LightGBMRanker` vs ONNX Runtime) | `7.15e-07` | PASS |

### Online CPU serving latency (2 × Top-500 ANN → Top-50 LightGBM ONNX → Top-20 MMR, MovieLens 1M)

| Percentile | Engine pipeline (ms) | Full HTTP ASGI (ms) | Target |
| :--- | ---: | ---: | :---: |
| P50 | 5.82 | 6.17 | `< 30 ms` |
| P95 | 6.35 | 6.80 | `< 30 ms` |
| P99 | 7.75 | 8.32 | `< 30 ms` |

Mean of three runs, 300 timed requests each. **Measured with in-process stores** (FakeRedis and
in-memory Qdrant), so it excludes network round-trips to real Redis and Qdrant; expect higher
numbers on the Docker stack. Docker-based latency numbers are a welcome contribution.

`make benchmark` still runs a fast synthetic-data smoke test. Its numbers only show that the
pipeline works end to end: the synthetic generator builds user preferences from the same
clusters as item content, so content-based models look unrealistically good there.

---

## Citing Veyra

If you use Veyra in research, please cite it. GitHub's **"Cite this repository"** button (from
[`CITATION.cff`](https://github.com/shashishekhar37/veyra/blob/main/CITATION.cff)) gives APA and BibTeX:

```bibtex
@software{ramagundam_veyra,
  author  = {Ramagundam, Shashishekhar and Karne, Niharika},
  title   = {Veyra: a cold-to-warm recommendation engine},
  version = {0.1.1},
  license = {Apache-2.0},
  url     = {https://github.com/shashishekhar37/veyra}
}
```

## References

Veyra builds on published methods. What is specific to Veyra is how they are combined for cold
start and serving: ContentVAE's whitened content residual with a learned gate, the two-vector
retrieval union, ranker training lists that mirror serving (with simulated cold items drawn
from the newest items), cold-item ordering, and the ONNX parity checks.

**ContentVAE**
- D. Liang, R. G. Krishnan, M. D. Hoffman, T. Jebara. *Variational Autoencoders for
  Collaborative Filtering.* WWW 2018. The multinomial VAE (Mult-VAE) ContentVAE extends.
- M. Volkovs, G. Yu, T. Poutanen. *DropoutNet: Addressing Cold Start in Recommender Systems.*
  NeurIPS 2017. Dropping collaborative input in training so content alone must predict it
  (ContentVAE's `cold_item_dropout`).
- X. Li, J. She. *Collaborative Variational Autoencoder for Recommender Systems.* KDD 2017.
  Combining item content with a VAE for recommendation.
- A. Kessy, A. Lewin, K. Strimmer. *Optimal Whitening and Decorrelation.* The American
  Statistician 72(4), 2018. ZCA whitening of content embeddings.

**Retrieval (two-tower)**
- P. Covington, J. Adams, E. Sargin. *Deep Neural Networks for YouTube Recommendations.*
  RecSys 2016. Candidate generation followed by ranking.
- X. Yi, J. Yang, L. Hong, D. Z. Cheng, L. Heldt, A. Kumthekar, Z. Zhao, L. Wei, E. Chi.
  *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys 2019.
  Two-tower retrieval trained with in-batch negatives.
- A. van den Oord, Y. Li, O. Vinyals. *Representation Learning with Contrastive Predictive
  Coding.* arXiv:1807.03748, 2018. The InfoNCE loss.
- Y. A. Malkov, D. A. Yashunin. *Efficient and Robust Approximate Nearest Neighbor Search Using
  Hierarchical Navigable Small World Graphs.* IEEE TPAMI 42(4), 2020. HNSW, used by Qdrant.

**Ranking and re-ranking**
- C. J. C. Burges. *From RankNet to LambdaRank to LambdaMART: An Overview.* Microsoft Research
  Technical Report MSR-TR-2010-82, 2010.
- G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, T.-Y. Liu. *LightGBM: A Highly
  Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
- J. Carbonell, J. Goldstein. *The Use of MMR, Diversity-Based Reranking for Reordering
  Documents and Producing Summaries.* SIGIR 1998.

**Evaluation and data**
- K. Järvelin, J. Kekäläinen. *Cumulated Gain-Based Evaluation of IR Techniques.* ACM TOIS
  20(4), 2002. NDCG.
- F. M. Harper, J. A. Konstan. *The MovieLens Datasets: History and Context.* ACM Transactions
  on Interactive Intelligent Systems 5(4), 2015. The MovieLens 1M and 25M datasets.

## Contributing

Bug reports, dataset adapters and benchmark results on real data are welcome. See
[CONTRIBUTING.md](https://github.com/shashishekhar37/veyra/blob/main/CONTRIBUTING.md) to get started and [CODE_OF_CONDUCT.md](https://github.com/shashishekhar37/veyra/blob/main/CODE_OF_CONDUCT.md)
for community guidelines. Report vulnerabilities privately as described in [SECURITY.md](https://github.com/shashishekhar37/veyra/blob/main/SECURITY.md).

## License

Veyra is licensed under the [Apache License 2.0](https://github.com/shashishekhar37/veyra/blob/main/LICENSE). Third-party datasets fetched by the
adapters are governed by their own licenses (see the table above and [NOTICE](https://github.com/shashishekhar37/veyra/blob/main/NOTICE)).
