# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-04

Makes the PyPI package work on its own: `pip install "veyra-recsys[all]"` can now download,
train and serve without cloning the repository.

### Added
- `veyra-serve`: runs the recommendation API from an installed package. It listens on
  127.0.0.1:8000 by default and uses in-process Redis and Qdrant unless `VEYRA_REDIS_URL` or
  `VEYRA_QDRANT_URL` is set (`--local-stores` / `--external-stores` override this).
- `veyra-seed`: seeds external Qdrant and Redis for a model version (was
  `python -m services.api.seed`).
- CI installs the built wheel into a clean environment and runs download, train and serve end to
  end, and checks the friendly errors of a serve-only install. Releases wait for it.

### Changed
- The API moved from `services/api` (not in the wheel) to `veyra.serve`. Use
  `uvicorn veyra.serve.main:app`; `services.api.main:app` and `python -m services.api.seed`
  remain as aliases in the repository.
- A command whose optional dependencies are missing prints the `pip install` line that adds
  them instead of a traceback. On macOS, when LightGBM cannot load OpenMP it says to run
  `brew install libomp`.

### Fixed
- `veyra-download` and `veyra-train` exited with status 1 and printed their result object after
  succeeding.

## [0.1.0] - 2026-12-04

First public release.

### Added
- `VEYRA_COLD_COLLAB_WEIGHT` (default 0.5) and `veyra.models.blend_cold_item_order`: cold items
  keep the places the ranker gives them, but which cold item fills each place blends the
  ranker's order with ContentVAE's. On MovieLens 25M cold NDCG@20 rises from 0.040 to 0.168
  (ContentVAE alone: 0.181); on MovieLens 1M it falls from 0.328 to 0.292. Warm results are
  unchanged. The benchmark reports weights 0, 0.5 and 1.
- Optional API key: with `VEYRA_API_KEY` set, `/recommend`, `/feedback`, `/datasets` and
  `/metrics` require it in the `X-API-Key` header; probes and `/metrics/prometheus` stay open.
  Helm: `apiKey.existingSecret`.
- Per-user rate limit on `POST /feedback` (`VEYRA_FEEDBACK_RATE_LIMIT_PER_MINUTE`, HTTP 429),
  counted in Redis so it holds across replicas. Off by default; the Helm chart sets 120.
- **Kubernetes support for a single cluster.** Helm chart in `deploy/helm/veyra` (Deployment,
  Service, HorizontalPodAutoscaler, PodDisruptionBudget, ServiceAccount, seed Job run as a
  Helm hook on install, upgrade and rollback; artifacts from the image, a volume or an init
  container). Guides in `docs/deploy/kubernetes.md` and `docs/deploy/multi-cluster.md`. CI
  renders and schema-checks the chart and builds the Docker image.
- `GET /livez` and `GET /readyz` probes; `/readyz` returns 503 until models are loaded, Redis
  answers and the Qdrant collection is fully seeded. `GET /metrics/prometheus`.
- `python -m services.api.seed` seeds external stores from artifacts (`--force`,
  `--prune-keep`). Seeding is guarded by a Redis lock, so replicas starting together seed once.
- `VEYRA_QDRANT_COLLECTION_VERSIONED`: one Qdrant collection per model version (named after
  the new `veyra.export.artifacts_fingerprint`), for zero-downtime rolling upgrades.
- `VEYRA_SEED_STORES_ON_STARTUP`, `VEYRA_WORKER_CONSUMER_NAME`, `VEYRA_WORKER_CLAIM_IDLE_MS`.
- MovieLens 25M benchmark result (one seed, 5,000 sampled users) in the README.
- Optional extras: `veyra[data]`, `veyra[train]`, `veyra[serve]`, `veyra[all]`. The core install
  needs only NumPy and Pydantic; the Docker image installs `veyra[serve]` (no PyTorch, LightGBM
  or Polars). Package imports are lazy and name the missing extra when one is needed.
- `ContentVAEUserEncoder` and `ONNXExporter.export_vae_encoder`; training now writes
  `vae_encoder.onnx` with a `< 1e-5` parity check.
- Users without training history get their collaborative (VAE) latent recomputed from live
  feedback by the stream worker.
- Trending scores decay with a configurable half-life (`VEYRA_TRENDING_HALF_LIFE_S`, default 6 h),
  are pruned below 0.001 and capped at `VEYRA_TRENDING_MAX_ITEMS`.
- MovieLens 1M benchmark (`make benchmark-movielens`) with Content-KNN and two-tower-only
  baselines, all test users, bootstrapped 95% confidence intervals and three training seeds.
- CI job checking that the API imports with only `veyra[serve]` installed.
- `LICENSE` (Apache-2.0), `NOTICE`, contributor, security and conduct guides, CI workflow.
- `py.typed` marker so type checkers use Veyra's inline type hints.
- `VEYRA_ADMIN_TOKEN` setting protecting `POST /datasets/switch`.

### Fixed
- Cold-item retrieval in the benchmark now unions the two-tower and ContentVAE `collab` top-500
  lists, as serving does, and the ranker's all-cold training groups include collab candidates.
  On MovieLens 25M cold NDCG@20 rose from 0.017 to 0.040 (ContentVAE alone: 0.181).
- **Stream workers on several replicas shared one consumer name** (`worker-1`), and events a
  crashed process had read but not acknowledged were never processed. Each process now uses
  `<hostname>-<pid>`, stale pending events are claimed by live workers (`XAUTOCLAIM`), events
  that fail go to `veyra:events:dead` instead of being retried forever, and consumers of
  departed pods are removed.
- README claimed the whole stack runs in under 4 GB; that holds for MovieLens 1M (1.2 GB) but
  not 25M (10 GB peak for the benchmark). The README now states measured figures.
- **Ranker scored cold items below its own retrieval input** (MovieLens 1M cold NDCG@20 0.259
  vs 0.316). The ranker is now monotone in its user-similarity features
  (`RankerConfig.monotone_increasing`) and its all-cold training lists use the newest 10% of
  items (`run_training_pipeline(ranker_cold_pool_fraction=0.1)`). Cold NDCG@20: 0.259 → 0.327;
  warm NDCG@20: 0.235 → 0.238. The benchmark now reports a paired ranker-vs-retrieval CI.
- **Warm users scored below the plain VAE** (MovieLens 1M NDCG@20 0.197 vs 0.215) because the
  two-tower retrieval stage found only 21% of their test items. Retrieval now also queries a
  `collab` vector that reproduces the ContentVAE score and merges both top-500 lists; ranker
  training lists match. Warm NDCG@20: 0.197 → 0.235. New `GET /recommend` parameter
  `collab_candidates` (default 500, 0 disables) and setting `VEYRA_DEFAULT_COLLAB_CANDIDATES`.
- `?category=` filter is now applied inside the Qdrant query and falls back to
  trending items in that category instead of returning an empty list.
- `POST /feedback` caps `event_value` and no longer adds unknown item IDs to the
  trending set.
- Switching datasets against external Qdrant/Redis now re-seeds the stores.
- Fallback responses now log the underlying exception.
- Offline fallback to synthetic data happens only on network errors, with a prominent warning.
- Trending fallback with `?category=` no longer returns items from other categories.
- **Data leakage in all built-in adapters:** `popularity_score` was computed from every event,
  including the validation and test periods, so item features carried future popularity (cold
  test items looked popular in advance). Adapters now recompute it from the training split.
  Results produced with earlier versions overstate quality, especially for cold items.
- **Ranker mis-ordered cold items (worse than random).** Ranker training lists sampled
  negatives from the top of the retrieval list but added positives wherever retrieval placed
  them, so the ranker learned to invert the retrieval order. Training lists now mirror serving
  (top-500 retrieved items minus seen items), and some items are shown with their cold-start
  representation. MovieLens 1M cold NDCG@20: 0.075 → 0.284; warm NDCG@20: 0.190 → 0.197.
  New `run_training_pipeline` options: `ranker_cold_group_rate`, `ranker_cold_item_rate`.
- LightGBM → ONNX parity could fail (observed drift 3.9e-3) when a float64 split threshold
  rounded up in float32. Thresholds are now snapped down to float32 after training, which
  leaves native predictions unchanged for float32 inputs and makes the conversion exact.
- `amazon-video` adapter labels now say what it downloads (`Digital_Music` / `Movies_and_TV`).
- Declared `certifi` as a direct dependency (it was only installed transitively).

### Changed
- The PyPI distribution is named **`veyra-recsys`** (`veyra` is taken by an unrelated project).
  The import name stays `veyra`. Releases are automated: the Release workflow runs CI,
  publishes to PyPI through Trusted Publishing, then tags and creates a GitHub Release.
- `docker-compose.yml` is now labelled a development stack: ports are published on
  `127.0.0.1` only, and Redis uses `noeviction` (as the Kubernetes guide recommends), so a full
  Redis returns errors instead of silently deleting sessions and events.
- Docker image runs as numeric user 10001 (Kubernetes `runAsNonRoot`) and gives in-flight
  requests 20 s to finish on shutdown.
- **Breaking (Qdrant schema):** item points now carry two named vectors, `two_tower` (cosine)
  and `collab` (dot product), and catalog payloads include `vae_item_bias`. Re-run training /
  `make export-onnx` and re-sync the stores; collections created by earlier versions will not
  be queried correctly.
- ONNX export uses PyTorch's `torch.export`-based exporter (`dynamo=True`, opset 18) instead of
  the deprecated TorchScript exporter. Requires `onnxscript` (included in `veyra[train]`).
- `veyra.export.manifest` holds `ExportManifest`, `ParityReport` and the store key constants;
  `veyra.export.onnx_exporter` re-exports them for compatibility.
- Classifier set to `Development Status :: 3 - Alpha`.
- README benchmark section now states its data and measurement caveats.

## [0.1.0]

- Initial release.
