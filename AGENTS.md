# Project Rules: Veyra — Production Cold-to-Warm Recommendation Engine

## Identity & Scope
- **Project Name:** Veyra (`pip install veyra-recsys` / `import veyra`)
- **Purpose:** Domain-agnostic, sub-30ms production recommendation engine supporting streaming media (video, music, podcasts), e-commerce, and custom enterprise customer/catalog datasets via a universal 3-file Parquet contract.

## Architecture & Guardrails
- **Language:** Python 3.11+ with strict type hints and Pydantic v2 models.
- **Core Library (`src/veyra/`):** Cleanly packaged (`pyproject.toml`) so external developers can install and use `ContentVAE`, `TwoTower`, `LightGBMRanker`, ONNX exporters, vectorized metrics, and MMR re-ranking independently of Docker.
- **Offline ETL & Splits:** Use `polars` and `duckdb` (zero JVM/Spark dependencies for single-laptop runs). Enforce strict temporal train/val/test splits—never random splits.
- **Models & Zero-Skew Export:**
  1. **Retrieval (`ContentVAE` + `TwoTower`):** Whitened residual content-aware multinomial VAE for cold-start scoring blended with collaborative representations.
  2. **Ranking (`LightGBM`):** Scores Top-500 Qdrant ANN candidates enriched with Redis session features.
  3. **ONNX Runtime:** Export User Encoder and LightGBM Ranker to ONNX with automated parity tests verifying `< 1e-5` max absolute drift between native and ONNX outputs.
- **Serving (`src/veyra/serve/`, `veyra-serve`):** Async `FastAPI` + `Redis` (feature store & `veyra:events` Redis Stream) + `Qdrant` (vector DB). Target `< 30ms` P99 latency on CPU, with automatic fallback to pre-cached trending items in Redis on timeout or cold-start.

## Execution Policy
- Create an **Implementation Plan artifact** first.
- Run `ruff check .` and `pytest` after each milestone before moving on.
- Keep the single-laptop quickstart under 4GB RAM total.
