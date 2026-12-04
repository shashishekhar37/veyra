.PHONY: install download-dev train export-onnx test lint serve serve-local quickstart benchmark benchmark-movielens clean

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
UVICORN := .venv/bin/uvicorn

DATASET ?= movielens
SCALE ?= dev
DATA_DIR ?= data/dev
ARTIFACTS_DIR ?= artifacts
REDIS_URL ?= redis://localhost:6379/0
QDRANT_URL ?= http://localhost:6333

install:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --python 3.12 .venv; \
		uv pip install --python .venv/bin/python -e ".[dev]"; \
	else \
		python3 -m venv .venv; \
		.venv/bin/pip install --upgrade pip && .venv/bin/pip install -e ".[dev]"; \
	fi
	@if [ "$$(uname -s)" = "Darwin" ] && [ -f .venv/lib/python3.12/site-packages/lightgbm/lib/lib_lightgbm.dylib ]; then \
		install_name_tool -add_rpath @loader_path/../../sklearn/.dylibs .venv/lib/python3.12/site-packages/lightgbm/lib/lib_lightgbm.dylib 2>/dev/null || true; \
	fi

download-dev:
	$(PYTHON) -m veyra.data.download --dataset $(DATASET) --scale $(SCALE) --output-dir $(DATA_DIR) --allow-offline-fallback

train:
	$(PYTHON) -m veyra.train --data-dir $(DATA_DIR) --artifacts-dir $(ARTIFACTS_DIR)

export-onnx:
	@if [ -f $(ARTIFACTS_DIR)/export_manifest.json ]; then \
		$(PYTHON) -m veyra.train --artifacts-dir $(ARTIFACTS_DIR) --sync-only --qdrant-url $(QDRANT_URL) --redis-url $(REDIS_URL); \
	else \
		$(PYTHON) -m veyra.train --data-dir $(DATA_DIR) --artifacts-dir $(ARTIFACTS_DIR) --qdrant-url $(QDRANT_URL) --redis-url $(REDIS_URL); \
	fi

lint:
	$(RUFF) check .

test:
	$(RUFF) check .
	$(PYTEST) tests/

serve:
	docker compose up --build -d

serve-local:
	PYTHONPATH=. VEYRA_ARTIFACTS_DIR=$(ARTIFACTS_DIR) VEYRA_USE_LOCAL_STORES=true $(UVICORN) services.api.main:app --host 0.0.0.0 --port 8000

quickstart:
	@START_TS=$$(date +%s); \
	if [ ! -x $(PYTHON) ]; then $(MAKE) install; fi; \
	$(MAKE) download-dev DATASET=$(DATASET) SCALE=$(SCALE) DATA_DIR=$(DATA_DIR); \
	$(MAKE) train DATA_DIR=$(DATA_DIR) ARTIFACTS_DIR=$(ARTIFACTS_DIR); \
	if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then \
		docker compose up --build -d redis qdrant; \
		sleep 3; \
		$(MAKE) export-onnx ARTIFACTS_DIR=$(ARTIFACTS_DIR) QDRANT_URL=$(QDRANT_URL) REDIS_URL=$(REDIS_URL); \
		docker compose up --build -d api; \
		echo "[quickstart] Docker stack running at http://localhost:8000"; \
	else \
		echo "[quickstart] Docker daemon unavailable; verifying live FastAPI serving in embedded local mode..."; \
		PYTHONPATH=. $(PYTHON) -m services.api.smoke --artifacts-dir $(ARTIFACTS_DIR); \
		echo "[quickstart] Run 'make serve-local' to keep the local API running at http://localhost:8000"; \
	fi; \
	END_TS=$$(date +%s); \
	echo "[quickstart] Completed end-to-end in $$((END_TS - START_TS))s"

# Synthetic smoke benchmark (fast, offline). Numbers say nothing about real-data quality.
benchmark:
	PYTHONPATH=. $(PYTHON) benchmarks/run_benchmark.py --data-dir data/benchmark --artifacts-dir artifacts/benchmark --output-json benchmarks/results.json

# MovieLens 1M benchmark used in the README (downloads ml-1m on first run), 3 training seeds
benchmark-movielens:
	@if [ ! -f data/ml-1m/manifest.json ]; then \
		$(PYTHON) -m veyra.data.download --dataset movielens --scale dev --output-dir data/ml-1m; \
	fi
	@mkdir -p benchmarks/results
	@for seed in 42 43 44; do \
		PYTHONPATH=. $(PYTHON) benchmarks/run_benchmark.py --data-dir data/ml-1m --artifacts-dir artifacts/ml-1m-seed$$seed --output-json benchmarks/results/movielens-1m-seed$$seed.json --seed $$seed || exit 1; \
	done

clean:
	rm -rf data artifacts .pytest_cache .ruff_cache benchmarks/results.json
