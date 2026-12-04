# Multi-stage Python 3.12 slim image for Veyra FastAPI serving (< 1.5GB runtime RAM).
# Installs only veyra-recsys[serve]: ONNX Runtime + Qdrant + Redis clients, no PyTorch/LightGBM.
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip wheel --no-cache-dir --wheel-dir /wheels ".[serve]"

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    VEYRA_ARTIFACTS_DIR=/app/artifacts

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 veyra \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash veyra

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

COPY services ./services

RUN chown -R 10001:10001 /app
# Numeric user so Kubernetes can verify runAsNonRoot without resolving names
USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# One worker per container: scale with replicas. In-flight requests get 20 s on SIGTERM.
CMD ["uvicorn", "services.api.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--timeout-graceful-shutdown", "20"]
