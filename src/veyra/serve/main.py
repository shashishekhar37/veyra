"""FastAPI serving application for Veyra (/recommend/{entity_id}, /feedback, /datasets)."""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from qdrant_client import AsyncQdrantClient

from veyra import __version__
from veyra.export.manifest import REDIS_STREAM_KEY, ExportManifest
from veyra.serve.config import APISettings
from veyra.serve.engine import RecommendationEngine
from veyra.serve.schemas import (
    DatasetInfo,
    DatasetsResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    MetricsResponse,
    RecommendResponse,
    SwitchDatasetRequest,
)
from veyra.serve.ui import DASHBOARD_HTML
from veyra.serve.worker import StreamConsumerWorker

#: Redis key prefix of the per-entity, per-minute feedback counters
FEEDBACK_RATE_LIMIT_PREFIX = "veyra:ratelimit:feedback:"


def _extract_sample_entities(art_dir: Path, limit: int = 3) -> list[str]:
    sessions_path = art_dir / "entity_sessions.json"
    if not sessions_path.exists():
        return []
    try:
        sessions: dict[str, dict[str, Any]] = json.loads(
            sessions_path.read_text(encoding="utf-8")
        )
    except Exception:
        return []
    ranked = sorted(
        ((eid, int(doc.get("session_len", 0))) for eid, doc in sessions.items()),
        key=lambda x: (-x[1], x[0]),
    )
    return [eid for eid, _ in ranked[:limit]]


def _discover_datasets(cfg: APISettings) -> dict[str, Path]:
    """Discover available trained artifact bundles under datasets_dir / artifacts_dir."""
    roots: list[Path] = []
    if cfg.datasets_dir is not None:
        roots.append(cfg.datasets_dir)
    roots.append(cfg.artifacts_dir)
    if cfg.artifacts_dir.parent != cfg.artifacts_dir:
        roots.append(cfg.artifacts_dir.parent)

    discovered: dict[str, Path] = {}
    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if (
                child.is_dir()
                and child.name != "benchmark"
                and (child / "export_manifest.json").exists()
            ):
                discovered.setdefault(child.name, child)

    if not discovered and (cfg.artifacts_dir / "export_manifest.json").exists():
        discovered[cfg.artifacts_dir.name] = cfg.artifacts_dir
    return discovered


def _build_datasets_response(
    active_name: str,
    discovered: dict[str, Path],
) -> DatasetsResponse:
    items: list[DatasetInfo] = []
    for name, path in discovered.items():
        try:
            manifest = ExportManifest.load(path / "export_manifest.json")
            items.append(
                DatasetInfo(
                    name=name,
                    num_items=manifest.num_items,
                    num_entities=manifest.num_entities,
                    sample_entities=_extract_sample_entities(path),
                )
            )
        except Exception:
            continue
    return DatasetsResponse(active_dataset=active_name, datasets=items)


def _resolve_active_dataset_name(
    cfg: APISettings,
    discovered: dict[str, Path],
    manifest: ExportManifest,
) -> str:
    resolved_art = cfg.artifacts_dir.resolve()
    for name, path in discovered.items():
        if path.resolve() == resolved_art:
            return name
    for name, path in discovered.items():
        try:
            m = ExportManifest.load(path / "export_manifest.json")
            if m.num_items == manifest.num_items and m.num_entities == manifest.num_entities:
                return name
        except Exception:
            continue
    return cfg.artifacts_dir.name


def create_app(
    settings: APISettings | None = None,
    *,
    redis_client: Any | None = None,
    qdrant_client: AsyncQdrantClient | None = None,
) -> FastAPI:
    """Create and wire the Veyra FastAPI application with lifespan-managed stores and worker."""
    cfg = settings or APISettings()

    async def _build_runtime(
        target_cfg: APISettings,
        *,
        ext_redis: Any | None = None,
        ext_qdrant: AsyncQdrantClient | None = None,
        force_reseed: bool = False,
    ) -> tuple[RecommendationEngine, StreamConsumerWorker, Any, AsyncQdrantClient, bool, bool]:
        owned_r = False
        owned_q = False
        r_client = ext_redis
        q_client = ext_qdrant

        if r_client is None:
            if target_cfg.use_local_stores:
                import fakeredis.aioredis as fake_aioredis

                r_client = fake_aioredis.FakeRedis(decode_responses=True)
            else:
                r_client = aioredis.from_url(
                    target_cfg.redis_url,
                    decode_responses=True,
                    socket_timeout=0.05,
                    socket_connect_timeout=0.5,
                )
            owned_r = True

        if q_client is None:
            if target_cfg.qdrant_url and not target_cfg.use_local_stores:
                q_client = AsyncQdrantClient(url=target_cfg.qdrant_url, timeout=1.0)
            else:
                location = target_cfg.qdrant_path or ":memory:"
                q_client = AsyncQdrantClient(location=location)
            owned_q = True

        engine = RecommendationEngine(target_cfg, redis_client=r_client, qdrant_client=q_client)
        seed = target_cfg.seed_stores_on_startup
        if seed is None:
            seed = target_cfg.use_local_stores or (target_cfg.qdrant_url is None)
        await engine.initialize(bootstrap_stores=seed, force_reseed=force_reseed)

        assert engine.manifest is not None
        worker = StreamConsumerWorker(
            r_client,
            content_dim=engine.manifest.content_dim,
            vae_dim=engine.manifest.vae_dim,
            item_embeddings=engine.item_embeddings_map,
            item_categories=engine.item_categories_map,
            session_window_size=target_cfg.session_window_size,
            seen_window_size=target_cfg.seen_window_size,
            poll_ms=target_cfg.stream_poll_ms,
            vae_encoder=engine.vae_encoder_sess,
            item_index=engine.item_id_to_idx,
            trending_half_life_s=target_cfg.trending_half_life_s,
            trending_decay_interval_s=target_cfg.trending_decay_interval_s,
            trending_max_items=target_cfg.trending_max_items,
            consumer_name=target_cfg.worker_consumer_name,
            claim_idle_ms=target_cfg.worker_claim_idle_ms,
        )
        if target_cfg.stream_worker_enabled:
            await worker.start()

        return engine, worker, r_client, q_client, owned_r, owned_q

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine, worker, r_client, q_client, owned_r, owned_q = await _build_runtime(
            cfg, ext_redis=redis_client, ext_qdrant=qdrant_client
        )
        discovered = _discover_datasets(cfg)
        assert engine.manifest is not None
        active_name = _resolve_active_dataset_name(cfg, discovered, engine.manifest)

        app.state.engine = engine
        app.state.worker = worker
        app.state.redis = r_client
        app.state.qdrant = q_client
        app.state.owned_redis = owned_r
        app.state.owned_qdrant = owned_q
        app.state.active_dataset = active_name
        app.state.switch_lock = asyncio.Lock()

        try:
            yield
        finally:
            await app.state.worker.stop()
            if app.state.owned_qdrant:
                await app.state.qdrant.close()
            if app.state.owned_redis:
                await app.state.redis.aclose()

    app = FastAPI(
        title="Veyra Recommendation Engine",
        version=__version__,
        description="Sub-30ms cold-to-warm recommendation API with ONNX, Qdrant, and Redis.",
        lifespan=lifespan,
    )

    async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        """Check X-API-Key when VEYRA_API_KEY is set (constant-time comparison). Async, so
        FastAPI runs it on the event loop instead of a thread pool hop per request."""
        if cfg.api_key is None:
            return
        expected = cfg.api_key.get_secret_value().encode()
        if x_api_key is None or not secrets.compare_digest(x_api_key.encode(), expected):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing X-API-Key",
                headers={"WWW-Authenticate": "ApiKey"},
            )

    protected = [Depends(require_api_key)]

    async def _check_feedback_rate(entity_id: str) -> None:
        limit = cfg.feedback_rate_limit_per_minute
        if limit <= 0:
            return
        window = int(time.time() // 60)
        key = f"{FEEDBACK_RATE_LIMIT_PREFIX}{entity_id}:{window}"
        try:
            pipe = app.state.redis.pipeline(transaction=False)
            pipe.incr(key)
            pipe.expire(key, 120)
            count, _ = await pipe.execute()
        except Exception:
            return  # Redis down: logging the event fails anyway; don't add a second error
        if int(count) > limit:
            raise HTTPException(
                status_code=429,
                detail=f"More than {limit} feedback events per minute for this entity",
                headers={"Retry-After": str(60 - int(time.time()) % 60)},
            )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        engine: RecommendationEngine = app.state.engine
        worker: StreamConsumerWorker = app.state.worker
        redis_ok = False
        try:
            redis_ok = bool(await app.state.redis.ping())
        except Exception:
            redis_ok = False
        return HealthResponse(
            status="ok" if engine.is_ready else "degraded",
            models_loaded=engine.is_ready,
            qdrant_collection=engine.collection_name,
            redis_connected=redis_ok,
            stream_worker_running=worker.is_running,
            num_items=len(engine.item_meta),
        )

    @app.get("/livez", include_in_schema=False)
    async def livez() -> dict[str, str]:
        """Liveness: the process is up and serving HTTP. Never depends on Redis or Qdrant,
        so a store outage doesn't make Kubernetes restart every pod."""
        return {"status": "alive"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz() -> JSONResponse:
        """Readiness: models loaded, Redis reachable, Qdrant collection fully seeded."""
        engine: RecommendationEngine = app.state.engine
        checks = await engine.readiness()
        ready = all(checks.values())
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ready" if ready else "not_ready", "checks": checks},
        )

    @app.get("/metrics/prometheus", response_class=PlainTextResponse, include_in_schema=False)
    async def metrics_prometheus() -> PlainTextResponse:
        """Per-process metrics in the Prometheus text format."""
        engine: RecommendationEngine = app.state.engine
        worker: StreamConsumerWorker = app.state.worker
        p50, p95, p99 = engine.latency_percentiles()
        lines = [
            "# HELP veyra_requests_total Recommendation requests served.",
            "# TYPE veyra_requests_total counter",
            f"veyra_requests_total {engine.total_requests}",
            "# HELP veyra_fallback_requests_total Requests answered with trending items.",
            "# TYPE veyra_fallback_requests_total counter",
            f"veyra_fallback_requests_total {engine.fallback_requests}",
            "# HELP veyra_feedback_events_total Feedback events appended to the stream.",
            "# TYPE veyra_feedback_events_total counter",
            f"veyra_feedback_events_total {engine.feedback_events_logged}",
            "# HELP veyra_worker_events_processed_total Stream events processed.",
            "# TYPE veyra_worker_events_processed_total counter",
            f"veyra_worker_events_processed_total {worker.events_processed}",
            "# HELP veyra_worker_events_reclaimed_total Events taken over from dead consumers.",
            "# TYPE veyra_worker_events_reclaimed_total counter",
            f"veyra_worker_events_reclaimed_total {worker.events_reclaimed}",
            "# HELP veyra_worker_events_failed_total Events moved to the dead-letter stream.",
            "# TYPE veyra_worker_events_failed_total counter",
            f"veyra_worker_events_failed_total {worker.events_failed}",
            "# HELP veyra_request_latency_ms Engine latency over the last 2000 requests.",
            "# TYPE veyra_request_latency_ms gauge",
            f'veyra_request_latency_ms{{quantile="0.5"}} {p50}',
            f'veyra_request_latency_ms{{quantile="0.95"}} {p95}',
            f'veyra_request_latency_ms{{quantile="0.99"}} {p99}',
            "# HELP veyra_model_info Model version served by this process.",
            "# TYPE veyra_model_info gauge",
            f'veyra_model_info{{fingerprint="{engine.artifacts_fingerprint}",'
            f'collection="{engine.collection_name}"}} 1',
        ]
        return PlainTextResponse(
            "\n".join(lines) + "\n", media_type="text/plain; version=0.0.4; charset=utf-8"
        )

    @app.get("/metrics", response_model=MetricsResponse, dependencies=protected)
    async def metrics() -> MetricsResponse:
        engine: RecommendationEngine = app.state.engine
        worker: StreamConsumerWorker = app.state.worker
        p50, p95, p99 = engine.latency_percentiles()
        return MetricsResponse(
            total_requests=engine.total_requests,
            fallback_requests=engine.fallback_requests,
            feedback_events_logged=engine.feedback_events_logged,
            worker_events_processed=worker.events_processed,
            p50_latency_ms=p50,
            p95_latency_ms=p95,
            p99_latency_ms=p99,
        )

    @app.get("/datasets", response_model=DatasetsResponse, dependencies=protected)
    async def list_datasets() -> DatasetsResponse:
        discovered = _discover_datasets(cfg)
        return _build_datasets_response(app.state.active_dataset, discovered)

    def _authorize_switch(token: str | None) -> None:
        if cfg.admin_token is None:
            if cfg.use_local_stores:
                return  # local dev mode: the dashboard's dataset picker works without a token
            raise HTTPException(
                status_code=403,
                detail="Dataset switching is disabled. Set VEYRA_ADMIN_TOKEN to enable it.",
            )
        expected = cfg.admin_token.get_secret_value().encode()
        if token is None or not secrets.compare_digest(token.encode(), expected):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Veyra-Admin-Token")

    @app.post("/datasets/switch", response_model=DatasetsResponse, dependencies=protected)
    async def switch_dataset(
        payload: SwitchDatasetRequest,
        x_veyra_admin_token: str | None = Header(default=None),
    ) -> DatasetsResponse:
        _authorize_switch(x_veyra_admin_token)
        discovered = _discover_datasets(cfg)
        target_dir = discovered.get(payload.dataset)
        if target_dir is None:
            available = sorted(discovered.keys())
            raise HTTPException(
                status_code=404,
                detail=f"Dataset {payload.dataset!r} not found. Available: {available}",
            )

        async with app.state.switch_lock:
            target_cfg = cfg.model_copy(update={"artifacts_dir": target_dir})
            # Shared external stores still hold the previous dataset's vectors and sessions:
            # replace them so Qdrant results match the newly loaded models.
            new_engine, new_worker, new_r, new_q, new_or, new_oq = await _build_runtime(
                target_cfg, force_reseed=True
            )
            old_worker = app.state.worker
            old_q = app.state.qdrant
            old_r = app.state.redis
            old_oq = app.state.owned_qdrant
            old_or = app.state.owned_redis

            app.state.engine = new_engine
            app.state.worker = new_worker
            app.state.redis = new_r
            app.state.qdrant = new_q
            app.state.owned_redis = new_or
            app.state.owned_qdrant = new_oq
            app.state.active_dataset = payload.dataset

            await old_worker.stop()
            if old_oq:
                await old_q.close()
            if old_or:
                await old_r.aclose()

        return _build_datasets_response(app.state.active_dataset, discovered)

    @app.get("/recommend/{entity_id}", response_model=RecommendResponse, dependencies=protected)
    async def recommend(
        entity_id: str,
        k: int = Query(default=20, ge=1, le=100),
        candidates: int = Query(default=500, ge=20, le=2000),
        rank_top: int = Query(default=50, ge=10, le=500),
        diversity: float = Query(default=0.70, ge=0.0, le=1.0),
        explore_eps: float = Query(default=0.05, ge=0.0, le=0.5),
        category: str | None = Query(default=None),
        collab_candidates: int | None = Query(default=None, ge=0, le=2000),
    ) -> RecommendResponse:
        engine: RecommendationEngine = app.state.engine
        return await engine.recommend(
            entity_id=entity_id,
            k=k,
            candidates=candidates,
            rank_top=rank_top,
            diversity=diversity,
            explore_eps=explore_eps,
            category=category,
            collab_candidates=collab_candidates,
        )

    @app.post("/feedback", response_model=FeedbackResponse, dependencies=protected)
    async def feedback(payload: FeedbackRequest) -> FeedbackResponse:
        await _check_feedback_rate(payload.entity_id)
        engine: RecommendationEngine = app.state.engine
        stream_id = await engine.log_feedback(
            entity_id=payload.entity_id,
            item_id=payload.item_id,
            event_type=payload.event_type,
            event_value=payload.event_value,
            timestamp=payload.timestamp,
            session_id=payload.session_id,
        )
        return FeedbackResponse(
            status="accepted",
            stream_key=REDIS_STREAM_KEY,
            stream_id=stream_id,
        )

    return app


app = create_app()
