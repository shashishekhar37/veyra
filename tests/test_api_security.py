"""Optional API key on data endpoints and a per-entity /feedback rate limit shared via Redis."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import fakeredis.aioredis as fake_aioredis
import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from services.api.config import APISettings
from services.api.main import create_app

FEEDBACK = {"entity_id": "cust_00001", "item_id": "x", "event_type": "click"}


@asynccontextmanager
async def _client(art_dir: Path, redis: Any, **overrides: Any) -> AsyncIterator[httpx.AsyncClient]:
    settings = APISettings(
        artifacts_dir=art_dir,
        use_local_stores=True,
        timeout_ms=500.0,
        stream_worker_enabled=False,
        **overrides,
    )
    qdrant = AsyncQdrantClient(location=":memory:")
    app = create_app(settings=settings, redis_client=redis, qdrant_client=qdrant)
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                yield client
    finally:
        await qdrant.close()


@pytest.mark.asyncio
async def test_api_key_protects_data_endpoints_but_not_probes(trained_artifacts: Path) -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    async with _client(trained_artifacts, redis, api_key="s3cret") as client:
        for method, path, body in (
            ("GET", "/recommend/cust_00001", None),
            ("POST", "/feedback", FEEDBACK),
            ("GET", "/datasets", None),
            ("GET", "/metrics", None),
        ):
            missing = await client.request(method, path, json=body)
            wrong = await client.request(method, path, json=body, headers={"X-API-Key": "no"})
            ok = await client.request(method, path, json=body, headers={"X-API-Key": "s3cret"})
            assert missing.status_code == 401, path
            assert wrong.status_code == 401, path
            assert ok.status_code == 200, (path, ok.text)

        # Probes and the Prometheus scrape endpoint never need the key
        for path in ("/livez", "/readyz", "/health", "/metrics/prometheus"):
            assert (await client.get(path)).status_code == 200, path
    await redis.aclose()


@pytest.mark.asyncio
async def test_no_key_configured_means_open_api(trained_artifacts: Path) -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    async with _client(trained_artifacts, redis) as client:
        assert (await client.get("/recommend/cust_00001")).status_code == 200
    await redis.aclose()


@pytest.mark.asyncio
async def test_feedback_rate_limit_is_per_entity_and_shared_across_replicas(
    trained_artifacts: Path,
) -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    async with (
        _client(trained_artifacts, redis, feedback_rate_limit_per_minute=3) as pod_a,
        _client(trained_artifacts, redis, feedback_rate_limit_per_minute=3) as pod_b,
    ):
        # Two replicas share one Redis: 3 events in total are allowed, not 3 per pod
        codes = [
            (await pod.post("/feedback", json=FEEDBACK)).status_code
            for pod in (pod_a, pod_b, pod_a, pod_b)
        ]
        assert codes == [200, 200, 200, 429]
        limited = await pod_a.post("/feedback", json=FEEDBACK)
        assert limited.status_code == 429
        assert 1 <= int(limited.headers["Retry-After"]) <= 60

        # Another entity has its own budget
        other = {**FEEDBACK, "entity_id": "cust_00002"}
        assert (await pod_b.post("/feedback", json=other)).status_code == 200
    await redis.aclose()
