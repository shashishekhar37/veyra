"""Regression tests for serving fixes: category filter, admin auth, feedback bounds, reseed."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import fakeredis.aioredis as fake_aioredis
import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from services.api.config import APISettings
from services.api.engine import RecommendationEngine
from services.api.main import create_app

from veyra.export.onnx_exporter import REDIS_TRENDING_KEY


@asynccontextmanager
async def _client(
    settings: APISettings, redis: Any, qdrant: AsyncQdrantClient
) -> AsyncIterator[tuple[httpx.AsyncClient, Any]]:
    app = create_app(settings=settings, redis_client=redis, qdrant_client=qdrant)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, app


def _settings(art_dir: Path, **overrides: Any) -> APISettings:
    base: dict[str, Any] = {
        "artifacts_dir": art_dir,
        "use_local_stores": True,
        "timeout_ms": 500.0,
        "stream_worker_enabled": False,
    }
    base.update(overrides)
    return APISettings(**base)


@pytest.mark.asyncio
async def test_category_filter_is_applied_in_ann_and_fallback(trained_artifacts: Path) -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    qdrant = AsyncQdrantClient(location=":memory:")
    async with _client(_settings(trained_artifacts), redis, qdrant) as (client, app):
        categories = sorted(app.state.engine.popular_by_category)
        assert categories
        for cat in categories:
            # A small candidate pool used to return 0 items because filtering ran after ANN
            body = (await client.get(f"/recommend/cust_00001?k=5&candidates=20&category={cat}"))
            data = body.json()
            assert data["items"], f"no items for category {cat}"
            assert all(it["category"] == cat for it in data["items"])

        # Unknown category: explicit fallback, never items from other categories
        data = (await client.get("/recommend/cust_00001?category=__nope__")).json()
        assert data["fallback_used"] is True
        assert data["items"] == []

        # Trending fallback (simulated Qdrant outage) must also honour the category
        async def _boom(*_: Any, **__: Any) -> Any:
            raise RuntimeError("outage")

        app.state.engine.qdrant.query_points = _boom
        cat = categories[0]
        data = (await client.get(f"/recommend/cust_00001?k=5&category={cat}")).json()
        assert data["fallback_used"] is True
        assert data["items"]
        assert all(it["category"] == cat for it in data["items"])
    await qdrant.close()
    await redis.aclose()


@pytest.mark.asyncio
async def test_dataset_switch_requires_admin_token(trained_artifacts: Path) -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    qdrant = AsyncQdrantClient(location=":memory:")
    dataset = trained_artifacts.name

    # External-store mode without a token: switching is disabled
    cfg = _settings(trained_artifacts, use_local_stores=False)
    async with _client(cfg, redis, qdrant) as (client, _):
        resp = await client.post("/datasets/switch", json={"dataset": dataset})
        assert resp.status_code == 403

    # Token configured: wrong/missing token rejected, correct token accepted
    cfg = _settings(trained_artifacts, admin_token="s3cret")
    async with _client(cfg, redis, qdrant) as (client, _):
        resp = await client.post("/datasets/switch", json={"dataset": dataset})
        assert resp.status_code == 401
        resp = await client.post(
            "/datasets/switch",
            json={"dataset": dataset},
            headers={"X-Veyra-Admin-Token": "wrong"},
        )
        assert resp.status_code == 401
        resp = await client.post(
            "/datasets/switch",
            json={"dataset": dataset},
            headers={"X-Veyra-Admin-Token": "s3cret"},
        )
        assert resp.status_code == 200
        assert resp.json()["active_dataset"] == dataset
    await qdrant.close()
    await redis.aclose()


@pytest.mark.asyncio
async def test_feedback_is_bounded_and_unknown_items_do_not_trend(
    trained_artifacts: Path,
) -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    qdrant = AsyncQdrantClient(location=":memory:")
    async with _client(_settings(trained_artifacts), redis, qdrant) as (client, app):
        resp = await client.post(
            "/feedback", json={"entity_id": "u1", "item_id": "sku_00001", "event_value": 1e30}
        )
        assert resp.status_code == 422

        resp = await client.post(
            "/feedback", json={"entity_id": "u1", "item_id": "not_in_catalog", "event_value": 5}
        )
        assert resp.status_code == 200

        worker = app.state.worker
        await worker.ensure_group()
        assert await worker.process_once() >= 1
        assert await redis.zscore(REDIS_TRENDING_KEY, "not_in_catalog") is None
    await qdrant.close()
    await redis.aclose()


@pytest.mark.asyncio
async def test_force_reseed_replaces_stale_shared_stores(trained_artifacts: Path) -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    qdrant = AsyncQdrantClient(location=":memory:")
    cfg = _settings(trained_artifacts)

    # Shared stores still hold another dataset: different vector size and unknown item IDs
    await qdrant.create_collection(
        cfg.qdrant_collection, vectors_config=VectorParams(size=3, distance=Distance.COSINE)
    )
    await qdrant.upsert(
        cfg.qdrant_collection,
        points=[PointStruct(id=1, vector=[1.0, 0.0, 0.0], payload={"item_id": "old_item"})],
    )
    await redis.zadd(REDIS_TRENDING_KEY, {"old_item": 9.0})

    stale = RecommendationEngine(cfg, redis_client=redis, qdrant_client=qdrant)
    await stale.initialize(bootstrap_stores=True)  # only seeds empty stores: keeps stale data
    assert (await stale.recommend("cust_00001", explore_eps=0.0)).fallback_used is True

    fresh = RecommendationEngine(cfg, redis_client=redis, qdrant_client=qdrant)
    await fresh.initialize(force_reseed=True)
    resp = await fresh.recommend("cust_00001", explore_eps=0.0)
    assert resp.fallback_used is False
    assert resp.items
    assert await redis.zscore(REDIS_TRENDING_KEY, "old_item") is None
    await qdrant.close()
    await redis.aclose()
