"""Behaviour needed to run several API replicas against shared Redis and Qdrant."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import fakeredis.aioredis as fake_aioredis
import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from services.api.config import APISettings
from services.api.engine import COLLECTIONS_REGISTRY_KEY, SEED_LOCK_KEY, RecommendationEngine
from services.api.main import create_app
from services.api.worker import (
    DEAD_LETTER_STREAM_KEY,
    StreamConsumerWorker,
    default_consumer_name,
)
from veyra.export.manifest import REDIS_SESSION_PREFIX, REDIS_STREAM_KEY, artifacts_fingerprint


def _event(entity_id: str, item_id: str) -> dict[str, str]:
    return {
        "entity_id": entity_id,
        "item_id": item_id,
        "event_type": "click",
        "event_value": "1.0",
        "timestamp": "1700000000",
    }


def _worker(redis: fake_aioredis.FakeRedis, name: str, **kwargs: object) -> StreamConsumerWorker:
    return StreamConsumerWorker(redis, content_dim=4, vae_dim=4, consumer_name=name, **kwargs)


def test_default_consumer_name_is_unique_per_process() -> None:
    import os
    import socket

    assert default_consumer_name() == f"{socket.gethostname()}-{os.getpid()}"
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    unnamed = StreamConsumerWorker(redis, content_dim=4, vae_dim=4)
    assert unnamed.consumer_name == default_consumer_name()


@pytest.mark.asyncio
async def test_events_left_pending_by_a_crashed_consumer_are_reclaimed() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    crashed = _worker(redis, "pod-a")
    await crashed.ensure_group()
    await redis.xadd(REDIS_STREAM_KEY, _event("u1", "i1"))
    # pod-a reads the event, then dies before handling and acknowledging it
    await redis.xreadgroup(crashed.group_name, "pod-a", {REDIS_STREAM_KEY: ">"}, count=10)
    assert (await redis.xpending(REDIS_STREAM_KEY, crashed.group_name))["pending"] == 1

    survivor = _worker(redis, "pod-b", claim_idle_ms=0)
    assert await survivor.process_once() == 0  # new reads alone would never see it
    assert await survivor.reclaim_stale() == 1
    assert survivor.events_reclaimed == 1
    assert (await redis.xpending(REDIS_STREAM_KEY, survivor.group_name))["pending"] == 0
    session = json.loads(await redis.get(f"{REDIS_SESSION_PREFIX}u1"))
    assert session["session_len"] == 1


@pytest.mark.asyncio
async def test_failing_event_is_dead_lettered_and_acknowledged() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    worker = _worker(redis, "pod-a")
    await worker.ensure_group()

    async def boom(fields: dict[str, str]) -> None:
        raise ValueError("bad event")

    worker._handle_event = boom  # type: ignore[method-assign]
    await redis.xadd(REDIS_STREAM_KEY, _event("u1", "i1"))
    assert await worker.process_once() == 1
    assert worker.events_failed == 1 and worker.events_processed == 0
    assert (await redis.xpending(REDIS_STREAM_KEY, worker.group_name))["pending"] == 0
    dead = await redis.xrange(DEAD_LETTER_STREAM_KEY)
    assert len(dead) == 1 and dead[0][1]["_error"] == "bad event"


@pytest.mark.asyncio
async def test_readyz_waits_for_a_fully_seeded_collection(trained_artifacts: Path) -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    qdrant = AsyncQdrantClient(location=":memory:")
    cfg = APISettings(
        artifacts_dir=trained_artifacts,
        use_local_stores=True,
        seed_stores_on_startup=False,  # as on Kubernetes: a seed Job fills the stores
        qdrant_collection_versioned=True,
        stream_worker_enabled=False,
    )
    app = create_app(settings=cfg, redis_client=redis, qdrant_client=qdrant)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            assert (await client.get("/livez")).status_code == 200
            not_ready = await client.get("/readyz")
            assert not_ready.status_code == 503
            assert not_ready.json()["checks"] == {
                "models_loaded": True,
                "redis": True,
                "qdrant_collection": False,
            }

            engine: RecommendationEngine = app.state.engine
            fingerprint = artifacts_fingerprint(trained_artifacts)
            assert engine.collection_name == f"{cfg.qdrant_collection}-{fingerprint}"
            payloads = json.loads((trained_artifacts / "item_payloads.json").read_text())
            await engine.seed_stores(trained_artifacts, payloads)

            ready = await client.get("/readyz")
            assert ready.status_code == 200, ready.json()
            assert (await client.get("/recommend/cust_00001?k=5")).json()["fallback_used"] is False

            metrics = (await client.get("/metrics/prometheus")).text
            assert "veyra_requests_total 1" in metrics
            assert f'fingerprint="{fingerprint}"' in metrics


@pytest.mark.asyncio
async def test_concurrent_replicas_seed_once_and_old_versions_are_pruned(
    trained_artifacts: Path,
) -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    qdrant = AsyncQdrantClient(location=":memory:")
    cfg = APISettings(
        artifacts_dir=trained_artifacts,
        use_local_stores=True,
        qdrant_collection_versioned=True,
    )
    engines = [
        RecommendationEngine(cfg, redis_client=redis, qdrant_client=qdrant) for _ in range(3)
    ]
    created = 0
    original = qdrant.create_collection

    async def counting_create(*args: object, **kwargs: object) -> bool:
        nonlocal created
        created += 1
        return await original(*args, **kwargs)  # type: ignore[arg-type]

    qdrant.create_collection = counting_create  # type: ignore[method-assign]
    await asyncio.gather(*(e.initialize(bootstrap_stores=True) for e in engines))
    assert created == 1  # the lock serialised the replicas; later ones found it seeded
    assert await redis.get(SEED_LOCK_KEY) is None
    for e in engines:
        assert all((await e.readiness()).values())

    # Older model versions registered earlier are pruned; the one in use always stays
    for i, old in enumerate(("veyra_items-old1", "veyra_items-old2")):
        await qdrant.create_collection(old, vectors_config={})
        await redis.zadd(COLLECTIONS_REGISTRY_KEY, {old: float(i)})
    removed = await engines[0].prune_collections(keep=1)
    assert sorted(removed) == ["veyra_items-old1", "veyra_items-old2"]
    assert await qdrant.collection_exists(engines[0].collection_name)


@pytest.mark.asyncio
async def test_consumers_of_departed_pods_are_removed() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    live = _worker(redis, "pod-live", claim_idle_ms=0)
    await live.ensure_group()
    await redis.xreadgroup(live.group_name, "pod-gone", {REDIS_STREAM_KEY: ">"}, count=1)
    await redis.xadd(REDIS_STREAM_KEY, _event("u1", "i1"))
    await redis.xreadgroup(live.group_name, "pod-busy", {REDIS_STREAM_KEY: ">"}, count=1)

    await asyncio.sleep(0.01)
    names_before = {
        c["name"] for c in await redis.xinfo_consumers(REDIS_STREAM_KEY, "veyra-session-updater")
    }
    assert {"pod-gone", "pod-busy"} <= names_before
    removed = await live.remove_departed_consumers()
    assert removed == ["pod-gone"]  # pod-busy keeps its pending event until reclaimed
