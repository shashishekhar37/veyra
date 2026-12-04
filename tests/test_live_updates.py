"""Live collaborative latents for new users and time-decayed trending scores."""

from __future__ import annotations

import json
from pathlib import Path

import fakeredis.aioredis as fake_aioredis
import httpx
import numpy as np
import onnxruntime as ort
import pytest
from qdrant_client import AsyncQdrantClient

from services.api.config import APISettings
from services.api.main import create_app
from services.api.worker import TRENDING_DECAY_LOCK_KEY, StreamConsumerWorker
from veyra.export.manifest import REDIS_SESSION_PREFIX, REDIS_TRENDING_KEY


@pytest.mark.asyncio
async def test_new_user_gets_live_vae_latent_and_warm_user_keeps_offline(
    trained_artifacts: Path,
) -> None:
    payloads = json.loads((trained_artifacts / "item_payloads.json").read_text())
    item_ids = [p["item_id"] for p in payloads]

    redis = fake_aioredis.FakeRedis(decode_responses=True)
    qdrant = AsyncQdrantClient(location=":memory:")
    cfg = APISettings(
        artifacts_dir=trained_artifacts, use_local_stores=True, stream_worker_enabled=False
    )
    app = create_app(settings=cfg, redis_client=redis, qdrant_client=qdrant)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            warm_before = json.loads(await redis.get(f"{REDIS_SESSION_PREFIX}cust_00001"))
            assert warm_before["vae_source"] == "offline"

            events = [
                ("brand_new", item_ids[3], 2.0),
                ("brand_new", item_ids[10], 1.0),
                ("brand_new", item_ids[3], 3.0),  # repeat interaction sums like training
                ("cust_00001", item_ids[5], 4.0),
            ]
            for eid, iid, val in events:
                resp = await client.post(
                    "/feedback", json={"entity_id": eid, "item_id": iid, "event_value": val}
                )
                assert resp.status_code == 200

            worker = app.state.worker
            await worker.ensure_group()
            assert await worker.process_once() == len(events)

    new_sess = json.loads(await redis.get(f"{REDIS_SESSION_PREFIX}brand_new"))
    assert new_sess["vae_source"] == "live"
    assert new_sess["live_item_values"] == {item_ids[10]: 1.0, item_ids[3]: 5.0}

    # The stored latent equals the exported encoder applied to the training-style row
    row = np.zeros((1, len(item_ids)), dtype=np.float32)
    row[0, 3], row[0, 10] = 5.0, 1.0
    sess = ort.InferenceSession(str(trained_artifacts / "vae_encoder.onnx"))
    expected = np.asarray(sess.run(None, {"interactions": row})[0]).reshape(-1)
    assert np.abs(np.asarray(new_sess["vae_latent"]) - expected).max() < 1e-5
    assert np.abs(expected).sum() > 0

    warm_after = json.loads(await redis.get(f"{REDIS_SESSION_PREFIX}cust_00001"))
    assert warm_after["vae_latent"] == warm_before["vae_latent"]

    await qdrant.close()
    await redis.aclose()


@pytest.mark.asyncio
async def test_trending_scores_decay_prune_and_cap() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    worker = StreamConsumerWorker(
        redis,
        content_dim=4,
        vae_dim=4,
        trending_half_life_s=3600.0,
        trending_decay_interval_s=60.0,
        trending_max_items=2,
        trending_min_score=1e-3,
    )
    await redis.zadd(
        REDIS_TRENDING_KEY, {"hot": 1.0, "warm": 0.4, "cool": 0.2, "fading": 0.0015}
    )

    assert await worker.decay_trending(now=10_000.0) is None  # first run records start time

    await redis.delete(TRENDING_DECAY_LOCK_KEY)
    factor = await worker.decay_trending(now=10_000.0 + 3600.0)  # one half-life later
    assert factor == pytest.approx(0.5)
    scores = dict(await redis.zrange(REDIS_TRENDING_KEY, 0, -1, withscores=True))
    # "fading" dropped below the floor; capped to the 2 strongest of the rest
    assert scores == pytest.approx({"hot": 0.5, "warm": 0.2})

    # Lock is held for the interval: a second process can't decay again immediately
    assert await worker.decay_trending(now=10_000.0 + 7200.0) is None
    scores_again = dict(await redis.zrange(REDIS_TRENDING_KEY, 0, -1, withscores=True))
    assert scores_again == pytest.approx({"hot": 0.5, "warm": 0.2})
    await redis.aclose()
