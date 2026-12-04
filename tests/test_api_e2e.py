"""End-to-end API, MMR re-ranking, closed-loop feedback, and circuit-breaker tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import fakeredis.aioredis as fake_aioredis
import httpx
import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient

from services.api.config import APISettings
from services.api.main import create_app
from veyra.export.onnx_exporter import REDIS_SESSION_PREFIX, REDIS_STREAM_KEY
from veyra.rerank.pipeline import CandidateItem, RerankConfig, RerankPipeline, mmr_rerank


def test_mmr_diversity_and_rerank_pipeline() -> None:
    # 4 nearly identical items in category A with slightly higher scores, plus 2 distinct in B/C
    base_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    base_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    base_c = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    candidates = [
        CandidateItem("a1", "A1", "cat_a", 0.99, base_a),
        CandidateItem("a2", "A2", "cat_a", 0.98, base_a),
        CandidateItem("a3", "A3", "cat_a", 0.97, base_a),
        CandidateItem("b1", "B1", "cat_b", 0.90, base_b),
        CandidateItem("c1", "C1", "cat_c", 0.85, base_c, is_cold_item=True),
    ]

    # Pure relevance (lambda=1.0) picks a1, a2, a3
    pure_rel = mmr_rerank(candidates, top_k=3, lambda_diversity=1.0)
    assert [c.item_id for c in pure_rel] == ["a1", "a2", "a3"]

    # Balanced diversity (lambda=0.5) promotes orthogonal items b1, c1 over redundant a2/a3
    diverse = mmr_rerank(candidates, top_k=3, lambda_diversity=0.5)
    assert set(c.item_id for c in diverse) == {"a1", "b1", "c1"}

    # Full pipeline with sliding-window dedup & epsilon-greedy exploration
    pipe = RerankPipeline(
        RerankConfig(top_k=4, lambda_diversity=0.7, epsilon_explore=0.5, explore_min_rank=2),
        seed=7,
    )
    ranked = pipe.run(candidates, seen_item_ids={"a1"})
    assert "a1" not in {r.item_id for r in ranked}
    assert len(ranked) == 4
    assert [r.rank for r in ranked] == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_api_recommend_closed_loop_feedback_and_circuit_breaker(
    trained_artifacts: Path,
) -> None:
    fake_redis = fake_aioredis.FakeRedis(decode_responses=True)
    qdrant = AsyncQdrantClient(location=":memory:")
    settings = APISettings(
        artifacts_dir=trained_artifacts,
        use_local_stores=True,
        timeout_ms=200.0,  # generous for test runner; production default is 25ms
        stream_worker_enabled=True,
        stream_poll_ms=25,
    )
    app = create_app(settings=settings, redis_client=fake_redis, qdrant_client=qdrant)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Dashboard UI & Health check
            ui_resp = await client.get("/")
            assert ui_resp.status_code == 200
            assert "Veyra Recommendation Engine" in ui_resp.text

            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            health = health_resp.json()
            assert health["status"] == "ok"
            assert health["models_loaded"] is True
            assert health["redis_connected"] is True
            assert health["stream_worker_running"] is True
            assert health["num_items"] == 100

            # 2. Warm entity recommendation
            warm_resp = await client.get("/recommend/cust_00001?k=20&explore_eps=0.0")
            assert warm_resp.status_code == 200
            warm = warm_resp.json()
            assert warm["fallback_used"] is False
            assert len(warm["items"]) == 20
            item_ids_warm = [it["item_id"] for it in warm["items"]]
            assert len(set(item_ids_warm)) == 20

            # 3. Cold-start brand-new entity recommendation
            cold_entity = "brand_new_customer_999"
            cold_resp = await client.get(f"/recommend/{cold_entity}?k=20&explore_eps=0.0")
            assert cold_resp.status_code == 200
            cold = cold_resp.json()
            assert cold["fallback_used"] is False
            assert len(cold["items"]) == 20
            top_cold_item = cold["items"][0]["item_id"]

            # 4. Closed-loop feedback -> Redis Stream -> StreamConsumerWorker -> live session update
            fb_resp = await client.post(
                "/feedback",
                json={
                    "entity_id": cold_entity,
                    "item_id": top_cold_item,
                    "event_type": "purchase",
                    "event_value": 5.0,
                    "session_id": "sess_live_1",
                },
            )
            assert fb_resp.status_code == 200
            fb_data = fb_resp.json()
            assert fb_data["status"] == "accepted"
            assert fb_data["stream_key"] == REDIS_STREAM_KEY

            # Wait briefly for background worker (or drain once) to process the stream event
            for _ in range(20):
                if await fake_redis.get(f"{REDIS_SESSION_PREFIX}{cold_entity}") is not None:
                    break
                await asyncio.sleep(0.03)

            raw_sess = await fake_redis.get(f"{REDIS_SESSION_PREFIX}{cold_entity}")
            assert raw_sess is not None, "Stream worker did not update live entity session"
            sess_doc = json.loads(raw_sess)
            assert top_cold_item in sess_doc["recent_item_ids"]
            assert sess_doc["session_len"] >= 1

            # Subsequent recommendation must deduplicate the just-purchased item
            after_resp = await client.get(f"/recommend/{cold_entity}?k=20&explore_eps=0.0")
            assert after_resp.status_code == 200
            after_ids = [it["item_id"] for it in after_resp.json()["items"]]
            assert top_cold_item not in after_ids

            # 5. Circuit breaker: simulate Qdrant failure -> instant Redis trending fallback
            orig_query = app.state.engine.qdrant.query_points

            async def _failing_query(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("Simulated Qdrant outage")

            app.state.engine.qdrant.query_points = _failing_query
            try:
                fb_rec = await client.get("/recommend/cust_00002?k=10")
                assert fb_rec.status_code == 200
                fb_body = fb_rec.json()
                assert fb_body["fallback_used"] is True
                assert fb_body["fallback_reason"] == "error:RuntimeError"
                assert len(fb_body["items"]) == 10
                assert all(it["source"] == "trending_fallback" for it in fb_body["items"])
            finally:
                app.state.engine.qdrant.query_points = orig_query

            # 6. Datasets listing endpoint
            ds_resp = await client.get("/datasets")
            assert ds_resp.status_code == 200
            ds_body = ds_resp.json()
            assert len(ds_body["datasets"]) >= 1
            assert ds_body["active_dataset"]

            # 7. Metrics endpoint reflects telemetry
            metrics_resp = await client.get("/metrics")
            assert metrics_resp.status_code == 200
            metrics = metrics_resp.json()
            assert metrics["total_requests"] >= 4
            assert metrics["fallback_requests"] >= 1
            assert metrics["feedback_events_logged"] >= 1
            assert metrics["worker_events_processed"] >= 1

    await qdrant.close()
    await fake_redis.aclose()
