"""Sub-30ms async recommendation engine with ONNX Runtime, Qdrant, Redis, and circuit breaker."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
import warnings
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
)

from services.api.config import APISettings
from services.api.schemas import LatencyBreakdown, RecommendationItem, RecommendResponse
from veyra.export.manifest import (
    QDRANT_COLLAB_VECTOR,
    QDRANT_TWO_TOWER_VECTOR,
    REDIS_ITEM_PREFIX,
    REDIS_SEEN_PREFIX,
    REDIS_SESSION_PREFIX,
    REDIS_STREAM_KEY,
    REDIS_TRENDING_KEY,
    CatalogItemPayload,
    ExportManifest,
    artifacts_fingerprint,
    collab_user_vector,
)
from veyra.export.qdrant_schema import collab_dim, iter_point_batches, qdrant_vectors_config
from veyra.models.features import blend_cold_item_order, build_ranker_features
from veyra.rerank.pipeline import CandidateItem, RerankConfig, RerankPipeline

logger = logging.getLogger("veyra.engine")

#: Held while one process seeds Qdrant/Redis, so replicas starting together seed only once
SEED_LOCK_KEY = "veyra:seed_lock"
#: Sorted set of Qdrant collections created by seeding (score = creation time), for pruning
COLLECTIONS_REGISTRY_KEY = "veyra:collections"


class RecommendationEngine:
    """Orchestrates Redis -> ONNX User Encoder -> Qdrant -> LightGBM ONNX -> MMR -> Stream."""

    def __init__(
        self,
        settings: APISettings,
        *,
        redis_client: Any,
        qdrant_client: AsyncQdrantClient,
    ) -> None:
        self.settings = settings
        self.redis = redis_client
        self.qdrant = qdrant_client

        self.manifest: ExportManifest | None = None
        self.user_encoder_sess: ort.InferenceSession | None = None
        self.ranker_sess: ort.InferenceSession | None = None
        self.vae_encoder_sess: ort.InferenceSession | None = None
        self.ranker_input_name: str = "features"
        self.artifacts_fingerprint: str = ""
        self.collection_name: str = settings.qdrant_collection

        # Contiguous in-memory vector & metadata cache synced from artifacts/Redis for < 30ms P99
        self.item_id_to_idx: dict[str, int] = {}
        self.item_meta: dict[str, dict[str, Any]] = {}
        self.content_emb_table: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.vae_emb_table: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.vae_bias_table: np.ndarray = np.empty(0, dtype=np.float32)
        self.two_tower_table: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.item_embeddings_map: dict[str, np.ndarray] = {}
        self.item_categories_map: dict[str, str] = {}
        self.trending_backup: list[dict[str, Any]] = []
        self.popular_by_category: dict[str, list[dict[str, Any]]] = {}

        self.reranker = RerankPipeline(
            RerankConfig(
                top_k=settings.default_k,
                lambda_diversity=settings.default_diversity,
                epsilon_explore=settings.default_explore_eps,
            ),
            seed=42,
        )

        # Telemetry ring buffer
        self.total_requests: int = 0
        self.fallback_requests: int = 0
        self.feedback_events_logged: int = 0
        self._latencies_ms: deque[float] = deque(maxlen=2000)
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    @property
    def is_ready(self) -> bool:
        return (
            self.manifest is not None
            and self.user_encoder_sess is not None
            and self.ranker_sess is not None
        )

    async def initialize(
        self, *, bootstrap_stores: bool = False, force_reseed: bool = False
    ) -> None:
        """Load ONNX sessions, catalog vector tables, and optionally seed stores.

        ``bootstrap_stores`` seeds Qdrant/Redis only when they are empty. ``force_reseed``
        replaces whatever they hold (used when switching datasets on shared stores).
        """
        art_dir = Path(self.settings.artifacts_dir)
        manifest_path = art_dir / "export_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Export manifest not found at {manifest_path}")

        self.manifest = ExportManifest.load(manifest_path)
        self.artifacts_fingerprint = artifacts_fingerprint(art_dir)
        if self.settings.qdrant_collection_versioned:
            self.collection_name = f"{self.settings.qdrant_collection}-{self.artifacts_fingerprint}"

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self.settings.onnx_intra_op_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.user_encoder_sess = ort.InferenceSession(
            str(art_dir / self.manifest.user_encoder_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.ranker_sess = ort.InferenceSession(
            str(art_dir / self.manifest.ranker_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.ranker_input_name = self.ranker_sess.get_inputs()[0].name
        vae_file = self.manifest.vae_encoder_file
        if vae_file and (art_dir / vae_file).exists():
            # Used by the stream worker (not the request path) for live users' VAE latents
            self.vae_encoder_sess = ort.InferenceSession(
                str(art_dir / vae_file),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
        else:
            logger.info("No ContentVAE encoder in %s; live users keep zero VAE latents", art_dir)

        # Load catalog metadata and contiguous float32 embedding tables
        payloads_path = art_dir / "item_payloads.json"
        raw_payloads: list[dict[str, Any]] = json.loads(payloads_path.read_text(encoding="utf-8"))
        n_items = len(raw_payloads)

        self.content_emb_table = np.zeros((n_items, self.manifest.content_dim), dtype=np.float32)
        self.vae_emb_table = np.zeros((n_items, self.manifest.vae_dim), dtype=np.float32)
        self.vae_bias_table = np.zeros(n_items, dtype=np.float32)

        for idx, doc in enumerate(raw_payloads):
            iid = str(doc["item_id"])
            c_emb = np.asarray(doc["content_embedding"], dtype=np.float32)
            v_emb = np.asarray(doc["vae_item_emb"], dtype=np.float32)
            self.item_id_to_idx[iid] = idx
            self.content_emb_table[idx] = c_emb
            self.vae_emb_table[idx] = v_emb
            self.vae_bias_table[idx] = float(doc.get("vae_item_bias", 0.0))
            self.item_embeddings_map[iid] = c_emb
            self.item_categories_map[iid] = str(doc["category"])
            self.item_meta[iid] = {
                "item_id": iid,
                "title": str(doc["title"]),
                "category": str(doc["category"]),
                "popularity_score": float(doc["popularity_score"]),
                "created_at": int(doc["created_at"]),
                "is_cold_item": bool(doc["is_cold_item"]),
            }

        # L2-normalised two-tower item vectors (same rows as Qdrant), for candidate scoring
        self.two_tower_table = np.load(art_dir / "item_vectors.npy").astype(np.float32)

        sorted_pop = sorted(
            self.item_meta.values(), key=lambda x: x["popularity_score"], reverse=True
        )
        self.trending_backup = sorted_pop[:100]
        self.popular_by_category = {}
        for meta in sorted_pop:
            bucket = self.popular_by_category.setdefault(meta["category"], [])
            if len(bucket) < 100:
                bucket.append(meta)

        if bootstrap_stores or force_reseed:
            await self.seed_stores(art_dir, raw_payloads, force=force_reseed)

        # Warm up ONNX Runtime sessions once so first live request avoids JIT overhead
        self._warmup_onnx()

    async def _clear_redis_state(self) -> None:
        """Delete Veyra item/session/seen keys and the trending set (keeps the event stream)."""
        await self.redis.delete(REDIS_TRENDING_KEY)
        for prefix in (REDIS_ITEM_PREFIX, REDIS_SESSION_PREFIX, REDIS_SEEN_PREFIX):
            batch: list[str] = []
            async for key in self.redis.scan_iter(match=f"{prefix}*", count=1000):
                batch.append(key)
                if len(batch) >= 1000:
                    await self.redis.delete(*batch)
                    batch = []
            if batch:
                await self.redis.delete(*batch)

    async def seed_stores(
        self, art_dir: Path, raw_payloads: list[dict[str, Any]], *, force: bool = False
    ) -> None:
        """Seed Qdrant and Redis from exported artifacts, one process at a time.

        Replicas that start together would otherwise all seed the same empty stores. The
        first takes a Redis lock and seeds; the others wait for it, then find the stores
        filled and skip. Every step is idempotent, so a seeder that dies midway is simply
        redone by the next one once the lock expires.
        """
        timeout_s = self.settings.seed_lock_timeout_s
        token = uuid.uuid4().hex
        deadline = time.monotonic() + timeout_s
        while not await self.redis.set(SEED_LOCK_KEY, token, nx=True, px=int(timeout_s * 1000)):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Waited {timeout_s:.0f}s for another process to seed stores")
            await asyncio.sleep(0.5)
        try:
            await self._bootstrap_local_stores(art_dir, raw_payloads, force=force)
        finally:
            if await self.redis.get(SEED_LOCK_KEY) == token:
                await self.redis.delete(SEED_LOCK_KEY)

    async def readiness(self) -> dict[str, bool]:
        """Checks a load balancer should pass before sending this process traffic."""
        checks = {"models_loaded": self.is_ready, "redis": False, "qdrant_collection": False}
        try:
            checks["redis"] = bool(await self.redis.ping())
        except Exception:
            checks["redis"] = False
        try:
            if await self.qdrant.collection_exists(self.collection_name):
                count = await self.qdrant.count(self.collection_name, exact=True)
                # Fully seeded: a half-written collection would return incomplete candidates
                checks["qdrant_collection"] = count.count >= len(self.item_meta) > 0
        except Exception:
            checks["qdrant_collection"] = False
        return checks

    async def prune_collections(self, keep: int = 2) -> list[str]:
        """Delete seeded collections other than the newest ``keep`` and the one in use."""
        names: list[str] = await self.redis.zrevrange(COLLECTIONS_REGISTRY_KEY, 0, -1)
        keep_set = set(names[: max(1, keep)]) | {self.collection_name}
        removed = []
        for name in names:
            if name in keep_set:
                continue
            if await self.qdrant.collection_exists(name):
                await self.qdrant.delete_collection(name)
            await self.redis.zrem(COLLECTIONS_REGISTRY_KEY, name)
            removed.append(name)
        return removed

    async def _bootstrap_local_stores(
        self, art_dir: Path, raw_payloads: list[dict[str, Any]], *, force: bool = False
    ) -> None:
        """Seed Qdrant and Redis from exported artifacts (call via ``seed_stores``).

        Without ``force`` the stores are only filled when empty. With ``force`` the Qdrant
        collection and Veyra's Redis keys are replaced so they match these artifacts.
        """
        assert self.manifest is not None
        item_vectors = np.load(art_dir / "item_vectors.npy").astype(np.float32)
        collection = self.collection_name

        exists = await self.qdrant.collection_exists(collection)
        if exists and force:
            await self.qdrant.delete_collection(collection)
            exists = False
        if force:
            await self._clear_redis_state()
        if not exists:
            payloads = [CatalogItemPayload(**doc) for doc in raw_payloads]
            await self.qdrant.create_collection(
                collection_name=collection,
                vectors_config=qdrant_vectors_config(
                    int(item_vectors.shape[1]), collab_dim(payloads)
                ),
            )
            for points in iter_point_batches(item_vectors, payloads):
                await self.qdrant.upsert(collection_name=collection, points=points, wait=True)
            with warnings.catch_warnings():
                # Embedded (local-mode) Qdrant warns that payload indexes are a no-op there
                warnings.simplefilter("ignore", UserWarning)
                await self.qdrant.create_payload_index(
                    collection_name=collection,
                    field_name="category",
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            await self.redis.zadd(COLLECTIONS_REGISTRY_KEY, {collection: time.time()})

        # Seed Redis if trending cache is empty
        trending_count = await self.redis.zcard(REDIS_TRENDING_KEY)
        if int(trending_count) == 0:
            pipe = self.redis.pipeline(transaction=False)
            for doc in raw_payloads:
                compact = {
                    "item_id": doc["item_id"],
                    "title": doc["title"],
                    "category": doc["category"],
                    "popularity_score": doc["popularity_score"],
                    "created_at": doc["created_at"],
                    "is_cold_item": doc["is_cold_item"],
                }
                pipe.set(f"{REDIS_ITEM_PREFIX}{doc['item_id']}", json.dumps(compact))
            if self.trending_backup:
                pipe.zadd(
                    REDIS_TRENDING_KEY,
                    {
                        m["item_id"]: float(m["popularity_score"]) + 1e-4
                        for m in self.trending_backup
                    },
                )
            await pipe.execute()

            sessions_path = art_dir / "entity_sessions.json"
            if sessions_path.exists():
                entity_sessions: dict[str, dict[str, Any]] = json.loads(
                    sessions_path.read_text(encoding="utf-8")
                )
                ent_items = list(entity_sessions.items())
                for start in range(0, len(ent_items), 500):
                    pipe = self.redis.pipeline(transaction=False)
                    for eid, sess_doc in ent_items[start : start + 500]:
                        pipe.set(f"{REDIS_SESSION_PREFIX}{eid}", json.dumps(sess_doc))
                        recent = sess_doc.get("recent_item_ids", [])
                        if recent:
                            pipe.rpush(f"{REDIS_SEEN_PREFIX}{eid}", *recent)
                    await pipe.execute()

    def _warmup_onnx(self) -> None:
        assert self.manifest is not None
        assert self.user_encoder_sess is not None
        assert self.ranker_sess is not None
        c_dim = self.manifest.content_dim
        v_dim = self.manifest.vae_dim
        self.user_encoder_sess.run(
            None,
            {
                "session_mean_emb": np.zeros((1, c_dim), dtype=np.float32),
                "session_last_emb": np.zeros((1, c_dim), dtype=np.float32),
                "user_stats": np.zeros((1, 4), dtype=np.float32),
                "vae_latent": np.zeros((1, v_dim), dtype=np.float32),
            },
        )
        n_feats = len(self.manifest.ranker_features)
        self.ranker_sess.run(
            None,
            {self.ranker_input_name: np.zeros((50, n_feats), dtype=np.float32)},
        )

    def _encode_user_onnx(
        self,
        session_mean: np.ndarray,
        session_last: np.ndarray,
        user_stats: np.ndarray,
        vae_latent: np.ndarray,
    ) -> np.ndarray:
        assert self.user_encoder_sess is not None
        out = self.user_encoder_sess.run(
            None,
            {
                "session_mean_emb": session_mean.reshape(1, -1).astype(np.float32),
                "session_last_emb": session_last.reshape(1, -1).astype(np.float32),
                "user_stats": user_stats.reshape(1, 4).astype(np.float32),
                "vae_latent": vae_latent.reshape(1, -1).astype(np.float32),
            },
        )[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def _score_ranker_onnx(self, features: np.ndarray) -> np.ndarray:
        assert self.ranker_sess is not None
        out = self.ranker_sess.run(
            None, {self.ranker_input_name: features.astype(np.float32, copy=False)}
        )[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)

    async def _fetch_trending_fallback(
        self,
        k: int,
        seen_ids: set[str],
        category: str | None = None,
    ) -> list[RecommendationItem]:
        """Serve pre-cached trending items from Redis (or in-memory backup if unreachable)."""
        ranked_pairs: list[tuple[str, float]] = []
        try:
            raw = await self.redis.zrevrange(
                REDIS_TRENDING_KEY, 0, max(k * 3, 60) - 1, withscores=True
            )
            ranked_pairs = [(str(iid), float(score)) for iid, score in raw]
        except Exception:
            ranked_pairs = [
                (str(m["item_id"]), float(m["popularity_score"])) for m in self.trending_backup
            ]

        if not ranked_pairs:
            ranked_pairs = [
                (str(m["item_id"]), float(m["popularity_score"])) for m in self.trending_backup
            ]

        if category is not None:
            # Global trending may hold few items of this category: top up from the
            # in-memory per-category popularity list so the filter is always honoured.
            listed = {iid for iid, _ in ranked_pairs}
            ranked_pairs.extend(
                (str(m["item_id"]), float(m["popularity_score"]))
                for m in self.popular_by_category.get(category, [])
                if m["item_id"] not in listed
            )

        def _collect(skip_seen: bool) -> list[RecommendationItem]:
            out: list[RecommendationItem] = []
            for iid, score in ranked_pairs:
                if skip_seen and iid in seen_ids:
                    continue
                meta = self.item_meta.get(iid)
                if meta is None:
                    continue
                if category is not None and meta["category"] != category:
                    continue
                out.append(
                    RecommendationItem(
                        item_id=iid,
                        title=str(meta["title"]),
                        category=str(meta["category"]),
                        score=float(score),
                        rank=len(out) + 1,
                        source="trending_fallback",
                        is_cold_item=bool(meta["is_cold_item"]),
                    )
                )
                if len(out) >= k:
                    break
            return out

        items = _collect(skip_seen=True)
        # If dedup filtered everything, ignore seen_ids so fallback still returns items
        if not items:
            items = _collect(skip_seen=False)
        return items

    def _schedule_impression_log(self, entity_id: str, item_ids: list[str]) -> None:
        """Fire-and-forget async logging of impressions to ``veyra:events`` Redis Stream."""
        if not item_ids:
            return

        async def _write() -> None:
            try:
                await self.redis.xadd(
                    REDIS_STREAM_KEY,
                    {
                        "entity_id": entity_id,
                        "item_id": item_ids[0],
                        "event_type": "impression",
                        "event_value": "1.0",
                        "timestamp": str(int(time.time())),
                        "recommended_ids": ",".join(item_ids[:20]),
                    },
                    maxlen=100_000,
                    approximate=True,
                )
            except Exception as exc:
                logger.debug("Impression stream log skipped: %s", exc)

        task = asyncio.create_task(_write())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def recommend(
        self,
        entity_id: str,
        *,
        k: int | None = None,
        candidates: int | None = None,
        rank_top: int | None = None,
        diversity: float | None = None,
        explore_eps: float | None = None,
        category: str | None = None,
        collab_candidates: int | None = None,
    ) -> RecommendResponse:
        """Execute retrieval -> ranking -> MMR pipeline with a strict latency circuit breaker."""
        assert self.manifest is not None
        t_start = time.perf_counter()
        self.total_requests += 1

        top_k = k if k is not None else self.settings.default_k
        num_cands = candidates if candidates is not None else self.settings.default_candidates
        num_rank = rank_top if rank_top is not None else self.settings.default_rank_top
        num_collab = (
            collab_candidates
            if collab_candidates is not None
            else self.settings.default_collab_candidates
        )
        lam_div = diversity if diversity is not None else self.settings.default_diversity
        eps = explore_eps if explore_eps is not None else self.settings.default_explore_eps

        seen_ids: set[str] = set()
        try:
            response = await asyncio.wait_for(
                self._run_pipeline(
                    entity_id=entity_id,
                    top_k=top_k,
                    num_cands=num_cands,
                    num_rank=num_rank,
                    num_collab=num_collab,
                    lam_div=lam_div,
                    eps=eps,
                    category=category,
                    seen_out=seen_ids,
                    t_start=t_start,
                ),
                timeout=self.settings.timeout_ms / 1000.0,
            )
            self._latencies_ms.append(response.latency_ms)
            self._schedule_impression_log(entity_id, [it.item_id for it in response.items])
            return response
        except Exception as exc:
            self.fallback_requests += 1
            if isinstance(exc, TimeoutError):
                reason = "timeout"
                logger.info(
                    "Recommendation for %r exceeded %.1fms; serving trending fallback",
                    entity_id,
                    self.settings.timeout_ms,
                )
            else:
                reason = f"error:{type(exc).__name__}"
                logger.warning(
                    "Recommendation pipeline failed for %r; serving trending fallback",
                    entity_id,
                    exc_info=exc,
                )
            fallback_items = await self._fetch_trending_fallback(
                top_k, seen_ids=seen_ids, category=category
            )
            total_ms = (time.perf_counter() - t_start) * 1000.0
            self._latencies_ms.append(total_ms)
            return RecommendResponse(
                entity_id=entity_id,
                items=fallback_items,
                fallback_used=True,
                fallback_reason=reason,
                latency_ms=round(total_ms, 3),
                timings=LatencyBreakdown(total_ms=round(total_ms, 3)),
            )

    async def _run_pipeline(
        self,
        *,
        entity_id: str,
        top_k: int,
        num_cands: int,
        num_rank: int,
        num_collab: int,
        lam_div: float,
        eps: float,
        category: str | None,
        seen_out: set[str],
        t_start: float,
    ) -> RecommendResponse:
        assert self.manifest is not None
        c_dim = self.manifest.content_dim
        v_dim = self.manifest.vae_dim

        # 1. Redis session lookup (pipelined)
        t0 = time.perf_counter()
        pipe = self.redis.pipeline(transaction=False)
        pipe.get(f"{REDIS_SESSION_PREFIX}{entity_id}")
        pipe.lrange(f"{REDIS_SEEN_PREFIX}{entity_id}", -self.settings.seen_window_size, -1)
        raw_sess, raw_seen = await pipe.execute()
        session_ms = (time.perf_counter() - t0) * 1000.0

        if raw_seen:
            seen_out.update(str(x) for x in raw_seen)

        now_ts = int(time.time())
        if raw_sess:
            sess = json.loads(raw_sess)
            s_mean = np.asarray(sess["session_mean_emb"], dtype=np.float32)
            s_last = np.asarray(sess["session_last_emb"], dtype=np.float32)
            u_vae = np.asarray(sess["vae_latent"], dtype=np.float32)
            sess_len = int(sess.get("session_len", 0))
            mean_val = float(sess.get("mean_event_val", 0.0))
            last_ts = int(sess.get("last_timestamp", 0))
            cat_counts: dict[str, int] = dict(sess.get("category_counts", {}))
            recency_hrs = max(0.0, (now_ts - last_ts) / 3600.0) if last_ts > 0 else 24.0
            has_hist = 1.0 if sess_len > 0 else 0.0
        else:
            # Cold-start unknown entity: zero session -> Two-Tower + Ranker still score cleanly
            s_mean = np.zeros(c_dim, dtype=np.float32)
            s_last = np.zeros(c_dim, dtype=np.float32)
            u_vae = np.zeros(v_dim, dtype=np.float32)
            sess_len = 0
            mean_val = 0.0
            recency_hrs = 24.0
            cat_counts = {}
            has_hist = 0.0

        # 2. ONNX User Encoder
        t1 = time.perf_counter()
        u_stats = np.asarray(
            [np.log1p(sess_len), mean_val, np.log1p(recency_hrs), has_hist], dtype=np.float32
        )
        user_vec = self._encode_user_onnx(s_mean, s_last, u_stats, u_vae)
        encode_ms = (time.perf_counter() - t1) * 1000.0

        # 3. Candidate retrieval: two Qdrant sources queried concurrently
        #    two_tower (content-aware, carries cold items) + collab (ContentVAE score, warm recall)
        t2 = time.perf_counter()
        query_filter = (
            Filter(must=[FieldCondition(key="category", match=MatchValue(value=category))])
            if category is not None
            else None
        )
        queries = [
            self.qdrant.query_points(
                collection_name=self.collection_name,
                query=user_vec.tolist(),
                using=QDRANT_TWO_TOWER_VECTOR,
                query_filter=query_filter,
                limit=num_cands,
                with_payload=["item_id"],
            )
        ]
        if num_collab > 0:
            queries.append(
                self.qdrant.query_points(
                    collection_name=self.collection_name,
                    query=collab_user_vector(u_vae).tolist(),
                    using=QDRANT_COLLAB_VECTOR,
                    query_filter=query_filter,
                    limit=num_collab,
                    with_payload=["item_id"],
                )
            )
        results = await asyncio.gather(*queries)
        retrieved: dict[str, None] = {}
        for res in results:
            for pt in res.points:
                retrieved.setdefault(str((pt.payload or {}).get("item_id", "")), None)
        points = list(retrieved)
        ann_ms = (time.perf_counter() - t2) * 1000.0

        async def _empty_fallback() -> RecommendResponse:
            self.fallback_requests += 1
            fallback_items = await self._fetch_trending_fallback(
                top_k, seen_ids=seen_out, category=category
            )
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return RecommendResponse(
                entity_id=entity_id,
                items=fallback_items,
                fallback_used=True,
                fallback_reason="empty_ann",
                latency_ms=round(total_ms, 3),
                timings=LatencyBreakdown(
                    session_ms=round(session_ms, 3),
                    encode_ms=round(encode_ms, 3),
                    ann_ms=round(ann_ms, 3),
                    total_ms=round(total_ms, 3),
                ),
            )

        if not points:
            return await _empty_fallback()

        # 4. Feature enrichment (Qdrant payloads + Redis dynamic trending boost + vector tables)
        t3 = time.perf_counter()
        cand_ids: list[str] = []
        cand_indices: list[int] = []
        ann_scores_list: list[float] = []
        titles: list[str] = []
        categories: list[str] = []
        pops: list[float] = []
        ages: list[float] = []
        colds: list[float] = []

        ref_ts = max(now_ts, self.manifest.reference_timestamp)
        known = [
            (iid, idx)
            for iid in points
            if (idx := self.item_id_to_idx.get(iid)) is not None and iid not in seen_out
        ]
        # Two-tower score for every candidate (collab-only ones included), ordered like training
        known_idx = np.asarray([idx for _, idx in known], dtype=np.int64)
        tt_scores = self.two_tower_table[known_idx] @ user_vec if known else np.empty(0)
        for order_pos in np.argsort(-tt_scores, kind="stable"):
            iid, idx = known[int(order_pos)]
            meta = self.item_meta[iid]
            cat = str(meta["category"])
            if category is not None and cat != category:
                continue  # defensive: Qdrant payload out of sync with artifacts
            cand_ids.append(iid)
            cand_indices.append(idx)
            ann_scores_list.append(float(tt_scores[int(order_pos)]))
            titles.append(str(meta["title"]))
            categories.append(cat)
            pops.append(float(meta["popularity_score"]))
            ages.append(max(0.0, (ref_ts - int(meta["created_at"])) / 86_400.0))
            colds.append(1.0 if meta["is_cold_item"] else 0.0)

        if not cand_ids:
            # Qdrant returned points this engine's artifacts don't know (stale collection)
            return await _empty_fallback()

        # Fetch live Redis trending scores for top candidates via pipelined ZMSCORE
        live_scores = await self.redis.zmscore(REDIS_TRENDING_KEY, cand_ids[:64])
        if live_scores:
            for i, sc in enumerate(live_scores):
                if sc is not None:
                    pops[i] = max(pops[i], min(1.0, float(sc)))

        idx_arr = np.asarray(cand_indices, dtype=np.int64)
        cand_content_embs = self.content_emb_table[idx_arr]
        cand_vae_embs = self.vae_emb_table[idx_arr]

        features = build_ranker_features(
            ann_scores=np.asarray(ann_scores_list, dtype=np.float32),
            item_content_embs=cand_content_embs,
            item_vae_embs=cand_vae_embs,
            item_popularity=np.asarray(pops, dtype=np.float32),
            item_age_days=np.asarray(ages, dtype=np.float32),
            item_categories=categories,
            is_cold_item=np.asarray(colds, dtype=np.float32),
            session_mean_emb=s_mean,
            session_last_emb=s_last,
            user_vae_latent=u_vae,
            user_session_len=sess_len,
            user_mean_event_val=mean_val,
            recency_hours=recency_hrs,
            session_category_counts=cat_counts,
        )
        enrich_ms = (time.perf_counter() - t3) * 1000.0

        # 5. LightGBM ONNX scoring -> Top-50
        t4 = time.perf_counter()
        rank_scores = self._score_ranker_onnx(features)
        if self.settings.cold_collab_weight > 0.0:
            # Cold items keep the ranker's slots; the ContentVAE score helps pick who fills them
            collab_scores = cand_vae_embs @ u_vae + self.vae_bias_table[idx_arr]
            rank_scores = blend_cold_item_order(
                rank_scores,
                np.asarray(colds, dtype=np.float32),
                collab_scores,
                self.settings.cold_collab_weight,
            )
        m_top = min(num_rank, len(cand_ids))
        if len(cand_ids) > m_top:
            top_m_local = np.argpartition(-rank_scores, m_top - 1)[:m_top]
            top_m_local = top_m_local[np.argsort(-rank_scores[top_m_local])]
        else:
            top_m_local = np.argsort(-rank_scores)
        rank_ms = (time.perf_counter() - t4) * 1000.0

        # 6. MMR + Sliding-Window Dedup + Epsilon-Greedy Exploration -> Top-20
        t5 = time.perf_counter()
        rerank_inputs = [
            CandidateItem(
                item_id=cand_ids[int(i)],
                title=titles[int(i)],
                category=categories[int(i)],
                score=float(rank_scores[int(i)]),
                embedding=cand_content_embs[int(i)],
                is_cold_item=bool(colds[int(i)] > 0.5),
                source="ranked",
            )
            for i in top_m_local
        ]
        final_items = self.reranker.run(
            rerank_inputs,
            seen_item_ids=seen_out,
            top_k=top_k,
            lambda_diversity=lam_div,
            epsilon_explore=eps,
        )
        rerank_ms = (time.perf_counter() - t5) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RecommendResponse(
            entity_id=entity_id,
            items=[
                RecommendationItem(
                    item_id=r.item_id,
                    title=r.title,
                    category=r.category,
                    score=round(r.score, 6),
                    rank=r.rank,
                    source=r.source,
                    is_cold_item=r.is_cold_item,
                )
                for r in final_items
            ],
            fallback_used=False,
            fallback_reason=None,
            latency_ms=round(total_ms, 3),
            timings=LatencyBreakdown(
                session_ms=round(session_ms, 3),
                encode_ms=round(encode_ms, 3),
                ann_ms=round(ann_ms, 3),
                enrich_ms=round(enrich_ms, 3),
                rank_ms=round(rank_ms, 3),
                rerank_ms=round(rerank_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )

    async def log_feedback(
        self,
        *,
        entity_id: str,
        item_id: str,
        event_type: str,
        event_value: float,
        timestamp: int,
        session_id: str,
    ) -> str:
        """Append a live interaction event to the ``veyra:events`` Redis Stream."""
        stream_id = await self.redis.xadd(
            REDIS_STREAM_KEY,
            {
                "entity_id": entity_id,
                "item_id": item_id,
                "event_type": event_type,
                "event_value": str(float(event_value)),
                "timestamp": str(int(timestamp)),
                "session_id": session_id,
            },
            maxlen=100_000,
            approximate=True,
        )
        self.feedback_events_logged += 1
        return str(stream_id)

    def latency_percentiles(self) -> tuple[float, float, float]:
        if not self._latencies_ms:
            return 0.0, 0.0, 0.0
        arr = np.asarray(self._latencies_ms, dtype=np.float64)
        p50, p95, p99 = np.percentile(arr, [50, 95, 99])
        return round(float(p50), 3), round(float(p95), 3), round(float(p99), 3)
