"""Background Redis Stream worker updating live session windows from veyra:events."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import socket
import time
from typing import Any

import numpy as np

from veyra.export.manifest import (
    REDIS_ITEM_PREFIX,
    REDIS_SEEN_PREFIX,
    REDIS_SESSION_PREFIX,
    REDIS_STREAM_KEY,
    REDIS_TRENDING_KEY,
)

logger = logging.getLogger("veyra.worker")

TRENDING_DECAY_LOCK_KEY = "veyra:trending:decay_lock"
TRENDING_DECAYED_AT_KEY = "veyra:trending:decayed_at"
#: Events that failed processing, kept for inspection instead of being retried forever
DEAD_LETTER_STREAM_KEY = "veyra:events:dead"
DEAD_LETTER_MAXLEN = 10_000


def default_consumer_name() -> str:
    """``<hostname>-<pid>``: unique per process, and the pod name on Kubernetes."""
    return f"{socket.gethostname()}-{os.getpid()}"


class StreamConsumerWorker:
    """Consumes ``veyra:events`` Redis Stream and updates live entity sessions & trending scores."""

    def __init__(
        self,
        redis_client: Any,
        *,
        content_dim: int,
        vae_dim: int,
        item_embeddings: dict[str, np.ndarray] | None = None,
        item_categories: dict[str, str] | None = None,
        stream_key: str = REDIS_STREAM_KEY,
        group_name: str = "veyra-session-updater",
        consumer_name: str | None = None,
        session_window_size: int = 50,
        seen_window_size: int = 100,
        poll_ms: int = 100,
        vae_encoder: Any | None = None,
        item_index: dict[str, int] | None = None,
        trending_half_life_s: float = 6 * 3600.0,
        trending_decay_interval_s: float = 60.0,
        trending_max_items: int = 10_000,
        trending_min_score: float = 1e-3,
        claim_idle_ms: int = 60_000,
    ) -> None:
        self.redis = redis_client
        self.content_dim = content_dim
        self.vae_dim = vae_dim
        self.item_embeddings = item_embeddings or {}
        self.item_categories = item_categories or {}
        self.stream_key = stream_key
        self.group_name = group_name
        # Every process needs its own name: consumers sharing one name share one pending list,
        # so events read by a pod that crashed could never be told apart and recovered
        self.consumer_name = consumer_name or default_consumer_name()
        self.claim_idle_ms = claim_idle_ms
        self._next_claim_check = 0.0
        self.events_reclaimed: int = 0
        self.events_failed: int = 0
        self.session_window_size = session_window_size
        self.seen_window_size = seen_window_size
        self.poll_ms = poll_ms

        # ContentVAE user encoder (ONNX) + catalog column order for live collaborative latents
        self.vae_encoder = vae_encoder
        self.item_index = item_index or {}

        self.trending_half_life_s = trending_half_life_s
        self.trending_decay_interval_s = trending_decay_interval_s
        self.trending_max_items = trending_max_items
        self.trending_min_score = trending_min_score
        self._next_decay_check = 0.0

        self.events_processed: int = 0
        self._running: bool = False
        self._task: asyncio.Task[None] | None = None

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    async def ensure_group(self) -> None:
        """Create Redis Stream consumer group idempotently."""
        try:
            await self.redis.xgroup_create(
                name=self.stream_key,
                groupname=self.group_name,
                id="0",
                mkstream=True,
            )
        except Exception as exc:
            # BUSYGROUP means the group already exists
            if "BUSYGROUP" not in str(exc):
                logger.warning("Could not initialize consumer group: %s", exc)

    async def start(self) -> None:
        if self.is_running:
            return
        await self.ensure_group()
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="veyra-stream-worker")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run_loop(self) -> None:
        while self._running:
            try:
                processed = await self.process_once(block_ms=self.poll_ms)
                processed += await self.maybe_reclaim_stale()
                await self.maybe_decay_trending()
                if processed == 0:
                    await asyncio.sleep(self.poll_ms / 1000.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Stream worker poll error: %s", exc)
                await asyncio.sleep(0.25)

    async def maybe_reclaim_stale(self) -> int:
        """Run ``reclaim_stale`` at most every quarter of ``claim_idle_ms``."""
        now = time.monotonic()
        if now < self._next_claim_check:
            return 0
        self._next_claim_check = now + max(1.0, self.claim_idle_ms / 4000.0)
        return await self.reclaim_stale()

    async def reclaim_stale(self, *, count: int = 64) -> int:
        """Claim and process events other consumers read but never acknowledged.

        A pod that dies between XREADGROUP and XACK leaves its events pending under its own
        consumer name. After ``claim_idle_ms`` any live worker takes them over (XAUTOCLAIM),
        so feedback is processed at least once even when pods are killed or rescheduled.
        """
        processed = 0
        start_id = "0-0"
        while True:
            result = await self.redis.xautoclaim(
                self.stream_key,
                self.group_name,
                self.consumer_name,
                min_idle_time=self.claim_idle_ms,
                start_id=start_id,
                count=count,
            )
            next_id, messages = result[0], result[1]
            deleted = result[2] if len(result) > 2 else []
            for msg_id, fields in messages:
                if fields is None:  # trimmed from the stream while pending
                    await self.redis.xack(self.stream_key, self.group_name, msg_id)
                    continue
                await self._process_message(msg_id, fields)
                processed += 1
                self.events_reclaimed += 1
            if deleted:
                await self.redis.xack(self.stream_key, self.group_name, *deleted)
            if not messages or next_id in ("0-0", b"0-0"):
                break
            start_id = next_id
        if processed:
            logger.info("Reclaimed %d stale stream events", processed)
        await self.remove_departed_consumers()
        return processed

    async def remove_departed_consumers(self) -> list[str]:
        """Forget consumers of pods that are gone (idle a long time, nothing pending).

        Pod names change on every rollout and scale-up, so without this the consumer group
        would list every pod that ever ran.
        """
        removed: list[str] = []
        idle_limit_ms = 10 * self.claim_idle_ms
        for consumer in await self.redis.xinfo_consumers(self.stream_key, self.group_name):
            name = consumer["name"]
            if (
                name != self.consumer_name
                and int(consumer["pending"]) == 0
                and int(consumer["idle"]) > idle_limit_ms
            ):
                await self.redis.xgroup_delconsumer(self.stream_key, self.group_name, name)
                removed.append(name)
        return removed

    async def _process_message(self, msg_id: str, fields: dict[str, Any]) -> None:
        """Handle one event and acknowledge it; failures go to the dead-letter stream.

        Without this, a malformed event would stay pending and be reclaimed and retried
        forever.
        """
        try:
            await self._handle_event(fields)
        except Exception as exc:
            self.events_failed += 1
            logger.warning(
                "Stream event %s failed (%s); moved to %s", msg_id, exc, DEAD_LETTER_STREAM_KEY
            )
            try:
                await self.redis.xadd(
                    DEAD_LETTER_STREAM_KEY,
                    {
                        **{k: str(v) for k, v in fields.items()},
                        "_error": str(exc)[:500],
                        "_source_id": str(msg_id),
                    },
                    maxlen=DEAD_LETTER_MAXLEN,
                    approximate=True,
                )
            except Exception:  # pragma: no cover - dead-lettering is best effort
                logger.exception("Could not dead-letter stream event %s", msg_id)
        else:
            self.events_processed += 1
        await self.redis.xack(self.stream_key, self.group_name, msg_id)

    async def maybe_decay_trending(self) -> float | None:
        """Run ``decay_trending`` at most once per ``trending_decay_interval_s`` per process."""
        now = time.monotonic()
        if now < self._next_decay_check:
            return None
        self._next_decay_check = now + self.trending_decay_interval_s
        return await self.decay_trending()

    async def decay_trending(self, now: float | None = None) -> float | None:
        """Exponentially fade trending scores by the wall-clock time since the last decay.

        A short Redis lock makes one process decay per interval even when several API workers
        run, and the last decay time lives in Redis so the half-life holds across restarts.
        Returns the factor applied, or ``None`` when another process holds the lock or this
        is the first run (which only records the start time).
        """
        if self.trending_half_life_s <= 0:
            return None
        lock_ms = max(1, int(self.trending_decay_interval_s * 1000 * 0.9))
        acquired = await self.redis.set(TRENDING_DECAY_LOCK_KEY, "1", nx=True, px=lock_ms)
        if not acquired:
            return None

        now = time.time() if now is None else now
        raw_last = await self.redis.get(TRENDING_DECAYED_AT_KEY)
        await self.redis.set(TRENDING_DECAYED_AT_KEY, repr(now))
        if raw_last is None:
            return None
        elapsed = max(0.0, now - float(raw_last))
        factor = 0.5 ** (elapsed / self.trending_half_life_s)

        pipe = self.redis.pipeline(transaction=True)
        pipe.zunionstore(REDIS_TRENDING_KEY, {REDIS_TRENDING_KEY: factor})
        pipe.zremrangebyscore(REDIS_TRENDING_KEY, "-inf", f"({self.trending_min_score}")
        # Keep only the strongest N items so the set can't grow without bound
        pipe.zremrangebyrank(REDIS_TRENDING_KEY, 0, -(self.trending_max_items + 1))
        await pipe.execute()
        return factor

    def _encode_live_vae_latent(self, live_item_values: dict[str, float]) -> list[float] | None:
        """Run the ContentVAE user encoder on a live interaction row (same layout as training)."""
        if self.vae_encoder is None or not self.item_index:
            return None
        row = np.zeros((1, len(self.item_index)), dtype=np.float32)
        for iid, value in live_item_values.items():
            col = self.item_index.get(iid)
            if col is not None:
                row[0, col] += float(value)
        if not row.any():
            return None
        latent = self.vae_encoder.run(None, {"interactions": row})[0]
        return [round(float(x), 6) for x in np.asarray(latent, dtype=np.float32).reshape(-1)]

    async def process_once(self, *, count: int = 64, block_ms: int = 10) -> int:
        """Read and process one batch from ``veyra:events`` via XREADGROUP."""
        entries = await self.redis.xreadgroup(
            groupname=self.group_name,
            consumername=self.consumer_name,
            streams={self.stream_key: ">"},
            count=count,
            block=block_ms,
        )
        if not entries:
            return 0

        processed = 0
        for _stream, messages in entries:
            for msg_id, fields in messages:
                await self._process_message(msg_id, fields)
                processed += 1
        return processed

    async def _get_item_emb_and_category(self, item_id: str) -> tuple[np.ndarray | None, str, bool]:
        """Return (content embedding, category, whether the item is in the catalog)."""
        emb = self.item_embeddings.get(item_id)
        if emb is not None or item_id in self.item_categories:
            return emb, self.item_categories.get(item_id, "Unknown"), True

        raw = await self.redis.get(f"{REDIS_ITEM_PREFIX}{item_id}")
        if raw:
            doc = json.loads(raw)
            emb_list = doc.get("content_embedding")
            cat = str(doc.get("category", "Unknown"))
            self.item_categories[item_id] = cat
            if emb_list:
                arr = np.asarray(emb_list, dtype=np.float32)
                self.item_embeddings[item_id] = arr
                return arr, cat, True
            return None, cat, True
        return None, "Unknown", False

    async def _handle_event(self, fields: dict[str, Any]) -> None:
        event_type = str(fields.get("event_type", "click"))
        # Impressions are logged to the stream for offline analytics, not positive feedback
        if event_type == "impression":
            return

        entity_id = str(fields.get("entity_id", ""))
        item_id = str(fields.get("item_id", ""))
        if not entity_id or not item_id:
            return

        event_value = float(fields.get("event_value", 1.0))
        timestamp = int(fields.get("timestamp", 0))

        sess_key = f"{REDIS_SESSION_PREFIX}{entity_id}"
        raw_sess = await self.redis.get(sess_key)
        if raw_sess:
            sess = json.loads(raw_sess)
        else:
            sess = {
                "entity_id": entity_id,
                "recent_item_ids": [],
                "session_mean_emb": [0.0] * self.content_dim,
                "session_last_emb": [0.0] * self.content_dim,
                "vae_latent": [0.0] * self.vae_dim,
                "session_len": 0,
                "mean_event_val": 0.0,
                "last_timestamp": 0,
                "category_counts": {},
                "vae_source": "live",
                "live_item_values": {},
            }

        recent_ids: list[str] = list(sess.get("recent_item_ids", []))
        recent_ids.append(item_id)
        if len(recent_ids) > self.session_window_size:
            recent_ids = recent_ids[-self.session_window_size :]

        old_len = int(sess.get("session_len", 0))
        old_mean_val = float(sess.get("mean_event_val", 0.0))
        new_len = min(self.session_window_size, old_len + 1)
        new_mean_val = ((old_mean_val * old_len) + event_value) / max(1, old_len + 1)

        item_emb, item_cat, known_item = await self._get_item_emb_and_category(item_id)
        if item_emb is not None and item_emb.shape[0] == self.content_dim:
            prev_mean = np.asarray(
                sess.get("session_mean_emb", [0.0] * self.content_dim), dtype=np.float32
            )
            # Exponentially weighted moving session centroid emphasizing fresh interactions
            alpha = 1.0 / min(max(1, old_len + 1), 8)
            updated_mean = (1.0 - alpha) * prev_mean + alpha * item_emb
            norm = float(np.linalg.norm(updated_mean))
            if norm > 1e-8:
                updated_mean = updated_mean / norm
            sess["session_mean_emb"] = [round(float(x), 6) for x in updated_mean]
            sess["session_last_emb"] = [round(float(x), 6) for x in item_emb]

        cat_counts: dict[str, int] = dict(sess.get("category_counts", {}))
        cat_counts[item_cat] = cat_counts.get(item_cat, 0) + 1

        sess["recent_item_ids"] = recent_ids
        sess["session_len"] = new_len
        sess["mean_event_val"] = round(new_mean_val, 4)
        sess["last_timestamp"] = max(int(sess.get("last_timestamp", 0)), timestamp)
        sess["category_counts"] = cat_counts

        vae_source = sess.get("vae_source")
        if vae_source is None:
            # Sessions exported before provenance was tracked: zero latent means no history
            vae_source = "offline" if any(sess.get("vae_latent", [])) else "live"
            sess["vae_source"] = vae_source
        if vae_source == "live" and known_item:
            # Users without training history get their collaborative latent from live events.
            # Offline latents (full training history) are kept until the next retrain.
            live_values: dict[str, float] = dict(sess.get("live_item_values", {}))
            live_values[item_id] = live_values.pop(item_id, 0.0) + event_value  # most recent last
            while len(live_values) > self.session_window_size:
                live_values.pop(next(iter(live_values)))
            sess["live_item_values"] = live_values
            latent = self._encode_live_vae_latent(live_values)
            if latent is not None:
                sess["vae_latent"] = latent

        seen_key = f"{REDIS_SEEN_PREFIX}{entity_id}"
        pipe = self.redis.pipeline(transaction=False)
        pipe.set(sess_key, json.dumps(sess))
        pipe.rpush(seen_key, item_id)
        pipe.ltrim(seen_key, -self.seen_window_size, -1)
        if known_item:
            # Unknown IDs can't be served, so keep them out of the trending set entirely
            pipe.zincrby(REDIS_TRENDING_KEY, max(0.01, event_value * 0.01), item_id)
        await pipe.execute()
