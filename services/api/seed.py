"""Seed external Qdrant and Redis from exported artifacts, then exit.

Run once per model version, before (or while) API pods with that version roll out. On
Kubernetes the Helm chart runs it as a Job; API pods set ``VEYRA_SEED_STORES_ON_STARTUP=false``
and wait on ``/readyz`` until the collection they need is fully seeded.

    python -m services.api.seed                 # seed if empty (idempotent)
    python -m services.api.seed --prune-keep 2  # also delete all but the 2 newest versions
    python -m services.api.seed --force         # replace collection and Veyra's Redis keys

Settings come from the same ``VEYRA_*`` environment variables as the API.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

import redis.asyncio as aioredis
from qdrant_client import AsyncQdrantClient

from services.api.config import APISettings
from services.api.engine import RecommendationEngine

logger = logging.getLogger("veyra.seed")


async def seed(cfg: APISettings, *, force: bool = False, prune_keep: int = 0) -> dict[str, Any]:
    if cfg.use_local_stores or not cfg.qdrant_url:
        raise SystemExit("Seeding needs external stores: set VEYRA_QDRANT_URL and VEYRA_REDIS_URL")
    redis_client = aioredis.from_url(cfg.redis_url, decode_responses=True, socket_timeout=30)
    qdrant = AsyncQdrantClient(url=cfg.qdrant_url, timeout=60)
    try:
        engine = RecommendationEngine(cfg, redis_client=redis_client, qdrant_client=qdrant)
        await engine.initialize(bootstrap_stores=True, force_reseed=force)
        checks = await engine.readiness()
        removed = await engine.prune_collections(keep=prune_keep) if prune_keep > 0 else []
        return {
            "collection": engine.collection_name,
            "fingerprint": engine.artifacts_fingerprint,
            "items": len(engine.item_meta),
            "ready": all(checks.values()),
            "checks": checks,
            "pruned_collections": removed,
        }
    finally:
        await qdrant.close()
        await redis_client.aclose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the collection and Veyra's Redis keys (drops live sessions and trending).",
    )
    parser.add_argument(
        "--prune-keep",
        type=int,
        default=0,
        help="After seeding, delete seeded collections except the N newest (0 = keep all).",
    )
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = APISettings()
    if args.artifacts_dir is not None:
        cfg = cfg.model_copy(update={"artifacts_dir": args.artifacts_dir})
    result = asyncio.run(seed(cfg, force=args.force, prune_keep=args.prune_keep))
    print(json.dumps(result))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
