"""Quickstart live smoke test exercising /health, /recommend/{entity_id}, and /feedback."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import httpx

from services.api.config import APISettings
from services.api.main import create_app


async def run_smoke(artifacts_dir: Path, entity_id: str = "cust_00001") -> None:
    settings = APISettings(
        artifacts_dir=artifacts_dir,
        use_local_stores=True,
        timeout_ms=50.0,
        stream_worker_enabled=True,
        stream_poll_ms=25,
    )
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://local") as client:
            health = (await client.get("/health")).json()
            rec = (await client.get(f"/recommend/{entity_id}?k=20")).json()
            top_item = rec["items"][0]["item_id"]
            fb = (
                await client.post(
                    "/feedback",
                    json={
                        "entity_id": entity_id,
                        "item_id": top_item,
                        "event_type": "click",
                        "event_value": 2.0,
                        "session_id": "quickstart_sess",
                    },
                )
            ).json()
            print(
                f"[quickstart] Health={health['status']} ({health['num_items']} items) | "
                f"/recommend/{entity_id} -> {len(rec['items'])} items in {rec['latency_ms']:.2f}ms "
                f"(fallback={rec['fallback_used']}) | "
                f"/feedback -> {fb['status']} ({fb['stream_key']})"
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Veyra quickstart API smoke test.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--entity-id", type=str, default="cust_00001")
    args = parser.parse_args(argv)
    asyncio.run(run_smoke(args.artifacts_dir, entity_id=args.entity_id))


if __name__ == "__main__":
    main()
