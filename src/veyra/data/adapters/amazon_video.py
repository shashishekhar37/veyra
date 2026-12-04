"""UCSD Amazon Reviews 2023 adapter (metadata + reviews) for text-rich cold-start benchmarking.

The ``amazon-video`` name is historical: ``dev`` scale downloads the ``Digital_Music``
category and ``production`` scale downloads ``Movies_and_TV``.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from veyra.data.adapters.base import DatasetAdapter, build_text_embeddings, download_file
from veyra.data.contract import (
    ENTITIES_FILE,
    EVENTS_FILE,
    ITEMS_FILE,
    DatasetManifest,
    SplitConfig,
)

# Public zero-auth UCSD McAuley Lab Amazon Reviews 2023 endpoints
# dev: Digital_Music (~38MB total, < 20s CPU prep); production: Movies_and_TV
AMAZON_VIDEO_URLS: dict[str, dict[str, str]] = {
    "dev": {
        "reviews": (
            "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
            "raw/review_categories/Digital_Music.jsonl.gz"
        ),
        "meta": (
            "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
            "raw/meta_categories/meta_Digital_Music.jsonl.gz"
        ),
    },
    "production": {
        "reviews": (
            "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
            "raw/review_categories/Movies_and_TV.jsonl.gz"
        ),
        "meta": (
            "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
            "raw/meta_categories/meta_Movies_and_TV.jsonl.gz"
        ),
    },
}


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    yield obj
            except json.JSONDecodeError:
                continue


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [_flatten_text(v) for v in value]
        return " ".join(p for p in parts if p)
    if isinstance(value, dict):
        parts = [f"{k}: {_flatten_text(v)}" for k, v in value.items()]
        return " ".join(p for p in parts if p)
    return str(value)


def _find_amazon_files(raw_dir: Path) -> tuple[Path, Path]:
    """Locate review and metadata JSONL(.gz) files inside a raw directory."""
    meta_candidates = [
        p
        for p in sorted(raw_dir.iterdir())
        if p.is_file()
        and "meta" in p.name.lower()
        and (p.name.endswith(".json") or p.name.endswith(".jsonl") or p.name.endswith(".gz"))
    ]
    review_candidates = [
        p
        for p in sorted(raw_dir.iterdir())
        if p.is_file()
        and "meta" not in p.name.lower()
        and (p.name.endswith(".json") or p.name.endswith(".jsonl") or p.name.endswith(".gz"))
    ]
    if not meta_candidates or not review_candidates:
        raise FileNotFoundError(
            f"Expected both reviews and meta_* JSONL(.gz) files in {raw_dir}; "
            f"found reviews={len(review_candidates)}, meta={len(meta_candidates)}"
        )
    return review_candidates[0], meta_candidates[0]


class AmazonVideoAdapter(DatasetAdapter):
    """Adapter for UCSD Amazon Reviews (supports both 2018 and 2023 UCSD JSONL schemas)."""

    dataset_name = "amazon-video"

    def prepare(
        self,
        output_dir: str | Path,
        *,
        scale: str = "dev",
        raw_dir: str | Path | None = None,
        embedding_dim: int = 64,
        max_events: int | None = None,
        split_config: SplitConfig | None = None,
        seed: int = 42,
    ) -> DatasetManifest:
        if scale not in ("dev", "production"):
            raise ValueError(f"Unsupported Amazon Video scale: {scale!r}")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if raw_dir is not None:
            reviews_path, meta_path = _find_amazon_files(Path(raw_dir))
        else:
            cache_root = out_dir / "_raw_cache"
            urls = AMAZON_VIDEO_URLS[scale]
            reviews_path = download_file(
                urls["reviews"], cache_root / urls["reviews"].rsplit("/", 1)[-1]
            )
            meta_path = download_file(urls["meta"], cache_root / urls["meta"].rsplit("/", 1)[-1])

        default_cap = 80_000 if scale == "dev" else None
        max_items = 8_000 if (scale == "dev" and raw_dir is None) else None
        return self.prepare_from_files(
            reviews_path=reviews_path,
            meta_path=meta_path,
            output_dir=out_dir,
            scale=scale,
            embedding_dim=embedding_dim,
            max_events=max_events if max_events is not None else default_cap,
            max_items=max_items,
            split_config=split_config,
            seed=seed,
        )

    def prepare_from_files(
        self,
        reviews_path: str | Path,
        meta_path: str | Path,
        output_dir: str | Path,
        *,
        scale: str = "dev",
        embedding_dim: int = 64,
        min_rating: float = 3.0,
        max_events: int | None = None,
        max_items: int | None = None,
        split_config: SplitConfig | None = None,
        seed: int = 42,
    ) -> DatasetManifest:
        """Convert Amazon reviews + metadata JSONL(.gz) into Veyra's 3-file contract."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Parse item metadata (supports both UCSD 2018 & 2023 field names)
        meta_by_asin: dict[str, dict[str, Any]] = {}
        for row in _iter_jsonl(Path(meta_path)):
            asin = str(row.get("parent_asin") or row.get("asin") or "").strip()
            if not asin or asin in meta_by_asin:
                continue
            title = _flatten_text(row.get("title")) or f"Amazon item {asin}"
            raw_cats = row.get("categories") or row.get("category") or []
            if isinstance(raw_cats, list):
                tags = [str(c).strip() for c in raw_cats if str(c).strip()][:8]
            else:
                tags = [str(raw_cats).strip()] if str(raw_cats).strip() else []
            main_cat = (
                _flatten_text(row.get("main_category"))
                or (tags[-1] if tags else "Uncategorized")
            )
            features = _flatten_text(row.get("features") or row.get("feature"))
            description = _flatten_text(row.get("description"))
            brand = _flatten_text(row.get("store") or row.get("brand"))
            details = _flatten_text(row.get("details"))

            rich_text = " ".join(
                part
                for part in (title, main_cat, " ".join(tags), brand, features, description, details)
                if part
            )
            meta_by_asin[asin] = {
                "item_id": f"asin_{asin}",
                "title": title[:240],
                "category": main_cat[:80] or "Uncategorized",
                "tags": tags if tags else [main_cat[:80] or "Uncategorized"],
                "rich_text": rich_text,
                "metadata_json": json.dumps(
                    {"asin": asin, "brand": brand[:80], "has_description": bool(description)}
                ),
            }

        # 2. Parse timestamped reviews (supports both UCSD 2018 & 2023 schemas)
        ev_entities: list[str] = []
        ev_items: list[str] = []
        ev_types: list[str] = []
        ev_vals: list[float] = []
        ev_ts: list[int] = []

        for row in _iter_jsonl(Path(reviews_path)):
            rating_raw = row.get("rating", row.get("overall"))
            if rating_raw is None:
                continue
            rating = float(rating_raw)
            if rating < min_rating:
                continue

            uid = str(row.get("user_id") or row.get("reviewerID") or "").strip()
            asin = str(row.get("parent_asin") or row.get("asin") or "").strip()
            ts_raw = row.get("timestamp", row.get("unixReviewTime"))
            if not uid or not asin or ts_raw is None:
                continue

            ts_int = int(ts_raw)
            if ts_int > 10_000_000_000:
                ts_int = ts_int // 1000  # Convert ms -> epoch seconds
            if ts_int < 0:
                continue

            if asin not in meta_by_asin:
                # Synthesize minimal catalog record for reviewed items missing from meta file
                summary = _flatten_text(row.get("title") or row.get("summary"))
                meta_by_asin[asin] = {
                    "item_id": f"asin_{asin}",
                    "title": summary[:240] or f"Amazon item {asin}",
                    "category": "Uncategorized",
                    "tags": ["Uncategorized"],
                    "rich_text": f"Amazon item {asin} {summary}",
                    "metadata_json": json.dumps({"asin": asin, "meta_missing": True}),
                }

            ev_entities.append(f"amz_{uid}")
            ev_items.append(f"asin_{asin}")
            ev_types.append("review_positive" if rating >= 4.0 else "review")
            ev_vals.append(rating)
            ev_ts.append(ts_int)

        if not ev_entities:
            raise ValueError(f"No valid positive review events parsed from {reviews_path}")

        events_df = pl.DataFrame(
            {
                "entity_id": ev_entities,
                "item_id": ev_items,
                "event_type": ev_types,
                "event_value": ev_vals,
                "timestamp": ev_ts,
            }
        ).with_columns(
            pl.col("event_value").cast(pl.Float32),
            pl.col("timestamp").cast(pl.Int64),
        )
        events_df = events_df.with_columns(
            (
                pl.lit("sess_")
                + pl.col("entity_id")
                + pl.lit("_")
                + (pl.col("timestamp") // 86_400).cast(pl.String)
            ).alias("session_id")
        ).sort("timestamp")

        if max_events is not None and events_df.height > max_events:
            events_df = events_df.slice(0, max_events)

        if max_items is not None:
            # Keep active items + newest cold-start tail items so dev laptop runs stay < 60s
            item_freq = events_df.group_by("item_id").agg(
                pl.len().alias("cnt"),
                pl.col("timestamp").max().alias("last_ts"),
            )
            n_top = max(1, int(max_items * 0.85))
            n_recent = max(1, max_items - n_top)
            top_ids = set(
                item_freq.sort("cnt", descending=True).head(n_top)["item_id"].to_list()
            )
            recent_ids = set(
                item_freq.sort("last_ts", descending=True).head(n_recent)["item_id"].to_list()
            )
            keep_ids = top_ids | recent_ids
            events_df = events_df.filter(pl.col("item_id").is_in(list(keep_ids)))
            meta_by_asin = {
                k: v for k, v in meta_by_asin.items() if v["item_id"] in keep_ids
            }

        events_df.write_parquet(out_dir / EVENTS_FILE)

        # 3. Build entities.parquet
        ent_df = (
            events_df.group_by("entity_id")
            .agg(
                pl.len().alias("cnt"),
                pl.col("timestamp").min().alias("created_at"),
            )
            .with_columns(
                pl.lit("viewer").alias("entity_type"),
                pl.when(pl.col("cnt") >= 20)
                .then(pl.lit("binge_viewer"))
                .when(pl.col("cnt") >= 5)
                .then(pl.lit("regular"))
                .otherwise(pl.lit("casual"))
                .alias("segment"),
                pl.lit('{"source": "amazon_prime_video"}').alias("attributes_json"),
            )
            .select("entity_id", "entity_type", "segment", "created_at", "attributes_json")
        )
        ent_df.write_parquet(out_dir / ENTITIES_FILE)

        # 4. Build items.parquet with text-rich TF-IDF+SVD content embeddings
        item_stats = events_df.group_by("item_id").agg(
            pl.len().alias("cnt"),
            pl.col("timestamp").min().alias("first_ts"),
        )
        default_ts = int(events_df["timestamp"].min())  # type: ignore[arg-type]

        ordered_meta = list(meta_by_asin.values())
        embeddings = build_text_embeddings(
            [m["rich_text"] for m in ordered_meta],
            embedding_dim=embedding_dim,
            seed=seed,
        )

        items_base = pl.DataFrame(
            {
                "item_id": [m["item_id"] for m in ordered_meta],
                "title": [m["title"] for m in ordered_meta],
                "category": [m["category"] for m in ordered_meta],
                "tags": [m["tags"] for m in ordered_meta],
                "content_embedding": embeddings.tolist(),
                "metadata_json": [m["metadata_json"] for m in ordered_meta],
            }
        ).join(item_stats, on="item_id", how="left")

        max_log_cnt = float(np.log1p(items_base["cnt"].fill_null(0).max() or 1))
        items_df = (
            items_base.with_columns(
                pl.col("first_ts").fill_null(default_ts).cast(pl.Int64).alias("created_at"),
                (pl.col("cnt").fill_null(0).cast(pl.Float64).log1p() / max(max_log_cnt, 1e-6))
                .cast(pl.Float32)
                .alias("popularity_score"),
                pl.col("content_embedding").cast(pl.List(pl.Float32)),
            )
            .select(
                "item_id",
                "title",
                "category",
                "tags",
                "created_at",
                "content_embedding",
                "popularity_score",
                "metadata_json",
            )
        )
        items_df.write_parquet(out_dir / ITEMS_FILE)

        return self.finalize_contract(out_dir, scale=scale, split_config=split_config)
