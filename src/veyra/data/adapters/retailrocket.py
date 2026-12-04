"""RetailRocket e-commerce clickstream (view / addtocart / transaction) adapter."""

from __future__ import annotations

import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path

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

# Standard implicit feedback weights for RetailRocket funnel actions
RETAILROCKET_EVENT_WEIGHTS: dict[str, float] = {
    "view": 1.0,
    "addtocart": 3.0,
    "transaction": 5.0,
}

DEFAULT_RETAILROCKET_ARCHIVE_URL = (
    "https://github.com/diego-c/retailrocket-dataset/archive/refs/heads/master.zip"
)


class RetailRocketAdapter(DatasetAdapter):
    """Converts RetailRocket e-commerce clickstream CSVs into Veyra's 3-file Parquet contract."""

    dataset_name = "retailrocket"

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
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if raw_dir is not None:
            src_dir = Path(raw_dir)
        else:
            cache_root = out_dir / "_raw_cache"
            url = os.environ.get("VEYRA_RETAILROCKET_URL", DEFAULT_RETAILROCKET_ARCHIVE_URL)
            zip_path = download_file(url, cache_root / "retailrocket.zip")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(cache_root)
            events_matches = list(cache_root.rglob("events.csv"))
            if not events_matches:
                raise FileNotFoundError(
                    f"Could not find events.csv inside downloaded archive from {url}. "
                    "Pass --raw-dir pointing to a directory containing RetailRocket CSV files "
                    "(events.csv, item_properties_part1.csv, category_tree.csv)."
                )
            src_dir = events_matches[0].parent

        default_cap = 200_000 if scale == "dev" else None
        return self.prepare_from_csv_dir(
            src_dir,
            out_dir,
            scale=scale,
            embedding_dim=embedding_dim,
            max_events=max_events if max_events is not None else default_cap,
            split_config=split_config,
            seed=seed,
        )

    def prepare_from_csv_dir(
        self,
        csv_dir: str | Path,
        output_dir: str | Path,
        *,
        scale: str = "dev",
        embedding_dim: int = 64,
        max_events: int | None = None,
        split_config: SplitConfig | None = None,
        seed: int = 42,
    ) -> DatasetManifest:
        """Convert RetailRocket events, item properties, and category tree CSVs."""
        src_dir = Path(csv_dir)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        events_csv = src_dir / "events.csv"
        if not events_csv.exists():
            raise FileNotFoundError(f"RetailRocket events.csv not found in {src_dir}")

        # 1. Load & normalize clickstream events (view / addtocart / transaction)
        raw_events = pl.read_csv(events_csv, infer_schema_length=2000)
        raw_events = raw_events.select(
            pl.col("timestamp").cast(pl.Int64),
            pl.col("visitorid").cast(pl.String),
            pl.col("event").cast(pl.String).str.to_lowercase(),
            pl.col("itemid").cast(pl.String),
        ).filter(pl.col("event").is_in(list(RETAILROCKET_EVENT_WEIGHTS.keys())))

        # Convert millisecond timestamps to epoch seconds when needed
        events_df = (
            raw_events.with_columns(
                (pl.lit("visitor_") + pl.col("visitorid")).alias("entity_id"),
                (pl.lit("rr_item_") + pl.col("itemid")).alias("item_id"),
                pl.col("event").alias("event_type"),
                pl.when(pl.col("event") == "transaction")
                .then(pl.lit(RETAILROCKET_EVENT_WEIGHTS["transaction"]))
                .when(pl.col("event") == "addtocart")
                .then(pl.lit(RETAILROCKET_EVENT_WEIGHTS["addtocart"]))
                .otherwise(pl.lit(RETAILROCKET_EVENT_WEIGHTS["view"]))
                .cast(pl.Float32)
                .alias("event_value"),
                pl.when(pl.col("timestamp") > 10_000_000_000)
                .then(pl.col("timestamp") // 1000)
                .otherwise(pl.col("timestamp"))
                .cast(pl.Int64)
                .alias("timestamp"),
            )
            .sort(["timestamp", "entity_id", "item_id"])
            .select("entity_id", "item_id", "event_type", "event_value", "timestamp")
        )

        if max_events is not None and events_df.height > max_events:
            events_df = events_df.slice(0, max_events)

        # Build 30-minute inactivity sessions per visitor
        events_df = (
            events_df.sort(["entity_id", "timestamp"])
            .with_columns(
                (
                    (pl.col("timestamp") - pl.col("timestamp").shift(1).over("entity_id"))
                    .fill_null(0)
                    > 1800
                )
                .cast(pl.Int64)
                .cum_sum()
                .over("entity_id")
                .alias("_sess_num")
            )
            .with_columns(
                (
                    pl.lit("rr_sess_")
                    + pl.col("entity_id")
                    + pl.lit("_")
                    + pl.col("_sess_num").cast(pl.String)
                ).alias("session_id")
            )
            .drop("_sess_num")
            .sort(["timestamp", "entity_id", "item_id"])
        )
        events_df.write_parquet(out_dir / EVENTS_FILE)

        # 2. Build entities.parquet from clickstream funnel activity
        entities_df = (
            events_df.group_by("entity_id")
            .agg(
                pl.len().alias("cnt"),
                (pl.col("event_type") == "transaction").sum().alias("tx_cnt"),
                (pl.col("event_type") == "addtocart").sum().alias("cart_cnt"),
                pl.col("timestamp").min().alias("created_at"),
            )
            .with_columns(
                pl.lit("customer").alias("entity_type"),
                pl.when(pl.col("tx_cnt") > 0)
                .then(pl.lit("buyer"))
                .when(pl.col("cart_cnt") > 0)
                .then(pl.lit("cart_abandoner"))
                .otherwise(pl.lit("browser"))
                .alias("segment"),
                pl.lit('{"source": "retailrocket"}').alias("attributes_json"),
            )
            .select("entity_id", "entity_type", "segment", "created_at", "attributes_json")
        )
        entities_df.write_parquet(out_dir / ENTITIES_FILE)

        # 3. Parse optional category_tree.csv for category lineage tags
        parent_map: dict[str, str] = {}
        cat_tree_csv = src_dir / "category_tree.csv"
        if cat_tree_csv.exists():
            cat_df = pl.read_csv(cat_tree_csv, infer_schema_length=1000)
            for cid, pid in zip(
                cat_df["categoryid"].cast(pl.String).to_list(),
                cat_df["parentid"].cast(pl.String).to_list(),
                strict=True,
            ):
                if cid and pid is not None and pid != "None":
                    parent_map[cid] = pid

        def _lineage(cat_id: str) -> list[str]:
            chain = [f"cat_{cat_id}"]
            cur = cat_id
            for _ in range(5):
                parent = parent_map.get(cur)
                if not parent or f"cat_{parent}" in chain:
                    break
                chain.append(f"cat_{parent}")
                cur = parent
            return chain

        # 4. Aggregate optional item_properties_part*.csv into item categories + rich text tokens
        item_categories: dict[str, str] = {}
        item_prop_tokens: dict[str, list[str]] = defaultdict(list)
        item_first_prop_ts: dict[str, int] = {}

        prop_files = sorted(src_dir.glob("item_properties*.csv"))
        for prop_file in prop_files:
            prop_df = pl.read_csv(prop_file, infer_schema_length=2000)
            for ts_raw, raw_iid, prop_name, prop_val in zip(
                prop_df["timestamp"].cast(pl.Int64).to_list(),
                prop_df["itemid"].cast(pl.String).to_list(),
                prop_df["property"].cast(pl.String).to_list(),
                prop_df["value"].cast(pl.String).to_list(),
                strict=True,
            ):
                iid = f"rr_item_{raw_iid}"
                ts_sec = int(ts_raw // 1000) if ts_raw > 10_000_000_000 else int(ts_raw)
                prev_ts = item_first_prop_ts.get(iid)
                if prev_ts is None or ts_sec < prev_ts:
                    item_first_prop_ts[iid] = ts_sec

                if prop_name == "categoryid" and prop_val:
                    item_categories[iid] = str(prop_val).strip()
                elif prop_name and prop_val and len(item_prop_tokens[iid]) < 24:
                    item_prop_tokens[iid].append(f"p{prop_name}_{str(prop_val)[:24]}")

        # Union all items observed in events and properties (retaining cold-start items)
        event_item_ids = set(events_df["item_id"].unique().to_list())
        all_item_ids = sorted(
            event_item_ids | set(item_categories.keys()) | set(item_prop_tokens.keys())
        )

        item_stats = events_df.group_by("item_id").agg(
            pl.len().alias("cnt"),
            pl.col("timestamp").min().alias("first_ts"),
        )
        default_ts = int(events_df["timestamp"].min()) if events_df.height > 0 else 1_430_000_000  # type: ignore[arg-type]

        titles: list[str] = []
        categories: list[str] = []
        tags_list: list[list[str]] = []
        texts: list[str] = []
        meta_jsons: list[str] = []

        for iid in all_item_ids:
            raw_cat = item_categories.get(iid)
            if raw_cat:
                chain = _lineage(raw_cat)
                cat_label = chain[0]
            else:
                chain = ["cat_unknown"]
                cat_label = "cat_unknown"

            props = item_prop_tokens.get(iid, [])
            title = f"Product {iid.removeprefix('rr_item_')} ({cat_label})"
            titles.append(title)
            categories.append(cat_label)
            tags_list.append(chain + props[:4])
            texts.append(" ".join([title, *chain, *props]))
            meta_jsons.append(
                json.dumps({"category_lineage": chain, "num_properties": len(props)})
            )

        embeddings = build_text_embeddings(texts, embedding_dim=embedding_dim, seed=seed)

        items_base = pl.DataFrame(
            {
                "item_id": all_item_ids,
                "title": titles,
                "category": categories,
                "tags": tags_list,
                "prop_created_at": [
                    item_first_prop_ts.get(iid, default_ts) for iid in all_item_ids
                ],
                "content_embedding": embeddings.tolist(),
                "metadata_json": meta_jsons,
            }
        ).join(item_stats, on="item_id", how="left")

        max_log_cnt = float(np.log1p(items_base["cnt"].fill_null(0).max() or 1))
        items_df = (
            items_base.with_columns(
                pl.min_horizontal(
                    pl.col("prop_created_at").cast(pl.Int64),
                    pl.col("first_ts").fill_null(pl.col("prop_created_at")).cast(pl.Int64),
                ).alias("created_at"),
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
