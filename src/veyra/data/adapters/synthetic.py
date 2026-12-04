"""Instant offline synthetic enterprise customer & catalog dataset adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from veyra.data.adapters.base import DatasetAdapter, l2_normalize_rows
from veyra.data.contract import (
    ENTITIES_FILE,
    EVENTS_FILE,
    ITEMS_FILE,
    DatasetManifest,
    SplitConfig,
)

SYNTHETIC_CATEGORIES = [
    "electronics",
    "home_living",
    "apparel",
    "beauty",
    "sports_outdoors",
    "books_media",
    "grocery_gourmet",
    "toys_games",
    "automotive",
    "office_supplies",
]

SYNTHETIC_SEGMENTS = ["enterprise", "prosumer", "standard", "new_signup"]
SYNTHETIC_EVENT_TYPES = ("view", "click", "add_to_cart", "purchase")
SYNTHETIC_EVENT_WEIGHTS = (1.0, 2.0, 3.5, 5.0)


class SyntheticCustomerAdapter(DatasetAdapter):
    """Generates a realistic enterprise customer/catalog dataset 100% offline in seconds."""

    dataset_name = "synthetic-customer"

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
        num_entities: int = 2500,
        num_items: int = 1200,
        num_events: int = 60_000,
        cold_item_fraction: float = 0.12,
        cold_entity_fraction: float = 0.08,
    ) -> DatasetManifest:
        del raw_dir
        if scale == "production" and num_events == 60_000:
            num_entities = 10_000
            num_items = 5_000
            num_events = 250_000
        if max_events is not None:
            num_events = min(num_events, max_events)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)

        num_clusters = len(SYNTHETIC_CATEGORIES)
        cluster_centers = l2_normalize_rows(
            rng.normal(0.0, 1.0, size=(num_clusters, embedding_dim)).astype(np.float32)
        )

        base_ts = 1_700_000_000
        timeline_span = 90 * 86_400

        num_cold_items = max(10, int(num_items * cold_item_fraction))
        num_warm_items = num_items - num_cold_items

        item_clusters = rng.integers(0, num_clusters, size=num_items)
        item_embeddings = l2_normalize_rows(
            cluster_centers[item_clusters]
            + rng.normal(0.0, 0.35, size=(num_items, embedding_dim)).astype(np.float32)
        )

        cold_launch_ts = base_ts + int(timeline_span * 0.88)
        item_created_at = np.empty(num_items, dtype=np.int64)
        item_created_at[:num_warm_items] = rng.integers(
            base_ts - 60 * 86_400, base_ts + int(timeline_span * 0.30), size=num_warm_items
        )
        item_created_at[num_warm_items:] = rng.integers(
            cold_launch_ts, base_ts + int(timeline_span * 0.96), size=num_cold_items
        )

        item_ids = [f"sku_{i:05d}" for i in range(num_items)]
        item_categories = [SYNTHETIC_CATEGORIES[c] for c in item_clusters]
        item_titles = [
            f"{SYNTHETIC_CATEGORIES[c].replace('_', ' ').title()} Product {i:04d}"
            for i, c in enumerate(item_clusters)
        ]
        item_tags = [
            [
                SYNTHETIC_CATEGORIES[c],
                "new_arrival" if i >= num_warm_items else "core_catalog",
                f"tier_{i % 4}",
            ]
            for i, c in enumerate(item_clusters)
        ]
        item_metadata = [
            json.dumps(
                {
                    "price_usd": round(float(rng.uniform(9.99, 249.99)), 2),
                    "is_new_launch": bool(i >= num_warm_items),
                }
            )
            for i in range(num_items)
        ]

        num_cold_entities = max(5, int(num_entities * cold_entity_fraction))
        num_warm_entities = num_entities - num_cold_entities

        entity_primary_cluster = rng.integers(0, num_clusters, size=num_entities)
        cluster_offset = rng.integers(1, num_clusters, size=num_entities)
        entity_secondary_cluster = (entity_primary_cluster + cluster_offset) % num_clusters
        entity_prefs = l2_normalize_rows(
            0.72 * cluster_centers[entity_primary_cluster]
            + 0.28 * cluster_centers[entity_secondary_cluster]
            + rng.normal(0.0, 0.15, size=(num_entities, embedding_dim)).astype(np.float32)
        )

        entity_ids = [f"cust_{i:05d}" for i in range(num_entities)]
        entity_segments = [
            "new_signup" if i >= num_warm_entities else SYNTHETIC_SEGMENTS[i % 3]
            for i in range(num_entities)
        ]
        entity_created_at = np.empty(num_entities, dtype=np.int64)
        entity_created_at[:num_warm_entities] = rng.integers(
            base_ts - 180 * 86_400, base_ts, size=num_warm_entities
        )
        entity_created_at[num_warm_entities:] = rng.integers(
            cold_launch_ts, base_ts + int(timeline_span * 0.97), size=num_cold_entities
        )
        entity_attrs = [
            json.dumps({"primary_category": SYNTHETIC_CATEGORIES[entity_primary_cluster[i]]})
            for i in range(num_entities)
        ]

        n_early = int(num_events * 0.85)
        n_late = num_events - n_early

        warm_pop_bias = rng.pareto(1.8, size=num_warm_items).astype(np.float32)
        warm_pop_bias = np.log1p(warm_pop_bias) * 0.25

        def _sample_events(
            ent_indices: np.ndarray,
            candidate_item_indices: np.ndarray,
            ts_min: int,
            ts_max: int,
            pop_bonus: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            n_ev = ent_indices.shape[0]
            cand_embs = item_embeddings[candidate_item_indices]
            chosen_items = np.empty(n_ev, dtype=np.int64)

            chunk_size = 2000
            for start in range(0, n_ev, chunk_size):
                end = min(start + chunk_size, n_ev)
                e_batch = ent_indices[start:end]
                logits = (entity_prefs[e_batch] @ cand_embs.T) * 5.0 + pop_bonus[None, :]
                gumbel = -np.log(
                    -np.log(np.clip(rng.uniform(size=logits.shape), 1e-7, 1.0 - 1e-7))
                )
                best_local = np.argmax(logits + gumbel, axis=1)
                chosen_items[start:end] = candidate_item_indices[best_local]

            timestamps = rng.integers(ts_min, ts_max, size=n_ev, dtype=np.int64)
            type_idx = rng.choice(
                len(SYNTHETIC_EVENT_TYPES), size=n_ev, p=[0.55, 0.25, 0.12, 0.08]
            )
            ev_types = np.array([SYNTHETIC_EVENT_TYPES[i] for i in type_idx])
            ev_vals = np.array([SYNTHETIC_EVENT_WEIGHTS[i] for i in type_idx], dtype=np.float32)
            return ent_indices, chosen_items, timestamps, ev_types, ev_vals

        early_ent = rng.integers(0, num_warm_entities, size=n_early)
        warm_item_idx = np.arange(num_warm_items, dtype=np.int64)
        e1, i1, t1, et1, ev1 = _sample_events(
            early_ent,
            warm_item_idx,
            base_ts,
            cold_launch_ts - 1,
            warm_pop_bias,
        )

        n_late_cold_ent = int(n_late * 0.25)
        late_ent = np.concatenate(
            [
                rng.integers(0, num_warm_entities, size=n_late - n_late_cold_ent),
                rng.integers(num_warm_entities, num_entities, size=n_late_cold_ent),
            ]
        )
        rng.shuffle(late_ent)

        n_late_cold_items = int(n_late * 0.45)
        cold_item_idx = np.arange(num_warm_items, num_items, dtype=np.int64)
        cold_pop_bias = np.zeros(num_cold_items, dtype=np.float32)

        e2a, i2a, t2a, et2a, ev2a = _sample_events(
            late_ent[:n_late_cold_items],
            cold_item_idx,
            cold_launch_ts + 60,
            base_ts + timeline_span,
            cold_pop_bias,
        )
        e2b, i2b, t2b, et2b, ev2b = _sample_events(
            late_ent[n_late_cold_items:],
            warm_item_idx,
            cold_launch_ts + 60,
            base_ts + timeline_span,
            warm_pop_bias,
        )

        all_e = np.concatenate([e1, e2a, e2b])
        all_i = np.concatenate([i1, i2a, i2b])
        all_t = np.concatenate([t1, t2a, t2b])
        all_et = np.concatenate([et1, et2a, et2b])
        all_ev = np.concatenate([ev1, ev2a, ev2b])

        counts = np.bincount(i1, minlength=num_items).astype(np.float32)
        pop_scores = np.log1p(counts)
        if pop_scores.max() > 0:
            pop_scores = pop_scores / pop_scores.max()

        entities_df = pl.DataFrame(
            {
                "entity_id": entity_ids,
                "entity_type": ["customer"] * num_entities,
                "segment": entity_segments,
                "created_at": entity_created_at.tolist(),
                "attributes_json": entity_attrs,
            }
        )
        items_df = pl.DataFrame(
            {
                "item_id": item_ids,
                "title": item_titles,
                "category": item_categories,
                "tags": item_tags,
                "created_at": item_created_at.tolist(),
                "content_embedding": item_embeddings.tolist(),
                "popularity_score": pop_scores.tolist(),
                "metadata_json": item_metadata,
            }
        ).with_columns(
            pl.col("content_embedding").cast(pl.List(pl.Float32)),
            pl.col("popularity_score").cast(pl.Float32),
        )

        day_buckets = (all_t - base_ts) // 86_400
        session_ids = [f"sess_{int(e)}_{int(d)}" for e, d in zip(all_e, day_buckets, strict=True)]

        events_df = pl.DataFrame(
            {
                "entity_id": [entity_ids[int(idx)] for idx in all_e],
                "item_id": [item_ids[int(idx)] for idx in all_i],
                "event_type": all_et.tolist(),
                "event_value": all_ev.tolist(),
                "timestamp": all_t.tolist(),
                "session_id": session_ids,
            }
        ).with_columns(
            pl.col("event_value").cast(pl.Float32),
            pl.col("timestamp").cast(pl.Int64),
        )

        entities_df.write_parquet(out_dir / ENTITIES_FILE)
        items_df.write_parquet(out_dir / ITEMS_FILE)
        events_df.write_parquet(out_dir / EVENTS_FILE)

        return self.finalize_contract(out_dir, scale=scale, split_config=split_config)
