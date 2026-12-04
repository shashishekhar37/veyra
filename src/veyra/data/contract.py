"""Universal 3-file Parquet data contract and strict temporal splitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

ENTITIES_FILE = "entities.parquet"
ITEMS_FILE = "items.parquet"
EVENTS_FILE = "events.parquet"
TRAIN_FILE = "train.parquet"
VAL_FILE = "val.parquet"
TEST_FILE = "test.parquet"
MANIFEST_FILE = "manifest.json"


class ContractValidationError(ValueError):
    """Raised when a dataset violates Veyra's 3-file Parquet contract."""


class EntityRecord(BaseModel):
    """Single row schema for ``entities.parquet`` (users / customers / accounts)."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    entity_type: str = Field(default="user", min_length=1)
    segment: str = Field(default="standard")
    created_at: int = Field(..., ge=0)
    attributes_json: str = Field(default="{}")


class ItemRecord(BaseModel):
    """Single row schema for ``items.parquet`` (catalog items with content embeddings)."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    created_at: int = Field(..., ge=0)
    content_embedding: list[float] = Field(..., min_length=2)
    popularity_score: float = Field(default=0.0, ge=0.0)
    metadata_json: str = Field(default="{}")


class EventRecord(BaseModel):
    """Single row schema for ``events.parquet`` (timestamped interactions)."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    item_id: str = Field(..., min_length=1)
    event_type: str = Field(..., min_length=1)
    event_value: float = Field(default=1.0, gt=0.0)
    timestamp: int = Field(..., ge=0)
    session_id: str = Field(default="")


class SplitConfig(BaseModel):
    """Configuration for strict chronological train / validation / test splits."""

    model_config = ConfigDict(extra="forbid")

    train_ratio: float = Field(default=0.80, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.10, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.10, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_sum(self) -> SplitConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class DatasetManifest(BaseModel):
    """Metadata summary persisted alongside a validated 3-file Parquet dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    scale: str = "custom"
    num_entities: int
    num_items: int
    num_events: int
    embedding_dim: int
    num_train_events: int = 0
    num_val_events: int = 0
    num_test_events: int = 0
    train_max_timestamp: int = 0
    val_min_timestamp: int = 0
    val_max_timestamp: int = 0
    test_min_timestamp: int = 0
    num_cold_test_items: int = 0
    num_cold_test_entities: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> DatasetManifest:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class SplitResult:
    """Outputs of a strict temporal split."""

    train: pl.DataFrame
    val: pl.DataFrame
    test: pl.DataFrame
    cold_test_items: frozenset[str]
    cold_test_entities: frozenset[str]
    train_max_ts: int
    val_min_ts: int
    val_max_ts: int
    test_min_ts: int


ENTITY_REQUIRED_COLUMNS: dict[str, tuple[type[pl.DataType], ...]] = {
    "entity_id": (pl.String, pl.Utf8),
    "entity_type": (pl.String, pl.Utf8),
    "segment": (pl.String, pl.Utf8),
    "created_at": (pl.Int64, pl.Int32, pl.UInt64),
    "attributes_json": (pl.String, pl.Utf8),
}

ITEM_REQUIRED_COLUMNS: dict[str, tuple[type[pl.DataType], ...]] = {
    "item_id": (pl.String, pl.Utf8),
    "title": (pl.String, pl.Utf8),
    "category": (pl.String, pl.Utf8),
    "tags": (pl.List,),
    "created_at": (pl.Int64, pl.Int32, pl.UInt64),
    "content_embedding": (pl.List, pl.Array),
    "popularity_score": (pl.Float32, pl.Float64),
    "metadata_json": (pl.String, pl.Utf8),
}

EVENT_REQUIRED_COLUMNS: dict[str, tuple[type[pl.DataType], ...]] = {
    "entity_id": (pl.String, pl.Utf8),
    "item_id": (pl.String, pl.Utf8),
    "event_type": (pl.String, pl.Utf8),
    "event_value": (pl.Float32, pl.Float64, pl.Int32, pl.Int64),
    "timestamp": (pl.Int64, pl.Int32, pl.UInt64),
    "session_id": (pl.String, pl.Utf8),
}


def _dtype_matches(dtype: pl.DataType, allowed: tuple[type[pl.DataType], ...]) -> bool:
    return any(dtype == candidate or isinstance(dtype, candidate) for candidate in allowed)


def _validate_schema(
    df_schema: pl.Schema,
    required: dict[str, tuple[type[pl.DataType], ...]],
    table_name: str,
) -> None:
    missing = [col for col in required if col not in df_schema]
    if missing:
        raise ContractValidationError(f"{table_name} missing required columns: {missing}")
    for col, allowed_types in required.items():
        actual = df_schema[col]
        if not _dtype_matches(actual, allowed_types):
            raise ContractValidationError(
                f"{table_name}.{col} has invalid dtype {actual!r}; expected one of {allowed_types}"
            )


class DataContract:
    """Enforces Veyra's universal 3-file Parquet contract using Polars and DuckDB."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)

    @property
    def entities_path(self) -> Path:
        return self.data_dir / ENTITIES_FILE

    @property
    def items_path(self) -> Path:
        return self.data_dir / ITEMS_FILE

    @property
    def events_path(self) -> Path:
        return self.data_dir / EVENTS_FILE

    def validate(self, dataset_name: str = "custom", scale: str = "custom") -> DatasetManifest:
        """Validate all three Parquet files and return a populated DatasetManifest."""
        for path in (self.entities_path, self.items_path, self.events_path):
            if not path.exists():
                raise ContractValidationError(f"Required contract file not found: {path}")

        entities_lf = pl.scan_parquet(self.entities_path)
        items_lf = pl.scan_parquet(self.items_path)
        events_lf = pl.scan_parquet(self.events_path)

        _validate_schema(entities_lf.collect_schema(), ENTITY_REQUIRED_COLUMNS, ENTITIES_FILE)
        _validate_schema(items_lf.collect_schema(), ITEM_REQUIRED_COLUMNS, ITEMS_FILE)
        _validate_schema(events_lf.collect_schema(), EVENT_REQUIRED_COLUMNS, EVENTS_FILE)

        # Validate entities uniqueness & nulls
        entities_stats = entities_lf.select(
            pl.len().alias("n"),
            pl.col("entity_id").null_count().alias("null_ids"),
            pl.col("entity_id").n_unique().alias("unique_ids"),
            pl.col("created_at").null_count().alias("null_ts"),
        ).collect()
        num_entities = int(entities_stats["n"][0])
        if num_entities == 0:
            raise ContractValidationError(f"{ENTITIES_FILE} must contain at least 1 row")
        if int(entities_stats["null_ids"][0]) > 0 or int(entities_stats["null_ts"][0]) > 0:
            raise ContractValidationError(f"{ENTITIES_FILE} contains null entity_id or created_at")
        if int(entities_stats["unique_ids"][0]) != num_entities:
            raise ContractValidationError(f"{ENTITIES_FILE} contains duplicate entity_id values")

        # Validate items uniqueness, nulls, uniform embedding dimension, and finiteness
        items_df = items_lf.select(
            "item_id", "title", "category", "created_at", "content_embedding", "popularity_score"
        ).collect()
        num_items = items_df.height
        if num_items == 0:
            raise ContractValidationError(f"{ITEMS_FILE} must contain at least 1 row")
        if items_df["item_id"].null_count() > 0 or items_df["created_at"].null_count() > 0:
            raise ContractValidationError(f"{ITEMS_FILE} contains null item_id or created_at")
        if items_df["item_id"].n_unique() != num_items:
            raise ContractValidationError(f"{ITEMS_FILE} contains duplicate item_id values")
        if items_df["content_embedding"].null_count() > 0:
            raise ContractValidationError(f"{ITEMS_FILE} contains null content_embedding entries")

        emb_lengths = items_df.select(pl.col("content_embedding").list.len().alias("dim"))
        min_dim = int(emb_lengths["dim"].min())  # type: ignore[arg-type]
        max_dim = int(emb_lengths["dim"].max())  # type: ignore[arg-type]
        if min_dim < 2 or min_dim != max_dim:
            raise ContractValidationError(
                f"{ITEMS_FILE}.content_embedding must have uniform dimension >= 2; "
                f"found min={min_dim}, max={max_dim}"
            )
        embedding_dim = min_dim

        # Check all embedding floats are finite (no NaN / Inf)
        emb_matrix = np.asarray(items_df["content_embedding"].to_list(), dtype=np.float32)
        if not np.isfinite(emb_matrix).all():
            raise ContractValidationError(
                f"{ITEMS_FILE}.content_embedding contains NaN or Inf values"
            )

        # Validate events nulls, positive values, non-negative timestamps
        events_stats = events_lf.select(
            pl.len().alias("n"),
            pl.col("entity_id").null_count().alias("null_eid"),
            pl.col("item_id").null_count().alias("null_iid"),
            pl.col("timestamp").null_count().alias("null_ts"),
            pl.col("timestamp").min().alias("min_ts"),
            pl.col("event_value").min().alias("min_val"),
            pl.col("event_value").is_nan().sum().alias("nan_val"),
        ).collect()
        num_events = int(events_stats["n"][0])
        if num_events == 0:
            raise ContractValidationError(f"{EVENTS_FILE} must contain at least 1 row")
        if (
            int(events_stats["null_eid"][0]) > 0
            or int(events_stats["null_iid"][0]) > 0
            or int(events_stats["null_ts"][0]) > 0
        ):
            raise ContractValidationError(
                f"{EVENTS_FILE} contains null entity_id, item_id, or timestamp"
            )
        if int(events_stats["min_ts"][0]) < 0:
            raise ContractValidationError(f"{EVENTS_FILE} contains negative timestamps")
        if int(events_stats["nan_val"][0]) > 0 or float(events_stats["min_val"][0]) <= 0.0:
            raise ContractValidationError(
                f"{EVENTS_FILE}.event_value must be strictly positive and non-NaN"
            )

        # DuckDB out-of-core referential integrity checks
        con = duckdb.connect(database=":memory:")
        try:
            entities_sql = str(self.entities_path).replace("'", "''")
            items_sql = str(self.items_path).replace("'", "''")
            events_sql = str(self.events_path).replace("'", "''")

            dangling_entities = con.execute(
                f"""
                SELECT COUNT(*) FROM read_parquet('{events_sql}') ev
                LEFT JOIN read_parquet('{entities_sql}') en
                  ON ev.entity_id = en.entity_id
                WHERE en.entity_id IS NULL
                """
            ).fetchone()[0]
            if int(dangling_entities) > 0:
                raise ContractValidationError(
                    f"{EVENTS_FILE} has {dangling_entities} rows referencing unknown entity_id"
                )

            dangling_items = con.execute(
                f"""
                SELECT COUNT(*) FROM read_parquet('{events_sql}') ev
                LEFT JOIN read_parquet('{items_sql}') it
                  ON ev.item_id = it.item_id
                WHERE it.item_id IS NULL
                """
            ).fetchone()[0]
            if int(dangling_items) > 0:
                raise ContractValidationError(
                    f"{EVENTS_FILE} has {dangling_items} rows referencing unknown item_id"
                )
        finally:
            con.close()

        return DatasetManifest(
            dataset_name=dataset_name,
            scale=scale,
            num_entities=num_entities,
            num_items=num_items,
            num_events=num_events,
            embedding_dim=embedding_dim,
        )

    def load_tables(self) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """Load entities, items, and events tables as Polars DataFrames."""
        return (
            pl.read_parquet(self.entities_path),
            pl.read_parquet(self.items_path),
            pl.read_parquet(self.events_path),
        )


class TemporalSplitter:
    """Strict chronological train/val/test splitter preventing any temporal leakage."""

    def __init__(self, config: SplitConfig | None = None) -> None:
        self.config = config or SplitConfig()

    def split(self, events: pl.DataFrame) -> SplitResult:
        """Split events strictly chronologically by timestamp (never randomly)."""
        if events.height < 3:
            raise ContractValidationError(
                f"Need at least 3 events for train/val/test split; got {events.height}"
            )

        sorted_events = events.sort(["timestamp", "entity_id", "item_id"])
        n = sorted_events.height

        train_end_idx = max(1, int(n * self.config.train_ratio))
        val_ratio_cum = self.config.train_ratio + self.config.val_ratio
        val_end_idx = max(train_end_idx + 1, int(n * val_ratio_cum))
        val_end_idx = min(val_end_idx, n - 1)

        train_df = sorted_events.slice(0, train_end_idx)
        val_df = sorted_events.slice(train_end_idx, val_end_idx - train_end_idx)
        test_df = sorted_events.slice(val_end_idx, n - val_end_idx)

        train_max_ts = int(train_df["timestamp"].max())  # type: ignore[arg-type]
        val_min_ts = int(val_df["timestamp"].min())  # type: ignore[arg-type]
        val_max_ts = int(val_df["timestamp"].max())  # type: ignore[arg-type]
        test_min_ts = int(test_df["timestamp"].min())  # type: ignore[arg-type]

        if train_max_ts > val_min_ts or val_max_ts > test_min_ts:
            raise ContractValidationError("Temporal split invariant violated")

        train_items = set(train_df["item_id"].unique().to_list())
        test_items = set(test_df["item_id"].unique().to_list())
        cold_test_items = frozenset(test_items - train_items)

        train_entities = set(train_df["entity_id"].unique().to_list())
        test_entities = set(test_df["entity_id"].unique().to_list())
        cold_test_entities = frozenset(test_entities - train_entities)

        return SplitResult(
            train=train_df,
            val=val_df,
            test=test_df,
            cold_test_items=cold_test_items,
            cold_test_entities=cold_test_entities,
            train_max_ts=train_max_ts,
            val_min_ts=val_min_ts,
            val_max_ts=val_max_ts,
            test_min_ts=test_min_ts,
        )

    def split_and_save(
        self,
        data_dir: str | Path,
        manifest: DatasetManifest,
    ) -> tuple[SplitResult, DatasetManifest]:
        """Run strict temporal split on ``events.parquet`` and persist split files + manifest."""
        out_dir = Path(data_dir)
        events = pl.read_parquet(out_dir / EVENTS_FILE)
        result = self.split(events)

        result.train.write_parquet(out_dir / TRAIN_FILE)
        result.val.write_parquet(out_dir / VAL_FILE)
        result.test.write_parquet(out_dir / TEST_FILE)

        updated = manifest.model_copy(
            update={
                "num_train_events": result.train.height,
                "num_val_events": result.val.height,
                "num_test_events": result.test.height,
                "train_max_timestamp": result.train_max_ts,
                "val_min_timestamp": result.val_min_ts,
                "val_max_timestamp": result.val_max_ts,
                "test_min_timestamp": result.test_min_ts,
                "num_cold_test_items": len(result.cold_test_items),
                "num_cold_test_entities": len(result.cold_test_entities),
            }
        )
        updated.save(out_dir / MANIFEST_FILE)

        # Persist cold-start metadata JSON for reproducible evaluation
        cold_meta = {
            "cold_test_items": sorted(result.cold_test_items),
            "cold_test_entities": sorted(result.cold_test_entities),
        }
        (out_dir / "cold_slices.json").write_text(
            json.dumps(cold_meta, indent=2), encoding="utf-8"
        )
        return result, updated
