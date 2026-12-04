"""Tests for Veyra's universal 3-file Parquet data contract, adapters, and temporal splits."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl
import pytest

from veyra.data.adapters import (
    ADAPTER_REGISTRY,
    AmazonVideoAdapter,
    MovieLensAdapter,
    RetailRocketAdapter,
)
from veyra.data.contract import (
    ENTITIES_FILE,
    EVENTS_FILE,
    ITEMS_FILE,
    TEST_FILE,
    TRAIN_FILE,
    VAL_FILE,
    ContractValidationError,
    DataContract,
    DatasetManifest,
    SplitConfig,
    TemporalSplitter,
)
from veyra.data.download import (
    main as download_main,
)
from veyra.data.download import (
    prepare_movielens_from_csv_dir,
    prepare_synthetic_customer,
)


def _assert_strict_temporal_invariants(out_dir: Path, manifest: DatasetManifest) -> None:
    assert manifest.train_max_timestamp <= manifest.val_min_timestamp
    assert manifest.val_max_timestamp <= manifest.test_min_timestamp
    assert (
        manifest.num_train_events + manifest.num_val_events + manifest.num_test_events
        == manifest.num_events
    )
    for fname in (ENTITIES_FILE, ITEMS_FILE, EVENTS_FILE, TRAIN_FILE, VAL_FILE, TEST_FILE):
        assert (out_dir / fname).exists()


def test_synthetic_customer_contract_and_temporal_split(tmp_path: Path) -> None:
    manifest = prepare_synthetic_customer(
        tmp_path,
        num_entities=120,
        num_items=80,
        num_events=1500,
        embedding_dim=32,
        cold_item_fraction=0.15,
        cold_entity_fraction=0.10,
        seed=7,
    )

    assert manifest.dataset_name == "synthetic-customer"
    assert manifest.num_entities == 120
    assert manifest.num_items == 80
    assert manifest.num_events == 1500
    assert manifest.embedding_dim == 32
    assert manifest.num_cold_test_items > 0
    _assert_strict_temporal_invariants(tmp_path, manifest)

    reloaded = DatasetManifest.load(tmp_path / "manifest.json")
    assert reloaded == manifest


def test_contract_rejects_missing_column(tmp_path: Path) -> None:
    prepare_synthetic_customer(
        tmp_path, num_entities=20, num_items=15, num_events=100, embedding_dim=16
    )
    items_df = pl.read_parquet(tmp_path / ITEMS_FILE).drop("content_embedding")
    items_df.write_parquet(tmp_path / ITEMS_FILE)

    with pytest.raises(ContractValidationError, match="missing required columns"):
        DataContract(tmp_path).validate()


def test_contract_rejects_inconsistent_embedding_dimensions(tmp_path: Path) -> None:
    prepare_synthetic_customer(
        tmp_path, num_entities=20, num_items=15, num_events=100, embedding_dim=16
    )
    items_df = pl.read_parquet(tmp_path / ITEMS_FILE)
    bad_embs = items_df["content_embedding"].to_list()
    bad_embs[0] = [0.1, 0.2, 0.3]
    items_df = items_df.with_columns(
        pl.Series("content_embedding", bad_embs, dtype=pl.List(pl.Float32))
    )
    items_df.write_parquet(tmp_path / ITEMS_FILE)

    with pytest.raises(ContractValidationError, match="uniform dimension"):
        DataContract(tmp_path).validate()


def test_contract_rejects_nan_embeddings(tmp_path: Path) -> None:
    prepare_synthetic_customer(
        tmp_path, num_entities=20, num_items=15, num_events=100, embedding_dim=16
    )
    items_df = pl.read_parquet(tmp_path / ITEMS_FILE)
    bad_embs = items_df["content_embedding"].to_list()
    bad_embs[1][0] = float("nan")
    items_df = items_df.with_columns(
        pl.Series("content_embedding", bad_embs, dtype=pl.List(pl.Float32))
    )
    items_df.write_parquet(tmp_path / ITEMS_FILE)

    with pytest.raises(ContractValidationError, match="NaN or Inf"):
        DataContract(tmp_path).validate()


def test_contract_rejects_dangling_foreign_key(tmp_path: Path) -> None:
    prepare_synthetic_customer(
        tmp_path, num_entities=20, num_items=15, num_events=100, embedding_dim=16
    )
    events_df = pl.read_parquet(tmp_path / EVENTS_FILE)
    dangling = pl.DataFrame(
        {
            "entity_id": ["ghost_user"],
            "item_id": [events_df["item_id"][0]],
            "event_type": ["click"],
            "event_value": [1.0],
            "timestamp": [1_700_000_000],
            "session_id": ["sess_ghost"],
        }
    ).with_columns(pl.col("event_value").cast(pl.Float32), pl.col("timestamp").cast(pl.Int64))
    pl.concat([events_df, dangling]).write_parquet(tmp_path / EVENTS_FILE)

    with pytest.raises(ContractValidationError, match="unknown entity_id"):
        DataContract(tmp_path).validate()


def test_movielens_1m_dat_adapter(tmp_path: Path) -> None:
    raw_dir = tmp_path / "ml-1m"
    out_dir = tmp_path / "out_ml1m"
    raw_dir.mkdir()

    (raw_dir / "movies.dat").write_text(
        "1::Toy Story (1995)::Animation|Children's|Comedy\n"
        "2::Jumanji (1995)::Adventure|Children's|Fantasy\n"
        "3::Heat (1995)::Action|Crime|Thriller\n"
        "4::Blade Runner (1982)::Film-Noir|Sci-Fi\n"
        "5::Arrival (2016)::Drama|Sci-Fi\n",
        encoding="latin-1",
    )
    (raw_dir / "users.dat").write_text(
        "1::F::25::10::48067\n2::M::35::16::70072\n3::F::18::4::55117\n",
        encoding="latin-1",
    )
    rating_lines: list[str] = []
    ts = 956_703_932
    for uid in (1, 2, 3):
        for mid in (1, 2, 3, 4, 5):
            # Include a low rating that should be filtered out (< 3.0)
            rating = 2 if (uid == 3 and mid == 5) else 4
            rating_lines.append(f"{uid}::{mid}::{rating}::{ts}")
            ts += 500
    (raw_dir / "ratings.dat").write_text("\n".join(rating_lines) + "\n", encoding="latin-1")

    manifest = MovieLensAdapter().prepare(
        out_dir, scale="dev", raw_dir=raw_dir, embedding_dim=16
    )
    assert manifest.dataset_name == "movielens"
    assert manifest.scale == "dev"
    assert manifest.num_items == 5
    assert manifest.num_entities == 3
    assert manifest.num_events == 14  # 15 minus 1 filtered low rating
    assert manifest.embedding_dim == 16
    _assert_strict_temporal_invariants(out_dir, manifest)

    entities_df = pl.read_parquet(out_dir / ENTITIES_FILE)
    assert set(entities_df["segment"].to_list()) == {"25_34", "35_44", "18_24"}


def test_movielens_25m_csv_adapter(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_ml"
    out_dir = tmp_path / "out_ml"
    raw_dir.mkdir()

    (raw_dir / "movies.csv").write_text(
        "movieId,title,genres\n"
        "1,Toy Story (1995),Adventure|Animation|Children\n"
        "2,Jumanji (1995),Adventure|Children|Fantasy\n"
        "3,Heat (1995),Action|Crime|Thriller\n"
        "4,Matrix (1999),Action|Sci-Fi|Thriller\n"
        "5,Arrival (2016),Drama|Sci-Fi\n",
        encoding="utf-8",
    )
    (raw_dir / "tags.csv").write_text(
        "userId,movieId,tag,timestamp\n1,1,pixar,1000\n2,4,cyberpunk,1005\n",
        encoding="utf-8",
    )
    rows = ["userId,movieId,rating,timestamp"]
    ts = 1_600_000_000
    for uid in range(1, 11):
        for mid in range(1, 6):
            rows.append(f"{uid},{mid},4.0,{ts}")
            ts += 100
    (raw_dir / "ratings.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    manifest = prepare_movielens_from_csv_dir(
        raw_dir, out_dir, scale="production", embedding_dim=16
    )
    assert manifest.dataset_name == "movielens"
    assert manifest.scale == "production"
    assert manifest.num_items == 5
    assert manifest.num_entities == 10
    assert manifest.num_events == 50
    assert manifest.embedding_dim == 16
    _assert_strict_temporal_invariants(out_dir, manifest)


def test_amazon_video_adapter_text_rich_and_cold_items(tmp_path: Path) -> None:
    raw_dir = tmp_path / "amazon_raw"
    out_dir = tmp_path / "amazon_out"
    raw_dir.mkdir()

    # Mix UCSD 2018 & 2023 metadata fields + include a cold-start item appearing only in test
    meta_rows = [
        {
            "asin": "B001",
            "title": "The Expanse Season 1",
            "category": ["Prime Video", "Sci-Fi", "Drama"],
            "description": ["Hard science fiction space thriller set in the asteroid belt."],
            "brand": "Amazon Studios",
        },
        {
            "asin": "B002",
            "title": "Fleabag Season 1",
            "main_category": "Comedy",
            "categories": ["Prime Video", "Comedy"],
            "features": ["Critically acclaimed British comedy drama"],
            "description": "Witty dark comedy in London.",
        },
        {
            "parent_asin": "B003",
            "title": "The Boys Season 1",
            "main_category": "Action",
            "categories": ["Prime Video", "Action", "Superhero"],
            "description": ["Vigilantes fight corrupt superheroes."],
        },
        {
            "asin": "B004",
            "title": "Cold Launch Sci-Fi Documentary",
            "category": ["Prime Video", "Sci-Fi", "Documentary"],
            "description": ["Deep space exploration documentary released in test window."],
        },
    ]
    with gzip.open(raw_dir / "meta_Prime_Video.json.gz", "wt", encoding="utf-8") as fh:
        for row in meta_rows:
            fh.write(json.dumps(row) + "\n")

    # Early interactions on B001..B003; final interaction on cold item B004
    review_rows = []
    ts = 1_550_000_000
    for i in range(18):
        review_rows.append(
            {
                "reviewerID": f"U{i % 6}",
                "asin": f"B00{(i % 3) + 1}",
                "overall": 5.0 if i % 2 == 0 else 4.0,
                "unixReviewTime": ts,
            }
        )
        ts += 86_400
    # Add 2 late test events in ms timestamp format referencing unseen cold item B004
    review_rows.append(
        {"user_id": "U0", "parent_asin": "B004", "rating": 5.0, "timestamp": (ts + 86_400) * 1000}
    )
    review_rows.append(
        {"user_id": "U1", "parent_asin": "B004", "rating": 4.0, "timestamp": (ts + 172_800) * 1000}
    )
    with gzip.open(raw_dir / "Prime_Video_5.json.gz", "wt", encoding="utf-8") as fh:
        for row in review_rows:
            fh.write(json.dumps(row) + "\n")

    manifest = AmazonVideoAdapter().prepare(
        out_dir, scale="dev", raw_dir=raw_dir, embedding_dim=16
    )
    assert manifest.dataset_name == "amazon-video"
    assert manifest.num_items == 4
    assert manifest.num_events == 20
    assert manifest.embedding_dim == 16
    assert manifest.num_cold_test_items >= 1
    _assert_strict_temporal_invariants(out_dir, manifest)


def test_retailrocket_clickstream_adapter(tmp_path: Path) -> None:
    raw_dir = tmp_path / "rr_raw"
    out_dir = tmp_path / "rr_out"
    raw_dir.mkdir()

    (raw_dir / "category_tree.csv").write_text(
        "categoryid,parentid\n100,10\n200,10\n10,\n",
        encoding="utf-8",
    )
    (raw_dir / "item_properties_part1.csv").write_text(
        "timestamp,itemid,property,value\n"
        "1431500000000,501,categoryid,100\n"
        "1431500000000,501,790,n1200\n"
        "1431500000000,502,categoryid,200\n"
        "1431500000000,503,categoryid,100\n"
        "1431500000000,504,categoryid,200\n",
        encoding="utf-8",
    )
    # Mix view, addtocart, transaction events with millisecond timestamps
    ev_rows = ["timestamp,visitorid,event,itemid,transactionid"]
    base_ms = 1_431_600_000_000
    actions = ["view", "view", "addtocart", "transaction"]
    for i in range(24):
        act = actions[i % 4]
        iid = 504 if i >= 22 else 501 + (i % 3)
        tx = str(9000 + i) if act == "transaction" else ""
        ev_rows.append(f"{base_ms + i * 3600_000},{1000 + (i % 5)},{act},{iid},{tx}")
    (raw_dir / "events.csv").write_text("\n".join(ev_rows) + "\n", encoding="utf-8")

    manifest = RetailRocketAdapter().prepare(
        out_dir, scale="dev", raw_dir=raw_dir, embedding_dim=16
    )
    assert manifest.dataset_name == "retailrocket"
    assert manifest.num_items == 4
    assert manifest.num_entities == 5
    assert manifest.num_events == 24
    assert manifest.embedding_dim == 16
    assert manifest.num_cold_test_items >= 1
    _assert_strict_temporal_invariants(out_dir, manifest)

    events_df = pl.read_parquet(out_dir / EVENTS_FILE)
    # Verify ms -> seconds conversion and funnel weights (1.0 / 3.0 / 5.0)
    assert int(events_df["timestamp"].max()) < 10_000_000_000  # type: ignore[arg-type]
    weights = {
        row["event_type"]: round(float(row["event_value"]), 1)
        for row in events_df.select("event_type", "event_value").unique().to_dicts()
    }
    assert weights == {"view": 1.0, "addtocart": 3.0, "transaction": 5.0}


def test_download_cli_registry_and_synthetic_dispatch(tmp_path: Path) -> None:
    assert set(ADAPTER_REGISTRY.keys()) == {
        "movielens",
        "amazon-video",
        "retailrocket",
        "synthetic-customer",
    }
    manifest = download_main(
        [
            "--dataset",
            "synthetic-customer",
            "--output-dir",
            str(tmp_path / "cli_synth"),
            "--embedding-dim",
            "16",
            "--max-events",
            "1000",
        ]
    )
    assert manifest.dataset_name == "synthetic-customer"
    assert manifest.num_events == 1000
    assert manifest.embedding_dim == 16
    _assert_strict_temporal_invariants(tmp_path / "cli_synth", manifest)


def test_temporal_splitter_config_validation() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        SplitConfig(train_ratio=0.7, val_ratio=0.2, test_ratio=0.2)

    events = pl.DataFrame(
        {
            "entity_id": [f"u{i}" for i in range(10)],
            "item_id": [f"i{i % 3}" for i in range(10)],
            "event_type": ["click"] * 10,
            "event_value": [1.0] * 10,
            "timestamp": [10 - i for i in range(10)],
            "session_id": ["s"] * 10,
        }
    )
    res = TemporalSplitter().split(events)
    assert res.train_max_ts <= res.val_min_ts
    assert res.val_max_ts <= res.test_min_ts
    assert res.train["timestamp"].to_list() == sorted(res.train["timestamp"].to_list())


def test_adapters_compute_popularity_from_training_events_only(tmp_path: Path) -> None:
    """Counting val/test events in popularity_score would leak future data into features."""
    import json

    import numpy as np
    import polars as pl

    from veyra.data.download import prepare_synthetic_customer

    out = tmp_path / "pop"
    prepare_synthetic_customer(
        out, num_entities=120, num_items=100, num_events=2000, cold_item_fraction=0.2, seed=5
    )
    items = pl.read_parquet(out / "items.parquet")
    train = pl.read_parquet(out / "train.parquet")
    cold = set(json.loads((out / "cold_slices.json").read_text())["cold_test_items"])
    assert cold

    pop = dict(zip(items["item_id"].to_list(), items["popularity_score"].to_list(), strict=True))
    assert all(pop[iid] == 0.0 for iid in cold)

    counts = dict(train.group_by("item_id").len().iter_rows())
    max_log = np.log1p(max(counts.values()))
    for iid, score in pop.items():
        assert score == pytest.approx(np.log1p(counts.get(iid, 0)) / max_log, abs=1e-6)
