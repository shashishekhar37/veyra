"""MovieLens adapter supporting MovieLens 1M (dev) and MovieLens 25M (production)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Literal

import duckdb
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

MOVIELENS_URLS: dict[str, str] = {
    "dev": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "production": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
}

ML1M_AGE_MAP: dict[str, str] = {
    "1": "under_18",
    "18": "18_24",
    "25": "25_34",
    "35": "35_44",
    "45": "45_49",
    "50": "50_55",
    "56": "56_plus",
}


def _extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        root_prefix = zf.namelist()[0].split("/")[0]
        target_root = extract_dir / root_prefix
        has_dat = (target_root / "movies.dat").exists()
        has_csv = (target_root / "movies.csv").exists()
        if not (has_dat or has_csv):
            zf.extractall(extract_dir)
        return target_root


class MovieLensAdapter(DatasetAdapter):
    """Converts MovieLens 1M (``scale=dev``) or MovieLens 25M (``scale=production``)."""

    dataset_name = "movielens"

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
            raise ValueError(f"Unsupported MovieLens scale: {scale!r}; expected 'dev'|'production'")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if raw_dir is not None:
            src_dir = Path(raw_dir)
        else:
            cache_root = out_dir / "_raw_cache"
            url = MOVIELENS_URLS[scale]
            zip_name = url.rsplit("/", 1)[-1]
            zip_path = download_file(url, cache_root / zip_name)
            src_dir = _extract_zip(zip_path, cache_root)

        if (src_dir / "movies.dat").exists() and (src_dir / "ratings.dat").exists():
            return self.prepare_from_ml1m_dir(
                src_dir,
                out_dir,
                scale=scale,
                embedding_dim=embedding_dim,
                max_events=max_events,
                split_config=split_config,
                seed=seed,
            )
        if (src_dir / "movies.csv").exists() and (src_dir / "ratings.csv").exists():
            return self.prepare_from_csv_dir(
                src_dir,
                out_dir,
                scale="production" if scale == "production" else "dev",
                embedding_dim=embedding_dim,
                max_events=max_events,
                split_config=split_config,
                seed=seed,
            )
        raise FileNotFoundError(
            f"Expected MovieLens .dat (ml-1m) or .csv (ml-25m) files inside {src_dir}"
        )

    def prepare_from_ml1m_dir(
        self,
        dat_dir: str | Path,
        output_dir: str | Path,
        *,
        scale: str = "dev",
        embedding_dim: int = 64,
        min_rating: float = 3.0,
        max_events: int | None = None,
        split_config: SplitConfig | None = None,
        seed: int = 42,
    ) -> DatasetManifest:
        """Convert MovieLens 1M ``::``-delimited ``.dat`` files into Veyra's 3-file contract."""
        src_dir = Path(dat_dir)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Parse movies.dat (latin-1 encoded, MovieID::Title::Genres)
        movie_ids: list[str] = []
        titles: list[str] = []
        genres_raw: list[str] = []
        with (src_dir / "movies.dat").open("r", encoding="latin-1") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").split("::")
                if len(parts) < 3:
                    continue
                movie_ids.append(f"movie_{parts[0].strip()}")
                titles.append(parts[1].strip() or "Untitled")
                genres_raw.append(parts[2].strip() or "Unknown")

        texts = [
            f"{title} {genres.replace('|', ' ')}"
            for title, genres in zip(titles, genres_raw, strict=True)
        ]
        embeddings = build_text_embeddings(texts, embedding_dim=embedding_dim, seed=seed)

        # 2. Parse ratings.dat (UserID::MovieID::Rating::Timestamp)
        ev_users: list[str] = []
        ev_items: list[str] = []
        ev_vals: list[float] = []
        ev_ts: list[int] = []
        valid_movie_set = set(movie_ids)
        with (src_dir / "ratings.dat").open("r", encoding="latin-1") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").split("::")
                if len(parts) < 4:
                    continue
                rating = float(parts[2])
                if rating < min_rating:
                    continue
                iid = f"movie_{parts[1].strip()}"
                if iid not in valid_movie_set:
                    continue
                ev_users.append(f"user_{parts[0].strip()}")
                ev_items.append(iid)
                ev_vals.append(rating)
                ev_ts.append(int(parts[3]))

        events_df = pl.DataFrame(
            {
                "entity_id": ev_users,
                "item_id": ev_items,
                "event_type": ["rating"] * len(ev_users),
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

        events_df.write_parquet(out_dir / EVENTS_FILE)

        # 3. Parse optional users.dat (UserID::Gender::Age::Occupation::Zip-code)
        user_meta: dict[str, tuple[str, str]] = {}
        users_dat = src_dir / "users.dat"
        if users_dat.exists():
            with users_dat.open("r", encoding="latin-1") as fh:
                for line in fh:
                    parts = line.rstrip("\r\n").split("::")
                    if len(parts) < 5:
                        continue
                    uid = f"user_{parts[0].strip()}"
                    age_seg = ML1M_AGE_MAP.get(parts[2].strip(), "unknown")
                    attrs = json.dumps(
                        {
                            "source": "movielens_1m",
                            "gender": parts[1].strip(),
                            "age_group": age_seg,
                            "occupation": parts[3].strip(),
                        }
                    )
                    user_meta[uid] = (age_seg, attrs)

        ent_stats = events_df.group_by("entity_id").agg(
            pl.len().alias("cnt"),
            pl.col("timestamp").min().alias("created_at"),
        )
        ent_ids = ent_stats["entity_id"].to_list()
        ent_created = ent_stats["created_at"].to_list()
        ent_cnts = ent_stats["cnt"].to_list()
        ent_segments: list[str] = []
        ent_attrs: list[str] = []
        for eid, cnt in zip(ent_ids, ent_cnts, strict=True):
            if eid in user_meta:
                seg, attr = user_meta[eid]
                ent_segments.append(seg)
                ent_attrs.append(attr)
            else:
                ent_segments.append("power_user" if cnt >= 50 else "active")
                ent_attrs.append(json.dumps({"source": "movielens_1m"}))

        entities_df = pl.DataFrame(
            {
                "entity_id": ent_ids,
                "entity_type": ["user"] * len(ent_ids),
                "segment": ent_segments,
                "created_at": ent_created,
                "attributes_json": ent_attrs,
            }
        ).with_columns(pl.col("created_at").cast(pl.Int64))
        entities_df.write_parquet(out_dir / ENTITIES_FILE)

        # 4. Build items.parquet with popularity & first-seen timestamps
        item_stats = events_df.group_by("item_id").agg(
            pl.len().alias("cnt"),
            pl.col("timestamp").min().alias("first_ts"),
        )
        default_ts = int(events_df["timestamp"].min()) if events_df.height > 0 else 956_703_932  # type: ignore[arg-type]

        items_base = pl.DataFrame(
            {
                "item_id": movie_ids,
                "title": titles,
                "category": [g.split("|")[0] if g else "Unknown" for g in genres_raw],
                "tags": [[t for t in g.split("|") if t] for g in genres_raw],
                "content_embedding": embeddings.tolist(),
                "metadata_json": [json.dumps({"genres": g}) for g in genres_raw],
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

    def prepare_from_csv_dir(
        self,
        csv_dir: str | Path,
        output_dir: str | Path,
        *,
        scale: Literal["dev", "production"] = "production",
        embedding_dim: int = 64,
        min_rating: float = 3.0,
        max_events: int | None = None,
        split_config: SplitConfig | None = None,
        seed: int = 42,
    ) -> DatasetManifest:
        """Convert MovieLens CSV files (e.g. MovieLens 25M) out-of-core via DuckDB + Polars."""
        src_dir = Path(csv_dir)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        movies_csv = src_dir / "movies.csv"
        ratings_csv = src_dir / "ratings.csv"
        tags_csv = src_dir / "tags.csv"

        movies_df = pl.read_csv(movies_csv, infer_schema_length=1000)

        if tags_csv.exists():
            tags_df = (
                pl.read_csv(tags_csv, infer_schema_length=1000, ignore_errors=True)
                .select(
                    pl.col("movieId").cast(pl.Int64),
                    pl.col("tag").cast(pl.String).fill_null(""),
                )
                .group_by("movieId")
                .agg(pl.col("tag").unique().str.join(" ").alias("agg_tags"))
            )
            movies_df = movies_df.with_columns(pl.col("movieId").cast(pl.Int64)).join(
                tags_df, on="movieId", how="left"
            )
        else:
            movies_df = movies_df.with_columns(
                pl.col("movieId").cast(pl.Int64),
                pl.lit("").alias("agg_tags"),
            )

        movies_df = movies_df.with_columns(
            pl.col("genres").fill_null("Unknown"),
            pl.col("title").fill_null("Untitled"),
            pl.col("agg_tags").fill_null(""),
        )

        texts = [
            f"{title} {genres.replace('|', ' ')} {tags}"
            for title, genres, tags in zip(
                movies_df["title"].to_list(),
                movies_df["genres"].to_list(),
                movies_df["agg_tags"].to_list(),
                strict=True,
            )
        ]
        embeddings = build_text_embeddings(texts, embedding_dim=embedding_dim, seed=seed)

        ratings_sql = str(ratings_csv).replace("'", "''")
        events_out_sql = str(out_dir / EVENTS_FILE).replace("'", "''")
        entities_out_sql = str(out_dir / ENTITIES_FILE).replace("'", "''")
        limit_clause = f"ORDER BY timestamp ASC LIMIT {int(max_events)}" if max_events else ""

        con = duckdb.connect(database=":memory:")
        try:
            con.execute("SET memory_limit='2GB'")
            con.execute(
                f"""
                COPY (
                    SELECT
                        'user_' || CAST(userId AS VARCHAR) AS entity_id,
                        'movie_' || CAST(movieId AS VARCHAR) AS item_id,
                        'rating' AS event_type,
                        CAST(rating AS FLOAT) AS event_value,
                        CAST(timestamp AS BIGINT) AS timestamp,
                        'sess_' || CAST(userId AS VARCHAR) || '_'
                            || CAST(CAST(timestamp AS BIGINT) // 86400 AS VARCHAR) AS session_id
                    FROM read_csv_auto('{ratings_sql}')
                    WHERE rating >= {float(min_rating)}
                    {limit_clause}
                ) TO '{events_out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            con.execute(
                f"""
                COPY (
                    SELECT
                        entity_id,
                        'user' AS entity_type,
                        CASE
                            WHEN COUNT(*) >= 50 THEN 'power_user'
                            WHEN COUNT(*) >= 10 THEN 'active'
                            ELSE 'casual'
                        END AS segment,
                        MIN(timestamp) AS created_at,
                        '{{"source": "movielens"}}' AS attributes_json
                    FROM read_parquet('{events_out_sql}')
                    GROUP BY entity_id
                ) TO '{entities_out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            item_stats_rows = con.execute(
                f"""
                SELECT
                    item_id,
                    COUNT(*) AS cnt,
                    MIN(timestamp) AS first_ts
                FROM read_parquet('{events_out_sql}')
                GROUP BY item_id
                """
            ).fetchall()
            item_stats_df = pl.DataFrame(
                item_stats_rows,
                schema={"item_id": pl.String, "cnt": pl.Int64, "first_ts": pl.Int64},
                orient="row",
            )
        finally:
            con.close()

        default_ts = (
            int(item_stats_df["first_ts"].min()) if item_stats_df.height > 0 else 1_000_000_000  # type: ignore[arg-type]
        )

        items_base = pl.DataFrame(
            {
                "item_id": [f"movie_{mid}" for mid in movies_df["movieId"].to_list()],
                "title": movies_df["title"].to_list(),
                "category": [
                    g.split("|")[0] if g else "Unknown" for g in movies_df["genres"].to_list()
                ],
                "tags": [
                    [t for t in g.split("|") if t and t != "(no genres listed)"]
                    for g in movies_df["genres"].to_list()
                ],
                "content_embedding": embeddings.tolist(),
                "metadata_json": [json.dumps({"genres": g}) for g in movies_df["genres"].to_list()],
            }
        ).join(item_stats_df, on="item_id", how="left")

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
