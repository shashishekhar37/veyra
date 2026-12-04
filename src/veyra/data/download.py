"""Dataset downloaders and adapters producing Veyra's universal 3-file Parquet contract."""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
from pathlib import Path
from typing import Literal

from veyra.data.adapters import (
    ADAPTER_REGISTRY,
    AmazonVideoAdapter,
    MovieLensAdapter,
    RetailRocketAdapter,
    SyntheticCustomerAdapter,
    get_adapter,
)
from veyra.data.contract import DatasetManifest, SplitConfig


def prepare_synthetic_customer(
    output_dir: str | Path,
    *,
    num_entities: int = 2500,
    num_items: int = 1200,
    num_events: int = 60_000,
    embedding_dim: int = 64,
    cold_item_fraction: float = 0.12,
    cold_entity_fraction: float = 0.08,
    seed: int = 42,
    split_config: SplitConfig | None = None,
) -> DatasetManifest:
    """Generate a realistic offline enterprise customer/catalog dataset."""
    return SyntheticCustomerAdapter().prepare(
        output_dir,
        num_entities=num_entities,
        num_items=num_items,
        num_events=num_events,
        embedding_dim=embedding_dim,
        cold_item_fraction=cold_item_fraction,
        cold_entity_fraction=cold_entity_fraction,
        seed=seed,
        split_config=split_config,
    )


def prepare_movielens_from_csv_dir(
    csv_dir: str | Path,
    output_dir: str | Path,
    *,
    scale: Literal["dev", "production"] = "dev",
    embedding_dim: int = 64,
    min_rating: float = 3.0,
    split_config: SplitConfig | None = None,
) -> DatasetManifest:
    """Convert an extracted MovieLens CSV directory into Veyra's 3-file Parquet contract."""
    return MovieLensAdapter().prepare_from_csv_dir(
        csv_dir,
        output_dir,
        scale=scale,
        embedding_dim=embedding_dim,
        min_rating=min_rating,
        split_config=split_config,
    )


def prepare_movielens(
    output_dir: str | Path,
    *,
    scale: Literal["dev", "production"] = "dev",
    raw_dir: str | Path | None = None,
    embedding_dim: int = 64,
    max_events: int | None = None,
    split_config: SplitConfig | None = None,
    allow_offline_fallback: bool = False,
    seed: int = 42,
) -> DatasetManifest:
    """Prepare MovieLens 1M (``scale=dev``) or MovieLens 25M (``scale=production``)."""
    return prepare_dataset(
        "movielens",
        output_dir,
        scale=scale,
        raw_dir=raw_dir,
        embedding_dim=embedding_dim,
        max_events=max_events,
        split_config=split_config,
        allow_offline_fallback=allow_offline_fallback,
        seed=seed,
    )


def prepare_amazon_video(
    output_dir: str | Path,
    *,
    scale: Literal["dev", "production"] = "dev",
    raw_dir: str | Path | None = None,
    embedding_dim: int = 64,
    max_events: int | None = None,
    split_config: SplitConfig | None = None,
    allow_offline_fallback: bool = False,
    seed: int = 42,
) -> DatasetManifest:
    """Prepare UCSD Amazon Reviews 2023 (Digital_Music dev / Movies_and_TV production) data."""
    return prepare_dataset(
        "amazon-video",
        output_dir,
        scale=scale,
        raw_dir=raw_dir,
        embedding_dim=embedding_dim,
        max_events=max_events,
        split_config=split_config,
        allow_offline_fallback=allow_offline_fallback,
        seed=seed,
    )


def prepare_retailrocket(
    output_dir: str | Path,
    *,
    scale: Literal["dev", "production"] = "dev",
    raw_dir: str | Path | None = None,
    embedding_dim: int = 64,
    max_events: int | None = None,
    split_config: SplitConfig | None = None,
    allow_offline_fallback: bool = False,
    seed: int = 42,
) -> DatasetManifest:
    """Prepare RetailRocket e-commerce customer clickstream (view/addtocart/transaction)."""
    return prepare_dataset(
        "retailrocket",
        output_dir,
        scale=scale,
        raw_dir=raw_dir,
        embedding_dim=embedding_dim,
        max_events=max_events,
        split_config=split_config,
        allow_offline_fallback=allow_offline_fallback,
        seed=seed,
    )


def prepare_dataset(
    dataset: str,
    output_dir: str | Path,
    *,
    scale: str = "dev",
    raw_dir: str | Path | None = None,
    embedding_dim: int = 64,
    max_events: int | None = None,
    split_config: SplitConfig | None = None,
    allow_offline_fallback: bool = False,
    seed: int = 42,
) -> DatasetManifest:
    """Dispatch dataset preparation to the matching adapter with optional offline fallback."""
    adapter = get_adapter(dataset)
    try:
        return adapter.prepare(
            output_dir,
            scale=scale,
            raw_dir=raw_dir,
            embedding_dim=embedding_dim,
            max_events=max_events,
            split_config=split_config,
            seed=seed,
        )
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        # Only genuine network failures fall back; HTTP errors (e.g. a moved URL) and
        # parsing/validation bugs must surface instead of silently swapping the dataset.
        is_http_error = isinstance(exc, urllib.error.HTTPError)
        if allow_offline_fallback and dataset != "synthetic-customer" and not is_http_error:
            print(
                f"\n[veyra.data] WARNING: could not download {dataset!r} ({exc}).\n"
                f"[veyra.data] WARNING: writing the SYNTHETIC 'synthetic-customer' dataset to "
                f"{output_dir} instead. Models trained on it say nothing about {dataset!r}.\n",
                file=sys.stderr,
            )
            return SyntheticCustomerAdapter().prepare(
                output_dir,
                scale=scale,
                embedding_dim=embedding_dim,
                max_events=max_events,
                split_config=split_config,
                seed=seed,
            )
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veyra-download",
        description="Prepare Veyra's universal 3-file Parquet dataset contract.",
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(ADAPTER_REGISTRY.keys()),
        default="movielens",
        help="Dataset adapter to run.",
    )
    parser.add_argument(
        "--scale",
        choices=["dev", "production"],
        default="dev",
        help="Scale preset (movielens: dev=1M, production=25M).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/dev"),
        help="Directory where entities, items, events Parquet files and splits are saved.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional local directory containing already-downloaded raw dataset files.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=64,
        help="Content embedding dimension.",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Optional chronological cap on total events for rapid laptop prototyping.",
    )
    parser.add_argument(
        "--allow-offline-fallback",
        action="store_true",
        help="Fall back to synthetic-customer if remote dataset download fails offline.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def main(argv: list[str] | None = None) -> DatasetManifest:
    args = build_arg_parser().parse_args(argv)
    t0 = time.perf_counter()

    manifest = prepare_dataset(
        args.dataset,
        args.output_dir,
        scale=args.scale,
        raw_dir=args.raw_dir,
        embedding_dim=args.embedding_dim,
        max_events=args.max_events,
        allow_offline_fallback=args.allow_offline_fallback,
        seed=args.seed,
    )

    elapsed = time.perf_counter() - t0
    print(
        f"[veyra.data] Prepared {manifest.dataset_name} ({manifest.scale}) in {elapsed:.2f}s -> "
        f"{args.output_dir} | entities={manifest.num_entities:,}, items={manifest.num_items:,}, "
        f"events={manifest.num_events:,} (train={manifest.num_train_events:,}, "
        f"val={manifest.num_val_events:,}, test={manifest.num_test_events:,}, "
        f"cold_test_items={manifest.num_cold_test_items:,})"
    )
    return manifest


__all__ = [
    "AmazonVideoAdapter",
    "MovieLensAdapter",
    "RetailRocketAdapter",
    "SyntheticCustomerAdapter",
    "build_arg_parser",
    "main",
    "prepare_amazon_video",
    "prepare_dataset",
    "prepare_movielens",
    "prepare_movielens_from_csv_dir",
    "prepare_retailrocket",
    "prepare_synthetic_customer",
]


if __name__ == "__main__":
    main()
