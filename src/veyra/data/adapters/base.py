"""Base interface and shared utilities for Veyra dataset adapters."""

from __future__ import annotations

import ssl
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

import certifi
import numpy as np
import polars as pl
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from veyra import __version__
from veyra.data.contract import (
    ITEMS_FILE,
    TRAIN_FILE,
    DataContract,
    DatasetManifest,
    SplitConfig,
    TemporalSplitter,
)


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D float32 matrix safely."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return (matrix / norms).astype(np.float32)


def build_text_embeddings(
    texts: list[str],
    embedding_dim: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Build deterministic L2-normalized float32 embeddings from item text via TF-IDF + SVD."""
    n_samples = len(texts)
    if n_samples == 0:
        return np.empty((0, embedding_dim), dtype=np.float32)

    cleaned = [t.strip() if t and t.strip() else "unknown_item" for t in texts]
    vectorizer = TfidfVectorizer(
        max_features=12_288,
        ngram_range=(1, 2),
        min_df=1,
        stop_words="english",
    )
    try:
        tfidf = vectorizer.fit_transform(cleaned)
    except ValueError:
        # Fallback if all tokens were stop words
        vectorizer = TfidfVectorizer(max_features=4096, min_df=1, token_pattern=r"(?u)\b\w+\b")
        tfidf = vectorizer.fit_transform(cleaned)

    n_features = tfidf.shape[1]
    n_components = min(embedding_dim, max(1, min(n_features - 1, n_samples - 1)))

    if n_components >= 1 and n_features > 1 and n_samples > 1:
        svd = TruncatedSVD(n_components=n_components, random_state=seed)
        reduced = svd.fit_transform(tfidf).astype(np.float32)
    else:
        reduced = tfidf.toarray().astype(np.float32)
        if reduced.shape[1] > embedding_dim:
            reduced = reduced[:, :embedding_dim]

    if reduced.shape[1] < embedding_dim:
        pad = np.zeros((n_samples, embedding_dim - reduced.shape[1]), dtype=np.float32)
        reduced = np.hstack([reduced, pad])

    zero_mask = np.linalg.norm(reduced, axis=1) < 1e-8
    if zero_mask.any():
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 0.05, size=(int(zero_mask.sum()), embedding_dim))
        reduced[zero_mask] = noise.astype(np.float32)

    return l2_normalize_rows(reduced)


def download_file(url: str, dest: Path, timeout: int = 180) -> Path:
    """Stream-download a remote file with local caching and verified CA bundle."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": f"Veyra/{__version__}"})
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    try:
        with (
            urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp,
            tmp_dest.open("wb") as fh,
        ):
            while chunk := resp.read(1024 * 1024):
                fh.write(chunk)
        tmp_dest.replace(dest)
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        raise
    return dest


def recompute_popularity_from_train(output_dir: str | Path) -> None:
    """Rewrite ``items.parquet`` popularity as ``log1p(train count) / max log1p(train count)``.

    Items with no training interactions (including every cold-start test item) get ``0.0``.
    """
    out_dir = Path(output_dir)
    items = pl.read_parquet(out_dir / ITEMS_FILE)
    train_counts = (
        pl.read_parquet(out_dir / TRAIN_FILE, columns=["item_id"])
        .group_by("item_id")
        .agg(pl.len().alias("_train_cnt"))
    )
    columns = items.columns
    items = items.join(train_counts, on="item_id", how="left").with_columns(
        pl.col("_train_cnt").fill_null(0)
    )
    max_log = float(np.log1p(items["_train_cnt"].max() or 0))
    items = items.with_columns(
        (pl.col("_train_cnt").cast(pl.Float64).log1p() / max(max_log, 1e-6))
        .cast(pl.Float32)
        .alias("popularity_score")
    ).select(columns)
    items.write_parquet(out_dir / ITEMS_FILE)


class DatasetAdapter(ABC):
    """Abstract adapter converting a domain dataset into Veyra's 3-file Parquet contract."""

    dataset_name: str

    @abstractmethod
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
        """Ingest/download dataset, emit 3 Parquet files, validate contract, and split."""

    def finalize_contract(
        self,
        output_dir: str | Path,
        *,
        scale: str = "dev",
        split_config: SplitConfig | None = None,
    ) -> DatasetManifest:
        """Validate 3-file Parquet contract and persist strict temporal train/val/test splits.

        After splitting, ``popularity_score`` is recomputed from training-period events only.
        Adapters derive it from interaction counts, and counting validation/test events would
        leak future popularity into item features (cold items would look popular in advance).
        """
        out_dir = Path(output_dir)
        manifest = DataContract(out_dir).validate(dataset_name=self.dataset_name, scale=scale)
        _, updated = TemporalSplitter(split_config).split_and_save(out_dir, manifest)
        recompute_popularity_from_train(out_dir)
        return updated
