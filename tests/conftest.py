"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from veyra.data.download import prepare_synthetic_customer
from veyra.train import run_training_pipeline


@pytest.fixture()
def trained_artifacts(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    prepare_synthetic_customer(
        data_dir,
        num_entities=120,
        num_items=100,
        num_events=1800,
        embedding_dim=32,
        cold_item_fraction=0.15,
        seed=21,
    )
    run_training_pipeline(
        data_dir,
        art_dir,
        vae_epochs=4,
        two_tower_epochs=3,
        ranker_estimators=30,
        latent_dim=24,
        seed=21,
    )
    return art_dir
