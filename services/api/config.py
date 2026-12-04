"""Configuration for the Veyra FastAPI serving service."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class APISettings(BaseSettings):
    """Environment-driven settings for Veyra's online recommendation service."""

    model_config = SettingsConfigDict(env_prefix="VEYRA_", extra="ignore")

    artifacts_dir: Path = Field(default=Path("artifacts"))
    datasets_dir: Path | None = Field(
        default=None,
        description="Optional root directory containing per-dataset artifact subdirectories.",
    )
    redis_url: str = Field(default="redis://localhost:6379/0")
    qdrant_url: str | None = Field(default=None)
    qdrant_path: str | None = Field(default=":memory:")
    qdrant_collection: str = Field(default="veyra_items")
    qdrant_collection_versioned: bool = Field(
        default=False,
        description=(
            "Suffix the collection name with the model artifacts' fingerprint, so each model "
            "version gets its own collection. Lets a rolling upgrade run old and new pods "
            "side by side, each querying vectors that match its models."
        ),
    )
    seed_stores_on_startup: bool | None = Field(
        default=None,
        description=(
            "Seed Qdrant/Redis from the artifacts at startup when they are empty. Default "
            "(unset): only with local stores or without VEYRA_QDRANT_URL. On Kubernetes, set "
            "false and run `python -m services.api.seed` once per model version instead."
        ),
    )
    seed_lock_timeout_s: float = Field(
        default=600.0,
        gt=0.0,
        description="How long a process waits for another one that is seeding the stores.",
    )

    use_local_stores: bool = Field(
        default=False,
        description="Use embedded Qdrant and in-process FakeRedis when Docker is unavailable.",
    )
    admin_token: SecretStr | None = Field(
        default=None,
        description=(
            "Token required in the X-Veyra-Admin-Token header for POST /datasets/switch. "
            "When unset, switching is allowed only in local dev mode (use_local_stores)."
        ),
    )
    api_key: SecretStr | None = Field(
        default=None,
        description=(
            "When set, /recommend, /feedback, /datasets and /metrics require this value in the "
            "X-API-Key header. Probes (/livez, /readyz, /health) and /metrics/prometheus stay "
            "open. Unset: no key is required (development)."
        ),
    )
    feedback_rate_limit_per_minute: int = Field(
        default=0,
        ge=0,
        description=(
            "Maximum POST /feedback events per entity per minute, counted in Redis so the limit "
            "holds across replicas; more get HTTP 429. 0 disables the limit."
        ),
    )
    timeout_ms: float = Field(default=25.0, gt=1.0)
    default_candidates: int = Field(default=500, ge=20, le=2000)
    default_collab_candidates: int = Field(
        default=500,
        ge=0,
        le=2000,
        description="Candidates from the ContentVAE 'collab' vector, merged with two-tower ones.",
    )
    default_rank_top: int = Field(default=50, ge=10, le=500)
    cold_collab_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "How cold items (no training interactions) are ordered among the slots the ranker "
            "gives them: 0 = ranker order, 1 = ContentVAE score order, between = a blend of "
            "both rankings. See README, 'Ordering cold items'."
        ),
    )
    default_k: int = Field(default=20, ge=1, le=100)
    default_diversity: float = Field(default=0.70, ge=0.0, le=1.0)
    default_explore_eps: float = Field(default=0.05, ge=0.0, le=0.5)
    onnx_intra_op_threads: int = Field(default=1, ge=1)
    stream_worker_enabled: bool = Field(default=True)
    stream_poll_ms: int = Field(default=100, ge=10)
    worker_consumer_name: str | None = Field(
        default=None,
        description=(
            "Redis consumer name of this process's stream worker. Must be unique per process; "
            "the default is '<hostname>-<pid>' (the pod name on Kubernetes)."
        ),
    )
    worker_claim_idle_ms: int = Field(
        default=60_000,
        ge=1_000,
        description=(
            "Events another consumer read but never acknowledged for this long (for example "
            "because its pod crashed) are claimed and processed by this worker."
        ),
    )
    session_window_size: int = Field(default=50, ge=5)
    trending_half_life_s: float = Field(
        default=6 * 3600.0,
        ge=0.0,
        description="Half-life of trending scores in seconds; 0 disables decay.",
    )
    trending_decay_interval_s: float = Field(default=60.0, gt=0.0)
    trending_max_items: int = Field(default=10_000, ge=100)
    seen_window_size: int = Field(default=100, ge=5)
