"""Pydantic v2 API schemas for /recommend, /feedback, /health, and /metrics."""

from __future__ import annotations

import time

from pydantic import BaseModel, ConfigDict, Field

MAX_FEEDBACK_EVENT_VALUE = 100.0


class RecommendationItem(BaseModel):
    """Single recommended item returned by ``GET /recommend/{entity_id}``."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    title: str
    category: str
    score: float
    rank: int
    source: str
    is_cold_item: bool = False


class LatencyBreakdown(BaseModel):
    """Per-stage latency measurements in milliseconds."""

    model_config = ConfigDict(extra="forbid")

    session_ms: float = 0.0
    encode_ms: float = 0.0
    ann_ms: float = 0.0
    enrich_ms: float = 0.0
    rank_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


class RecommendResponse(BaseModel):
    """Response payload for ``GET /recommend/{entity_id}``."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    items: list[RecommendationItem]
    fallback_used: bool = False
    fallback_reason: str | None = None
    latency_ms: float
    timings: LatencyBreakdown


class FeedbackRequest(BaseModel):
    """Real-time interaction payload for ``POST /feedback``."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    item_id: str = Field(..., min_length=1)
    event_type: str = Field(default="click", min_length=1)
    # Upper bound keeps one client from flooding the trending set with a single huge event
    event_value: float = Field(default=1.0, gt=0.0, le=MAX_FEEDBACK_EVENT_VALUE)
    timestamp: int = Field(default_factory=lambda: int(time.time()), ge=0)
    session_id: str = Field(default="")


class FeedbackResponse(BaseModel):
    """Response payload for ``POST /feedback``."""

    model_config = ConfigDict(extra="forbid")

    status: str = "accepted"
    stream_key: str
    stream_id: str


class HealthResponse(BaseModel):
    """Readiness probe payload for ``GET /health``."""

    model_config = ConfigDict(extra="forbid")

    status: str
    models_loaded: bool
    qdrant_collection: str
    redis_connected: bool
    stream_worker_running: bool
    num_items: int


class MetricsResponse(BaseModel):
    """Runtime telemetry snapshot for ``GET /metrics``."""

    model_config = ConfigDict(extra="forbid")

    total_requests: int
    fallback_requests: int
    feedback_events_logged: int
    worker_events_processed: int
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float


class DatasetInfo(BaseModel):
    """Summary of an available trained dataset artifact bundle."""

    model_config = ConfigDict(extra="forbid")

    name: str
    num_items: int
    num_entities: int
    sample_entities: list[str] = Field(default_factory=list)


class DatasetsResponse(BaseModel):
    """Available datasets and currently active dataset for live UI switching."""

    model_config = ConfigDict(extra="forbid")

    active_dataset: str
    datasets: list[DatasetInfo]


class SwitchDatasetRequest(BaseModel):
    """Request payload for ``POST /datasets/switch``."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(..., min_length=1)
