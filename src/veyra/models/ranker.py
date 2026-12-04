"""LightGBM candidate ranker with shared train/serve feature contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from veyra.models.features import NUM_RANKER_FEATURES, RANKER_FEATURE_NAMES


def _float32_round_down(value: float) -> float:
    """Largest float32 that is <= ``value``, returned as a Python float (exact)."""
    f32 = np.float32(value)
    if float(f32) > value:
        f32 = np.nextafter(f32, np.float32(-np.inf), dtype=np.float32)
    return float(f32)


def snap_thresholds_to_float32(model_str: str) -> str:
    """Round every numerical split threshold of a LightGBM model down to a float32 value.

    LightGBM picks thresholds as float64 midpoints, while ONNX ``TreeEnsemble`` stores them as
    float32 rounded to nearest. When rounding goes up, a feature value equal to the rounded
    threshold goes left in ONNX but right in LightGBM, and a single flipped split shifts the
    score (we saw 3.9e-3 drift). For any float32 input ``x``, ``x <= t`` holds exactly when
    ``x <= round_down_f32(t)``, so snapping leaves native predictions on float32 features
    unchanged and makes the ONNX conversion lossless.
    """
    out: list[str] = []
    pending_thresholds: int | None = None  # index in `out` of this tree's threshold line
    for line in model_str.split("\n"):
        if line.startswith("tree_sizes="):
            # Byte offsets of each tree block; they change with the rewritten numbers.
            # Without them LightGBM parses the trees sequentially.
            continue
        if line.startswith("threshold="):
            pending_thresholds = len(out)
            out.append(line)
            continue
        if line.startswith("decision_type=") and pending_thresholds is not None:
            decision_types = [int(v) for v in line.split("=", 1)[1].split()]
            thresholds = out[pending_thresholds].split("=", 1)[1].split()
            snapped = [
                raw if dt & 1 else repr(_float32_round_down(float(raw)))  # bit 0: categorical
                for raw, dt in zip(thresholds, decision_types, strict=True)
            ]
            out[pending_thresholds] = "threshold=" + " ".join(snapped)
            pending_thresholds = None
        out.append(line)
    return "\n".join(out)


#: Features whose increase must never lower the ranker score: how similar the item is to the
#: user (retrieval score and rank, content and VAE similarity, genre match). Without this
#: prior, a ranker trained on few cold-item examples overrides these signals with noise.
DEFAULT_MONOTONE_INCREASING: tuple[str, ...] = (
    "ann_score",
    "content_sim_mean",
    "content_sim_last",
    "vae_score",
    "category_match_rate",
    "ann_rank_inv",
)


class RankerConfig(BaseModel):
    """Hyperparameters for LightGBMRanker."""

    model_config = ConfigDict(extra="forbid")

    n_estimators: int = Field(default=80, ge=5)
    learning_rate: float = Field(default=0.06, gt=0.0)
    num_leaves: int = Field(default=31, ge=4)
    min_child_samples: int = Field(default=20, ge=2)
    subsample: float = Field(default=0.85, gt=0.0, le=1.0)
    colsample_bytree: float = Field(default=0.9, gt=0.0, le=1.0)
    reg_lambda: float = Field(default=1.0, ge=0.0)
    random_state: int = Field(default=42)
    n_jobs: int = Field(default=2, ge=1)
    monotone_increasing: tuple[str, ...] = DEFAULT_MONOTONE_INCREASING


@dataclass
class RankerTrainSummary:
    """Diagnostics returned after fitting LightGBMRanker."""

    num_rows: int
    num_groups: int
    num_features: int
    feature_importances: dict[str, float]


class LightGBMRanker:
    """LambdaRank LightGBM ranker scoring Top-500 ANN candidates enriched with session features."""

    def __init__(self, config: RankerConfig | None = None) -> None:
        self.config = config or RankerConfig()
        self.model: lgb.LGBMRanker | None = None

    def _monotone_constraints(self) -> list[int]:
        unknown = set(self.config.monotone_increasing) - set(RANKER_FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unknown ranker features in monotone_increasing: {sorted(unknown)}")
        return [int(n in self.config.monotone_increasing) for n in RANKER_FEATURE_NAMES]

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        groups: list[int] | np.ndarray,
    ) -> RankerTrainSummary:
        """Train LightGBM LambdaRank on grouped candidate matrices."""
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int32)
        g = np.asarray(groups, dtype=np.int32)

        if x.ndim != 2 or x.shape[1] != NUM_RANKER_FEATURES:
            raise ValueError(
                f"Expected features shape [N, {NUM_RANKER_FEATURES}], got {x.shape}"
            )
        if int(g.sum()) != x.shape[0]:
            raise ValueError(
                f"Sum of group sizes ({int(g.sum())}) must equal number of rows ({x.shape[0]})"
            )

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            num_leaves=self.config.num_leaves,
            min_child_samples=self.config.min_child_samples,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            reg_lambda=self.config.reg_lambda,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
            monotone_constraints=self._monotone_constraints(),
            monotone_constraints_method="advanced",
            verbose=-1,
        )
        ranker.fit(x, y, group=g)
        # Make thresholds exactly representable in float32 so ONNX (float32 trees) and native
        # LightGBM (float64 trees) route every float32 input identically. See the helper.
        ranker._Booster = lgb.Booster(  # noqa: SLF001 - sklearn wrapper exposes no setter
            model_str=snap_thresholds_to_float32(ranker.booster_.model_to_string())
        )
        self.model = ranker

        importances = ranker.feature_importances_.astype(float)
        total_imp = float(importances.sum()) or 1.0
        imp_map = {
            name: round(float(val / total_imp), 4)
            for name, val in zip(RANKER_FEATURE_NAMES, importances, strict=True)
        }
        return RankerTrainSummary(
            num_rows=int(x.shape[0]),
            num_groups=int(g.size),
            num_features=int(x.shape[1]),
            feature_importances=imp_map,
        )

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict raw ranking scores as float32."""
        if self.model is None:
            raise RuntimeError("LightGBMRanker must be fitted before predict()")
        x = np.asarray(features, dtype=np.float32)
        if x.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        preds = self.model.predict(x)
        return np.asarray(preds, dtype=np.float32).reshape(-1)

    @property
    def booster(self) -> Any:
        if self.model is None:
            raise RuntimeError("LightGBMRanker has not been fitted yet")
        return self.model.booster_
