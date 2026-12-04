"""Two-Tower neural retrieval model with ONNX-clean UserTower and ItemTower."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

USER_STATS_DIM = 4
ITEM_STATS_DIM = 3


class TwoTowerConfig(BaseModel):
    """Hyperparameters for Two-Tower retrieval."""

    model_config = ConfigDict(extra="forbid")

    content_dim: int = Field(..., ge=2)
    vae_dim: int = Field(default=64, ge=8)
    hidden_dim: int = Field(default=128, ge=16)
    output_dim: int = Field(default=64, ge=8)
    temperature: float = Field(default=0.08, gt=0.0)
    lr: float = Field(default=2e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    batch_size: int = Field(default=256, ge=16)
    epochs: int = Field(default=8, ge=1)
    max_train_samples: int = Field(default=60_000, ge=100)
    seed: int = Field(default=42)


def _l2_normalize_onnx_safe(x: torch.Tensor) -> torch.Tensor:
    """Explicit L2 normalization that exports cleanly to ONNX with < 1e-6 numerical drift."""
    norm = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + 1e-12)
    return x / norm


class UserTower(nn.Module):
    """Encodes real-time entity session + ContentVAE latent vector into an L2-normalized vector.

    Inputs (all float32):
      - ``session_mean_emb``: ``[B, content_dim]`` mean content embedding of recent session items
      - ``session_last_emb``: ``[B, content_dim]`` content embedding of most recent item
      - ``user_stats``: ``[B, 4]`` [log1p(len), mean_event_val, log1p(recency_hrs), has_hist]
      - ``vae_latent``: ``[B, vae_dim]`` ContentVAE latent representation (zeros for cold users)
    """

    def __init__(self, config: TwoTowerConfig) -> None:
        super().__init__()
        self.config = config
        in_dim = config.content_dim * 2 + USER_STATS_DIM + config.vae_dim
        self.input_proj = nn.Linear(in_dim, config.hidden_dim)
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.fc2 = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.out_proj = nn.Linear(config.hidden_dim, config.output_dim)

    def forward(
        self,
        session_mean_emb: torch.Tensor,
        session_last_emb: torch.Tensor,
        user_stats: torch.Tensor,
        vae_latent: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([session_mean_emb, session_last_emb, user_stats, vae_latent], dim=-1)
        h = F.relu(self.norm1(self.input_proj(x)))
        h = h + F.relu(self.norm2(self.fc2(h)))
        out = self.out_proj(h)
        return _l2_normalize_onnx_safe(out)


class ItemTower(nn.Module):
    """Encodes item content embedding, item stats, and ContentVAE item vector for ANN indexing.

    Inputs (all float32):
      - ``content_emb``: ``[B, content_dim]`` item content embedding
      - ``item_stats``: ``[B, 3]`` [popularity_score, log1p(age_days), is_cold_item]
      - ``vae_item_emb``: ``[B, vae_dim]`` ContentVAE item vector (content residual for cold)
    """

    def __init__(self, config: TwoTowerConfig) -> None:
        super().__init__()
        self.config = config
        in_dim = config.content_dim + ITEM_STATS_DIM + config.vae_dim
        self.input_proj = nn.Linear(in_dim, config.hidden_dim)
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.fc2 = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.out_proj = nn.Linear(config.hidden_dim, config.output_dim)

    def forward(
        self,
        content_emb: torch.Tensor,
        item_stats: torch.Tensor,
        vae_item_emb: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([content_emb, item_stats, vae_item_emb], dim=-1)
        h = F.relu(self.norm1(self.input_proj(x)))
        h = h + F.relu(self.norm2(self.fc2(h)))
        out = self.out_proj(h)
        return _l2_normalize_onnx_safe(out)


class TwoTower(nn.Module):
    """Dual-encoder retrieval model blending collaborative ContentVAE and content features."""

    def __init__(self, config: TwoTowerConfig) -> None:
        super().__init__()
        self.config = config
        self.user_tower = UserTower(config)
        self.item_tower = ItemTower(config)

    def forward(
        self,
        session_mean_emb: torch.Tensor,
        session_last_emb: torch.Tensor,
        user_stats: torch.Tensor,
        vae_latent: torch.Tensor,
        item_content_emb: torch.Tensor,
        item_stats: torch.Tensor,
        vae_item_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        user_vec = self.user_tower(session_mean_emb, session_last_emb, user_stats, vae_latent)
        item_vec = self.item_tower(item_content_emb, item_stats, vae_item_emb)
        return user_vec, item_vec

    @torch.no_grad()
    def encode_items(
        self,
        item_content_emb: np.ndarray,
        item_stats: np.ndarray,
        vae_item_emb: np.ndarray,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Encode the entire catalog into L2-normalized float32 vectors for Qdrant indexing."""
        self.eval()
        device = next(self.item_tower.parameters()).device
        n = item_content_emb.shape[0]
        outputs: list[np.ndarray] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            c = torch.as_tensor(item_content_emb[start:end], dtype=torch.float32, device=device)
            s = torch.as_tensor(item_stats[start:end], dtype=torch.float32, device=device)
            v = torch.as_tensor(vae_item_emb[start:end], dtype=torch.float32, device=device)
            vec = self.item_tower(c, s, v)
            outputs.append(vec.cpu().numpy().astype(np.float32))
        return np.vstack(outputs)


@dataclass
class TwoTowerBatchData:
    """Chronologically prepared positive interaction tensors for Two-Tower training."""

    session_mean_emb: np.ndarray
    session_last_emb: np.ndarray
    user_stats: np.ndarray
    vae_latent: np.ndarray
    item_content_emb: np.ndarray
    item_stats: np.ndarray
    vae_item_emb: np.ndarray


@dataclass
class TwoTowerTrainSummary:
    """Training diagnostics for TwoTower."""

    final_loss: float
    epochs: int
    num_samples: int


class TwoTowerTrainer:
    """Trains TwoTower with symmetric in-batch negatives InfoNCE loss."""

    def __init__(self, config: TwoTowerConfig, device: str = "cpu") -> None:
        self.config = config
        self.device = torch.device(device)

    def fit(self, data: TwoTowerBatchData) -> tuple[TwoTower, TwoTowerTrainSummary]:
        torch.manual_seed(self.config.seed)
        rng = np.random.default_rng(self.config.seed)

        n = data.session_mean_emb.shape[0]
        if n == 0:
            raise ValueError("TwoTowerBatchData must contain at least 1 sample")

        if n > self.config.max_train_samples:
            keep = rng.choice(n, size=self.config.max_train_samples, replace=False)
            keep.sort()
            s_mean = data.session_mean_emb[keep]
            s_last = data.session_last_emb[keep]
            u_stats = data.user_stats[keep]
            u_vae = data.vae_latent[keep]
            i_cont = data.item_content_emb[keep]
            i_stats = data.item_stats[keep]
            i_vae = data.vae_item_emb[keep]
            n = self.config.max_train_samples
        else:
            s_mean = data.session_mean_emb
            s_last = data.session_last_emb
            u_stats = data.user_stats
            u_vae = data.vae_latent
            i_cont = data.item_content_emb
            i_stats = data.item_stats
            i_vae = data.vae_item_emb

        model = TwoTower(self.config).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        final_loss = 0.0
        model.train()
        for _epoch in range(self.config.epochs):
            perm = rng.permutation(n)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n, self.config.batch_size):
                idx = perm[start : start + self.config.batch_size]
                if idx.size < 2:
                    continue

                b_smean = torch.from_numpy(s_mean[idx]).to(self.device)
                b_slast = torch.from_numpy(s_last[idx]).to(self.device)
                b_ustats = torch.from_numpy(u_stats[idx]).to(self.device)
                b_uvae = torch.from_numpy(u_vae[idx]).to(self.device)
                b_icont = torch.from_numpy(i_cont[idx]).to(self.device)
                b_istats = torch.from_numpy(i_stats[idx]).to(self.device)
                b_ivae = torch.from_numpy(i_vae[idx]).to(self.device)

                # Randomly simulate cold-start users (15%) & cold items (15%) for robustness
                cold_u = (torch.rand((idx.size, 1), device=self.device) < 0.15).float()
                b_uvae = b_uvae * (1.0 - cold_u)

                user_vec, item_vec = model(
                    b_smean, b_slast, b_ustats, b_uvae, b_icont, b_istats, b_ivae
                )
                logits = torch.matmul(user_vec, item_vec.T) / self.config.temperature
                labels = torch.arange(idx.size, device=self.device)
                loss = 0.5 * (
                    F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1

            final_loss = epoch_loss / max(1, n_batches)

        model.eval()
        return model, TwoTowerTrainSummary(
            final_loss=final_loss,
            epochs=self.config.epochs,
            num_samples=n,
        )
