"""Whitened residual content-aware multinomial VAE for cold-to-warm retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from scipy import sparse


class ContentVAEConfig(BaseModel):
    """Hyperparameters for ContentVAE."""

    model_config = ConfigDict(extra="forbid")

    num_items: int = Field(..., ge=2)
    content_dim: int = Field(..., ge=2)
    hidden_dim: int = Field(default=128, ge=16)
    latent_dim: int = Field(default=64, ge=8)
    dropout: float = Field(default=0.35, ge=0.0, lt=1.0)
    beta_max: float = Field(default=0.2, ge=0.0)
    use_content_residual: bool = Field(default=True)
    cold_item_dropout: float = Field(default=0.25, ge=0.0, lt=1.0)
    alignment_weight: float = Field(default=0.15, ge=0.0)
    whitening_eps: float = Field(default=1e-4, gt=0.0)
    lr: float = Field(default=2e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    batch_size: int = Field(default=128, ge=8)
    epochs: int = Field(default=12, ge=1)
    seed: int = Field(default=42)


class ContentWhitener:
    """ZCA whitener that decorrelates item content embeddings to prevent collapse."""

    def __init__(self, eps: float = 1e-4) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.whitening_matrix_: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray) -> ContentWhitener:
        x = np.asarray(embeddings, dtype=np.float64)
        mean = x.mean(axis=0, keepdims=True)
        centered = x - mean
        cov = (centered.T @ centered) / max(1, x.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        inv_sqrt = 1.0 / np.sqrt(eigvals + self.eps)
        # ZCA whitening preserves original coordinate orientation while making covariance isotropic
        w_zca = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
        self.mean_ = mean.astype(np.float32)
        self.whitening_matrix_ = w_zca.astype(np.float32)
        return self

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.whitening_matrix_ is None:
            raise RuntimeError("ContentWhitener must be fitted before transform()")
        x = np.asarray(embeddings, dtype=np.float32)
        whitened = (x - self.mean_) @ self.whitening_matrix_
        # Mild clipping + L2 normalization keeps gradients stable across extreme outliers
        norms = np.linalg.norm(whitened, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        return (whitened / norms).astype(np.float32)

    def fit_transform(self, embeddings: np.ndarray) -> np.ndarray:
        return self.fit(embeddings).transform(embeddings)

    def state_dict(self) -> dict[str, Any]:
        return {
            "eps": self.eps,
            "mean": None if self.mean_ is None else self.mean_.tolist(),
            "whitening_matrix": (
                None if self.whitening_matrix_ is None else self.whitening_matrix_.tolist()
            ),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> ContentWhitener:
        obj = cls(eps=float(state["eps"]))
        if state["mean"] is not None:
            obj.mean_ = np.asarray(state["mean"], dtype=np.float32)
        if state["whitening_matrix"] is not None:
            obj.whitening_matrix_ = np.asarray(state["whitening_matrix"], dtype=np.float32)
        return obj


class ContentVAE(nn.Module):
    """Whitened residual content-aware multinomial VAE.

    Item decoder embeddings combine a collaborative table ``V_collab`` with a residual projection
    of ZCA-whitened content embeddings ``MLP(c_tilde)``:
        ``V_i = V_collab[i] + softplus(alpha) * MLP(c_tilde[i])``

    During training, ``cold_item_dropout`` randomly zeroes ``V_collab`` for a subset of items per
    step, forcing the residual content branch to align directly with the collaborative latent space
    for accurate zero-interaction cold-start scoring. Setting ``use_content_residual=False``
    recovers a standard collaborative-only Mult-VAE baseline.

    References:
        - Liang et al., "Variational Autoencoders for Collaborative Filtering", WWW 2018
          (the multinomial VAE this model extends).
        - Volkovs et al., "DropoutNet: Addressing Cold Start in Recommender Systems",
          NeurIPS 2017 (dropping collaborative input in training: ``cold_item_dropout``).
        - Li and She, "Collaborative Variational Autoencoder for Recommender Systems", KDD 2017
          (content combined with a VAE).
        - Kessy et al., "Optimal Whitening and Decorrelation", The American Statistician, 2018
          (ZCA whitening, see ``ContentWhitener``).
    """

    def __init__(
        self,
        config: ContentVAEConfig,
        whitened_content: np.ndarray | torch.Tensor,
    ) -> None:
        super().__init__()
        self.config = config

        content_tensor = torch.as_tensor(whitened_content, dtype=torch.float32)
        if content_tensor.shape != (config.num_items, config.content_dim):
            raise ValueError(
                f"Expected whitened_content shape {(config.num_items, config.content_dim)}, "
                f"got {tuple(content_tensor.shape)}"
            )
        self.register_buffer("whitened_content", content_tensor)

        # Interaction encoder: x_u -> (mu, logvar)
        self.input_dropout = nn.Dropout(config.dropout)
        self.encoder = nn.Sequential(
            nn.Linear(config.num_items, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.Tanh(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.Tanh(),
        )
        self.fc_mu = nn.Linear(config.hidden_dim, config.latent_dim)
        self.fc_logvar = nn.Linear(config.hidden_dim, config.latent_dim)

        # Collaborative item representation + bias
        self.collab_item_emb = nn.Parameter(
            torch.empty(config.num_items, config.latent_dim).normal_(mean=0.0, std=0.05)
        )
        self.item_bias = nn.Parameter(torch.zeros(config.num_items))

        # Whitened residual content branch
        self.content_projector = nn.Sequential(
            nn.Linear(config.content_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.latent_dim),
        )
        self.residual_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # Content-profile encoder for cold-start entities with limited history
        self.profile_encoder = nn.Sequential(
            nn.Linear(config.content_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.latent_dim),
        )

    def encode(self, interactions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode normalized entity interaction vector into Gaussian posterior (mu, logvar)."""
        x = F.normalize(interactions, p=2, dim=-1)
        x = self.input_dropout(x)
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * torch.clamp(logvar, min=-10.0, max=4.0))
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def compute_item_representations(
        self,
        *,
        apply_cold_dropout: bool = False,
        whitened_content_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (blended_item_embs, content_only_embs)."""
        c_mat = (
            self.whitened_content
            if whitened_content_override is None
            else whitened_content_override
        )
        content_embs = self.content_projector(c_mat)

        if not self.config.use_content_residual:
            return self.collab_item_emb, content_embs

        gate = F.softplus(self.residual_gate)
        collab = self.collab_item_emb
        if apply_cold_dropout and self.training and self.config.cold_item_dropout > 0.0:
            keep_prob = 1.0 - self.config.cold_item_dropout
            mask = (
                torch.rand((collab.shape[0], 1), device=collab.device) < keep_prob
            ).to(collab.dtype)
            collab = collab * mask

        blended = collab + gate * content_embs
        return blended, content_embs

    def forward(
        self, interactions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(interactions)
        z = self.reparameterize(mu, logvar)
        item_embs, content_embs = self.compute_item_representations(apply_cold_dropout=True)
        logits = torch.matmul(z, item_embs.T) + self.item_bias
        return logits, mu, logvar, item_embs, content_embs

    @torch.no_grad()
    def get_user_latents(self, interactions: torch.Tensor) -> np.ndarray:
        """Deterministic latent user representations (posterior means)."""
        self.eval()
        mu, _ = self.encode(interactions)
        return mu.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def get_item_representations(self, warm_item_mask: np.ndarray | None = None) -> np.ndarray:
        """Return item embeddings; items with zero train interactions use pure content residual."""
        self.eval()
        blended, content_embs = self.compute_item_representations(apply_cold_dropout=False)
        if not self.config.use_content_residual:
            return blended.cpu().numpy().astype(np.float32)

        gate = F.softplus(self.residual_gate)
        pure_content = gate * content_embs
        if warm_item_mask is None:
            return blended.cpu().numpy().astype(np.float32)

        mask_t = torch.as_tensor(warm_item_mask, dtype=torch.bool, device=blended.device)[:, None]
        combined = torch.where(mask_t, blended, pure_content)
        return combined.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def score_cold_items(
        self,
        user_latents: np.ndarray,
        new_whitened_content: np.ndarray,
    ) -> np.ndarray:
        """Score arbitrary unseen cold-start items directly from whitened content embeddings."""
        self.eval()
        z = torch.as_tensor(user_latents, dtype=torch.float32, device=self.collab_item_emb.device)
        c = torch.as_tensor(
            new_whitened_content, dtype=torch.float32, device=self.collab_item_emb.device
        )
        gate = F.softplus(self.residual_gate)
        cold_item_embs = gate * self.content_projector(c)
        scores = torch.matmul(z, cold_item_embs.T)
        return scores.cpu().numpy().astype(np.float32)



class ContentVAEUserEncoder(nn.Module):
    """Deterministic user encoder (posterior mean) of a trained ContentVAE, for ONNX export.

    Input ``interactions``: ``[B, num_items]`` summed event values per item, the same row layout
    as the training interaction matrix. Output: ``[B, latent_dim]`` user latent ``mu``.
    """

    def __init__(self, vae: ContentVAE) -> None:
        super().__init__()
        self.encoder = vae.encoder
        self.fc_mu = vae.fc_mu

    def forward(self, interactions: torch.Tensor) -> torch.Tensor:
        # Same as ContentVAE.encode in eval mode (dropout is a no-op), without the logvar head
        norm = torch.sqrt((interactions * interactions).sum(dim=-1, keepdim=True))
        x = interactions / torch.clamp(norm, min=1e-12)
        return self.fc_mu(self.encoder(x))


@dataclass
class ContentVAETrainSummary:
    """Training diagnostics for ContentVAE."""

    final_loss: float
    epochs: int
    num_users: int
    num_items: int


class ContentVAETrainer:
    """Lightweight CPU-friendly trainer for ContentVAE."""

    def __init__(self, config: ContentVAEConfig, device: str = "cpu") -> None:
        self.config = config
        self.device = torch.device(device)

    def fit(
        self,
        interaction_matrix: sparse.csr_matrix,
        raw_content_embeddings: np.ndarray,
    ) -> tuple[ContentVAE, ContentWhitener, ContentVAETrainSummary]:
        """Fit ZCA ContentWhitener and train ContentVAE on CSR user-item interactions."""
        torch.manual_seed(self.config.seed)
        rng = np.random.default_rng(self.config.seed)

        whitener = ContentWhitener(eps=self.config.whitening_eps)
        whitened = whitener.fit_transform(raw_content_embeddings)

        model = ContentVAE(self.config, whitened).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        # Keep only users with at least 1 training interaction
        row_nnz = np.diff(interaction_matrix.indptr)
        active_users = np.flatnonzero(row_nnz > 0)
        if active_users.size == 0:
            raise ValueError("interaction_matrix contains no non-zero rows")

        # Identify items seen in training for alignment loss
        col_nnz = np.asarray(interaction_matrix.getnnz(axis=0))
        warm_item_mask = torch.as_tensor(col_nnz > 0, dtype=torch.bool, device=self.device)

        num_batches_per_epoch = max(1, int(np.ceil(active_users.size / self.config.batch_size)))
        total_steps = self.config.epochs * num_batches_per_epoch
        step = 0
        final_loss = 0.0

        model.train()
        for _epoch in range(self.config.epochs):
            perm = rng.permutation(active_users)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, perm.size, self.config.batch_size):
                batch_users = perm[start : start + self.config.batch_size]
                batch_dense = interaction_matrix[batch_users].toarray().astype(np.float32)
                x = torch.from_numpy(batch_dense).to(self.device)

                # Normalize target distribution per user for multinomial likelihood
                x_sum = x.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                target_dist = x / x_sum

                logits, mu, logvar, _item_embs, content_embs = model(x)
                log_probs = F.log_softmax(logits, dim=-1)
                recon_loss = -(target_dist * log_probs).sum(dim=-1).mean()

                kl_loss = -0.5 * torch.sum(
                    1.0 + logvar - mu.pow(2) - torch.exp(torch.clamp(logvar, min=-10.0, max=4.0)),
                    dim=-1,
                ).mean()

                beta = self.config.beta_max * min(1.0, (step + 1) / max(1, total_steps * 0.6))
                loss = recon_loss + beta * kl_loss

                # Align residual content branch to collaborative representations on warm items
                if (
                    self.config.use_content_residual
                    and self.config.alignment_weight > 0.0
                    and warm_item_mask.any()
                ):
                    gate = F.softplus(model.residual_gate)
                    warm_collab = model.collab_item_emb[warm_item_mask].detach()
                    warm_content = gate * content_embs[warm_item_mask]
                    align_loss = F.mse_loss(warm_content, warm_collab)
                    loss = loss + self.config.alignment_weight * align_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1
                step += 1

            final_loss = epoch_loss / max(1, n_batches)

        model.eval()
        summary = ContentVAETrainSummary(
            final_loss=final_loss,
            epochs=self.config.epochs,
            num_users=int(active_users.size),
            num_items=self.config.num_items,
        )
        return model, whitener, summary
