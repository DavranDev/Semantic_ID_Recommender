"""Vector Quantization layer with K-means initialization and STE gradients.

Each VectorQuantizer maintains a single codebook. Multiple instances are
composed by RQVAE for residual quantization.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """Single-codebook vector quantizer.

    Args:
        num_embeddings: codebook size (K)
        embedding_dim: dimension of each codebook entry (D)
        commitment_weight: scaling for commitment loss
        kmeans_init: if True, initialise codebook with K-means on first forward
    """

    def __init__(
        self,
        num_embeddings: int = 256,
        embedding_dim: int = 32,
        commitment_weight: float = 0.25,
        kmeans_init: bool = True,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_weight = commitment_weight
        self.do_kmeans_init = kmeans_init

        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_embeddings, 1.0 / num_embeddings)

        # Persistent buffer — saved in state_dict so loaded models don't re-init
        self.register_buffer("_initialized", torch.tensor(not kmeans_init))

    # ── K-means initialisation ────────────────────────

    @torch.no_grad()
    def _kmeans_init(self, x: torch.Tensor, n_iters: int = 10) -> None:
        """Initialise codebook entries via K-means on *x* [N, D]."""
        K = self.num_embeddings
        N = x.shape[0]

        # Seed centroids: random sample from data
        if N >= K:
            indices = torch.randperm(N, device=x.device)[:K]
            centroids = x[indices].clone()
        else:
            # Fewer data points than codebook entries — tile and jitter
            repeats = (K // N) + 1
            pool = x.repeat(repeats, 1)[:K]
            centroids = pool.clone()
            centroids += torch.randn_like(centroids) * 0.01

        for _ in range(n_iters):
            dists = torch.cdist(x, centroids)          # [N, K]
            assignments = dists.argmin(dim=1)           # [N]

            new_centroids = torch.zeros_like(centroids)
            counts = torch.zeros(K, device=x.device)
            new_centroids.scatter_add_(0, assignments.unsqueeze(1).expand(-1, self.embedding_dim), x)
            counts.scatter_add_(0, assignments, torch.ones(N, device=x.device))

            # Avoid division by zero for empty clusters
            empty = counts == 0
            counts[empty] = 1.0
            new_centroids /= counts.unsqueeze(1)

            # Re-seed empty clusters from random data points (with replacement if needed)
            if empty.any():
                n_empty = int(empty.sum().item())
                reseed_idx = torch.randint(0, N, (n_empty,), device=x.device)
                new_centroids[empty] = x[reseed_idx]

            centroids = new_centroids

        self.codebook.weight.data.copy_(centroids)
        self._initialized.fill_(True)

    # ── Forward / Encode ──────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.LongTensor]:
        """Quantize input vectors.

        Args:
            x: [B, D] continuous vectors

        Returns:
            quantized: [B, D] quantized vectors (STE — gradients flow through x)
            vq_loss: scalar total VQ loss
            commit_loss: scalar encoder commitment loss
            indices: [B] codebook indices
        """
        if self.training and not self._initialized:
            self._kmeans_init(x)

        # L2 nearest-neighbour lookup
        dists = torch.cdist(x.unsqueeze(0), self.codebook.weight.unsqueeze(0)).squeeze(0)  # [B, K]
        indices = dists.argmin(dim=1)                                                       # [B]
        quantized = self.codebook(indices)                                                  # [B, D]

        # Standard VQ-VAE losses:
        # - codebook_loss moves the embedding vectors toward encoder outputs
        # - commit_loss keeps encoder outputs close to the selected embeddings
        codebook_loss = F.mse_loss(quantized, x.detach())
        commit_loss = F.mse_loss(x, quantized.detach()) * self.commitment_weight
        vq_loss = codebook_loss + commit_loss

        # Straight-Through Estimator
        quantized_st = x + (quantized - x).detach()

        return quantized_st, vq_loss, commit_loss, indices

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.LongTensor:
        """Return codebook indices without computing gradients.

        Args:
            x: [B, D] continuous vectors

        Returns:
            indices: [B] codebook indices
        """
        dists = torch.cdist(x.unsqueeze(0), self.codebook.weight.unsqueeze(0)).squeeze(0)
        return dists.argmin(dim=1)
