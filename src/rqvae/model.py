"""Residual-Quantized Variational Autoencoder (RQ-VAE) for Semantic IDs.

Encoder MLP compresses SASRec item embeddings (768-d) to a latent space (32-d).
Four sequential VQ layers perform residual quantization, producing a 4-token
Semantic ID per item.  Decoder MLP reconstructs the original embedding for the
training loss.

Architecture follows the TIGER paper (Rajput et al., NeurIPS 2023) and the
RQ-VAE-Recommender reference implementation.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.rqvae.quantize import VectorQuantizer


class RQVAE(nn.Module):
    """Residual-Quantized VAE for generating Semantic IDs.

    Args:
        input_dim: dimension of input embeddings (768)
        encoder_dims: hidden dimensions for encoder MLP, ending with latent_dim
        decoder_dims: hidden dimensions for decoder MLP, ending with input_dim
        num_codebooks: number of residual quantization layers
        codebook_size: entries per codebook
        latent_dim: bottleneck dimension (must match last encoder_dim)
        commitment_weight: scaling for VQ commitment loss
        kmeans_init: K-means initialise codebooks on first forward
    """

    def __init__(
        self,
        input_dim: int = 768,
        encoder_dims: Sequence[int] = (512, 256, 128, 32),
        decoder_dims: Sequence[int] = (128, 256, 512, 768),
        num_codebooks: int = 4,
        codebook_size: int = 256,
        latent_dim: int = 32,
        commitment_weight: float = 0.25,
        kmeans_init: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_codebooks = num_codebooks

        # Encoder: input_dim → ... → latent_dim
        self.encoder = self._build_mlp([input_dim, *encoder_dims])

        # Residual quantizers
        self.quantizers = nn.ModuleList([
            VectorQuantizer(codebook_size, latent_dim, commitment_weight, kmeans_init)
            for _ in range(num_codebooks)
        ])

        # Decoder: latent_dim → ... → input_dim
        self.decoder = self._build_mlp([latent_dim, *decoder_dims])

    # ── Helpers ───────────────────────────────────────

    @staticmethod
    def _build_mlp(dims: Sequence[int]) -> nn.Sequential:
        """Build an MLP with BatchNorm + ReLU between layers (none on final)."""
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:          # skip activation on last layer
                layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    # ── Forward (training) ────────────────────────────

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Train-time forward pass with STE gradients.

        Args:
            x: [B, input_dim] item embeddings

        Returns:
            dict with keys:
                loss         – total loss (recon + commitment)
                recon_loss   – MSE reconstruction loss
                commit_loss  – summed commitment loss across all VQ layers
                indices      – [B, num_codebooks] codebook indices
                x_recon      – [B, input_dim] reconstructed embeddings
        """
        z_e = self.encoder(x)                       # [B, latent_dim]

        residual = z_e
        quantized_sum = torch.zeros_like(z_e)
        all_indices: list[torch.Tensor] = []
        total_vq_loss = torch.tensor(0.0, device=x.device)
        total_commit_loss = torch.tensor(0.0, device=x.device)

        for vq in self.quantizers:
            quantized_i, vq_loss_i, commit_loss_i, indices_i = vq(residual)
            residual = residual - quantized_i
            quantized_sum = quantized_sum + quantized_i
            all_indices.append(indices_i)
            total_vq_loss = total_vq_loss + vq_loss_i
            total_commit_loss = total_commit_loss + commit_loss_i

        x_recon = self.decoder(quantized_sum)       # [B, input_dim]
        recon_loss = F.mse_loss(x_recon, x)
        loss = recon_loss + total_vq_loss

        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "vq_loss": total_vq_loss,
            "commit_loss": total_commit_loss,
            "indices": torch.stack(all_indices, dim=1),  # [B, num_codebooks]
            "x_recon": x_recon,
        }

    # ── Encode (inference) ────────────────────────────

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.LongTensor:
        """Encode items to codebook indices (no gradient computation).

        Args:
            x: [B, input_dim] item embeddings

        Returns:
            indices: [B, num_codebooks] codebook indices
        """
        z_e = self.encoder(x)

        residual = z_e
        all_indices: list[torch.Tensor] = []

        for vq in self.quantizers:
            indices_i = vq.encode(residual)
            quantized_i = vq.codebook(indices_i)
            residual = residual - quantized_i
            all_indices.append(indices_i)

        return torch.stack(all_indices, dim=1)

    # ── Decode (from indices) ─────────────────────────

    @torch.no_grad()
    def decode(self, indices: torch.LongTensor) -> torch.Tensor:
        """Reconstruct embeddings from codebook indices.

        Args:
            indices: [B, num_codebooks] codebook indices

        Returns:
            x_recon: [B, input_dim]
        """
        quantized_sum = torch.zeros(indices.shape[0], self.latent_dim, device=indices.device)
        for i, vq in enumerate(self.quantizers):
            quantized_sum = quantized_sum + vq.codebook(indices[:, i])
        return self.decoder(quantized_sum)
