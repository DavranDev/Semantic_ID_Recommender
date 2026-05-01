"""Semantic ID Tokenizer — maps item IDs to discrete SID token strings.

After RQ-VAE training, each item's embedding is encoded to 4 codebook indices.
SIDTokenizer wraps that mapping and provides the callable interface expected by
SeqRecDataset (src/data/seq_dataset.py:57-58).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


class SIDTokenizer:
    """Maps item IDs to Semantic ID strings like ``<SID_0_42><SID_1_128>...``.

    Item IDs are 1-indexed (0 = padding, per AmazonDatasetProcessor._remap_ids).
    Internally, ``item_codes`` is 0-indexed, so ``item_codes[item_id - 1]``
    gives the codebook indices for that item.

    Args:
        item_codes: [num_items, num_codebooks] LongTensor of codebook indices
        num_codebooks: number of RQ layers (default inferred from item_codes)
        codebook_size: entries per codebook (for generating full token list)
    """

    def __init__(
        self,
        item_codes: torch.LongTensor,
        num_codebooks: Optional[int] = None,
        codebook_size: int = 256,
    ):
        self.item_codes = item_codes  # [num_items, num_codebooks]
        self.num_codebooks = num_codebooks or item_codes.shape[1]
        self.codebook_size = codebook_size

    # ── Callable interface (for SeqRecDataset) ────────

    def __call__(self, item_id: int) -> str:
        """Convert a 1-indexed item ID to its SID string.

        >>> tok = SIDTokenizer(torch.tensor([[42, 128, 55, 201]]))
        >>> tok(1)
        '<SID_0_42><SID_1_128><SID_2_55><SID_3_201>'
        """
        codes = self.item_codes[item_id - 1]  # 1-indexed → 0-indexed
        return "".join(f"<SID_{i}_{c.item()}>" for i, c in enumerate(codes))

    # ── Factory: build from trained RQVAE model ──────

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        embeddings: torch.Tensor,
        batch_size: int = 1024,
        codebook_size: int = 256,
    ) -> SIDTokenizer:
        """Encode all item embeddings through a trained RQVAE.

        Args:
            model: trained RQVAE with an ``encode(x)`` method
            embeddings: [num_items, input_dim] item embeddings
            batch_size: encode in chunks to limit memory
            codebook_size: entries per codebook

        Returns:
            SIDTokenizer with codes for every item
        """
        model.eval()
        device = next(model.parameters()).device
        all_indices: list[torch.Tensor] = []

        for start in range(0, len(embeddings), batch_size):
            batch = embeddings[start : start + batch_size].to(device)
            indices = model.encode(batch)  # [B, num_codebooks]
            all_indices.append(indices.cpu())

        item_codes = torch.cat(all_indices, dim=0)  # [num_items, num_codebooks]
        return cls(item_codes, codebook_size=codebook_size)

    # ── Metrics ──────────────────────────────────────

    def compute_metrics(self) -> dict[str, float]:
        """Compute SID quality metrics.

        Returns:
            dict with keys:
                uniqueness      – fraction of items with unique SID tuples
                collisions      – number of items sharing a SID with another
                utilization_i   – fraction of used codes in codebook i
                avg_utilization – mean utilization across codebooks
        """
        num_items = self.item_codes.shape[0]

        # Uniqueness: how many items have a distinct SID tuple
        tuples = [tuple(row.tolist()) for row in self.item_codes]
        unique_count = len(set(tuples))
        uniqueness = unique_count / num_items
        collisions = num_items - unique_count

        # Per-codebook utilization
        utilizations: dict[str, float] = {}
        for i in range(self.num_codebooks):
            used = self.item_codes[:, i].unique().numel()
            utilizations[f"utilization_{i}"] = used / self.codebook_size

        avg_util = sum(utilizations.values()) / self.num_codebooks

        return {
            "uniqueness": uniqueness,
            "collisions": collisions,
            **utilizations,
            "avg_utilization": avg_util,
        }

    # ── Token list (for vocab extension strategy) ────

    def get_all_tokens(self) -> list[str]:
        """Return all possible SID tokens for tokenizer vocab extension.

        Returns:
            list of 1024 tokens: ``<SID_0_0>`` .. ``<SID_0_255>``,
            ``<SID_1_0>`` .. ``<SID_3_255>``
        """
        tokens: list[str] = []
        for i in range(self.num_codebooks):
            for c in range(self.codebook_size):
                tokens.append(f"<SID_{i}_{c}>")
        return tokens

    # ── Serialization ────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save tokenizer state to disk."""
        torch.save(
            {
                "item_codes": self.item_codes,
                "num_codebooks": self.num_codebooks,
                "codebook_size": self.codebook_size,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> SIDTokenizer:
        """Load tokenizer from disk."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            item_codes=state["item_codes"],
            num_codebooks=state["num_codebooks"],
            codebook_size=state["codebook_size"],
        )
