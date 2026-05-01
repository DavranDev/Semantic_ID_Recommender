"""SASRec: Self-Attentive Sequential Recommendation.

Trains a 2-layer causal transformer on user interaction sequences.
After training, exports the item embedding table (projected to export_dim)
for RQ-VAE.

Reference: Kang & McAuley, "Self-Attentive Sequential Recommendation", ICDM 2018.
"""

from __future__ import annotations

import logging
import os
import platform
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from omegaconf import DictConfig
from tqdm import tqdm

from src.utils.logging import log_metrics

logger = logging.getLogger(__name__)


# ── Datasets ───────────────────────────────────────────


class SASRecDataset(Dataset):
    """Training dataset for SASRec.

    For each user sequence [i1, i2, ..., iN], generates:
        input_seq  = [0, ..., i1, i2, ..., i_{N-1}]   (left-padded to max_seq_len)
        target_pos = [0, ..., i2, i3, ..., iN]         (next items)
        target_neg = [0, ..., r2, r3, ..., rN]         (random negatives, only if sample_negatives)

    When sample_negatives=False (softmax-CE training), target_neg is omitted to
    save data-loader time — full softmax doesn't need per-position negatives.
    """

    def __init__(
        self,
        user_sequences: dict[int, list[int]],
        num_items: int,
        max_seq_len: int,
        sample_negatives: bool = True,
    ):
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.sample_negatives = sample_negatives

        # Only keep sequences that can produce at least one next-item target.
        self.sequences = [seq for seq in user_sequences.values() if len(seq) >= 2]
        # Build set of items per user for efficient negative sampling
        self.user_item_sets = [set(seq) for seq in self.sequences]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        seq = self.sequences[idx]
        L = self.max_seq_len

        # Input = all but last, target_pos = all but first
        input_items = seq[:-1]
        target_items = seq[1:]

        # Truncate to max_seq_len
        input_items = input_items[-L:]
        target_items = target_items[-L:]

        # Left-pad with 0
        pad_len = L - len(input_items)
        input_seq = [0] * pad_len + input_items
        target_pos = [0] * pad_len + target_items

        if not self.sample_negatives:
            return (
                torch.LongTensor(input_seq),
                torch.LongTensor(target_pos),
            )

        # Sample negatives (items not in this user's history)
        item_set = self.user_item_sets[idx]
        neg_items = []
        for _ in target_items:
            neg = random.randint(1, self.num_items)
            while neg in item_set:
                neg = random.randint(1, self.num_items)
            neg_items.append(neg)
        target_neg = [0] * pad_len + neg_items

        return (
            torch.LongTensor(input_seq),
            torch.LongTensor(target_pos),
            torch.LongTensor(target_neg),
        )


class SASRecValDataset(Dataset):
    """Validation dataset: input = train sequence, target = val/test item."""

    def __init__(
        self,
        user_sequences: dict[int, list[int]],
        target_items: dict[int, int],
        num_items: int,
        max_seq_len: int,
    ):
        self.max_seq_len = max_seq_len
        self.num_items = num_items

        # Only include users present in both
        self.samples = []
        for uid in sorted(user_sequences.keys()):
            if uid in target_items:
                self.samples.append((user_sequences[uid], target_items[uid]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq, target = self.samples[idx]
        L = self.max_seq_len

        # Use full sequence (not dropping last — that's already in train)
        input_items = seq[-L:]
        pad_len = L - len(input_items)
        input_seq = [0] * pad_len + input_items

        return torch.LongTensor(input_seq), torch.LongTensor([target])


# ── Model Components ───────────────────────────────────


class PointWiseFeedForward(nn.Module):
    """Two-layer FFN with GELU activation."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class SASRecBlock(nn.Module):
    """Transformer block: MultiHeadAttention + FFN with residual + LayerNorm."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = PointWiseFeedForward(hidden_dim, dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_out, _ = self.attention(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ffn(x)
        x = self.norm2(x + ff_out)
        return x


# ── SASRec Model ───────────────────────────────────────


class SASRec(nn.Module):
    """Self-Attentive Sequential Recommendation model.

    When export_dim is provided and differs from hidden_dim, a frozen random
    Linear(hidden_dim → export_dim) projection is used at export time only.
    The projection is xavier-initialized once and never updated, preserving
    the small training capacity while matching the downstream RQ-VAE input dim.
    """

    def __init__(
        self,
        num_items: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 1,
        dropout: float = 0.5,
        max_seq_len: int = 50,
        export_dim: Optional[int] = None,
    ):
        super().__init__()
        self.num_items = num_items
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.export_dim = export_dim if export_dim is not None else hidden_dim

        self.item_embedding = nn.Embedding(
            num_items + 1, hidden_dim, padding_idx=0
        )
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)

        self.emb_dropout = nn.Dropout(dropout)
        self.emb_norm = nn.LayerNorm(hidden_dim)

        self.blocks = nn.ModuleList([
            SASRecBlock(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.output_norm = nn.LayerNorm(hidden_dim)

        if self.export_dim != hidden_dim:
            # Frozen random projection — preserves distances (Johnson-Lindenstrauss),
            # adds no new info but matches downstream RQ-VAE input dim.
            self.export_proj: Optional[nn.Linear] = nn.Linear(
                hidden_dim, self.export_dim, bias=False
            )
            for p in self.export_proj.parameters():
                p.requires_grad = False
        else:
            self.export_proj = None

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.item_embedding.weight.data[1:])
        nn.init.xavier_uniform_(self.pos_embedding.weight.data)
        if self.export_proj is not None:
            nn.init.xavier_uniform_(self.export_proj.weight.data)

    def encode(self, input_seq: torch.Tensor) -> torch.Tensor:
        """Encode item sequence through transformer stack.

        Args:
            input_seq: [B, L] item IDs (0 = padding)
        Returns:
            [B, L, hidden_dim] hidden states
        """
        B, L = input_seq.shape
        positions = torch.arange(L, device=input_seq.device).unsqueeze(0)

        x = self.item_embedding(input_seq) + self.pos_embedding(positions)
        x = self.emb_norm(self.emb_dropout(x))

        # Causal mask: True = masked (upper triangle)
        causal_mask = torch.triu(
            torch.ones(L, L, device=input_seq.device, dtype=torch.bool),
            diagonal=1,
        )
        padding_mask = input_seq == 0

        for block in self.blocks:
            x = block(x, attn_mask=causal_mask, key_padding_mask=padding_mask)

        return self.output_norm(x)

    # Back-compat alias for any external callers that use the underscore-prefixed name.
    def _encode(self, input_seq: torch.Tensor) -> torch.Tensor:
        return self.encode(input_seq)

    def forward(
        self,
        input_seq: torch.Tensor,
        target_pos: Optional[torch.Tensor] = None,
        target_neg: Optional[torch.Tensor] = None,
    ):
        """Encode the input. Optionally compute BPR pos/neg dot products.

        Returns:
            - hidden state tensor [B, L, hidden_dim] when only input_seq is provided
            - (pos_logits, neg_logits) when target_pos and target_neg are provided
              (legacy BPR API)
        """
        hidden = self.encode(input_seq)
        if target_pos is None or target_neg is None:
            return hidden

        pos_emb = self.item_embedding(target_pos)
        neg_emb = self.item_embedding(target_neg)
        pos_logits = (hidden * pos_emb).sum(dim=-1)
        neg_logits = (hidden * neg_emb).sum(dim=-1)
        return pos_logits, neg_logits

    def predict(self, input_seq: torch.Tensor) -> torch.Tensor:
        """Score all items given an input sequence.

        Args:
            input_seq: [B, L] item IDs
        Returns:
            [B, num_items+1] logits
        """
        hidden = self.encode(input_seq)
        last_hidden = hidden[:, -1, :]
        all_items = self.item_embedding.weight
        return last_hidden @ all_items.T

    def get_item_embeddings(self) -> torch.Tensor:
        """Extract the learned item embedding table, projected to export_dim.

        Returns:
            Tensor[num_items+1, export_dim] including padding at index 0.
        """
        emb = self.item_embedding.weight.detach().clone()
        if self.export_proj is not None:
            with torch.no_grad():
                emb = self.export_proj(emb)
        return emb


# ── Training Utilities ─────────────────────────────────


def compute_bpr_loss(
    pos_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """BPR loss over non-padded positions."""
    loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-8)
    denom = mask.sum().clamp_min(1.0)
    loss = (loss * mask).sum() / denom
    return loss


def compute_softmax_ce_loss(
    hidden: torch.Tensor,
    target_pos: torch.Tensor,
    item_embedding: nn.Embedding,
) -> torch.Tensor:
    """Full-softmax cross-entropy over all items at every non-padding position.

    Args:
        hidden: [B, L, D] transformer output
        target_pos: [B, L] next-item ids (0 = padding/ignore)
        item_embedding: nn.Embedding weight is used as the output projection
    Returns:
        scalar loss (mean over non-padding positions)
    """
    B, L, D = hidden.shape
    logits = hidden.reshape(B * L, D) @ item_embedding.weight.T  # [B*L, N+1]
    targets = target_pos.reshape(B * L)
    return F.cross_entropy(logits, targets, ignore_index=0)


def compute_recall_at_k(
    model: SASRec,
    val_dataset: SASRecValDataset,
    k: int = 50,
    batch_size: int = 256,
    device: str = "cuda",
) -> float:
    """Compute Recall@K on the validation set."""
    model.eval()
    hits = 0
    total = 0
    loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for input_seq, val_item in loader:
            input_seq = input_seq.to(device)
            val_item = val_item.to(device).squeeze(-1)

            logits = model.predict(input_seq)
            logits[:, 0] = -float("inf")  # exclude padding

            # Mask out items in input sequence
            for i in range(input_seq.shape[0]):
                seen = input_seq[i][input_seq[i] != 0]
                logits[i, seen] = -float("inf")

            _, topk_indices = logits.topk(k, dim=-1)
            hits += (topk_indices == val_item.unsqueeze(1)).any(dim=1).sum().item()
            total += val_item.shape[0]

    return hits / total if total > 0 else 0.0


def _worker_init_fn(worker_id: int) -> None:
    """Re-seed each DataLoader worker for correct random negative sampling."""
    seed = np.random.get_state()[1][0] + worker_id
    random.seed(seed)
    np.random.seed(seed)


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
) -> torch.optim.lr_scheduler._LRScheduler:
    """Linear warmup for `warmup_epochs` then cosine decay over the remainder."""
    warmup_epochs = max(1, int(warmup_epochs))
    cosine_epochs = max(1, int(total_epochs) - warmup_epochs)
    warmup = LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = CosineAnnealingLR(optimizer, T_max=cosine_epochs)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


def train_sasrec(
    cfg: DictConfig,
    user_sequences: dict[int, list[int]],
    val_items: dict[int, int],
    num_items: int,
    device: str = "cuda",
) -> tuple[SASRec, torch.Tensor]:
    """Full SASRec training loop.

    Returns:
        (trained_model, item_embeddings) where item_embeddings is
        Tensor[num_items, export_dim] (excluding padding row 0).
    """
    scfg = cfg.rqvae.sasrec

    loss_type = str(scfg.get("loss", "softmax_ce")).lower()
    if loss_type not in {"softmax_ce", "bpr"}:
        raise ValueError(f"Unknown sasrec loss '{loss_type}', expected 'softmax_ce' or 'bpr'")

    export_dim = int(scfg.get("export_dim", scfg.hidden_dim))

    model = SASRec(
        num_items=num_items,
        hidden_dim=int(scfg.hidden_dim),
        num_layers=int(scfg.num_layers),
        num_heads=int(scfg.num_heads),
        dropout=float(scfg.dropout),
        max_seq_len=int(scfg.max_seq_len),
        export_dim=export_dim,
    ).to(device)

    logger.info(
        "SASRec: hidden_dim=%d export_dim=%d loss=%s params=%d",
        int(scfg.hidden_dim),
        export_dim,
        loss_type,
        sum(p.numel() for p in model.parameters()),
    )

    train_dataset = SASRecDataset(
        user_sequences,
        num_items,
        int(scfg.max_seq_len),
        sample_negatives=(loss_type == "bpr"),
    )
    val_dataset = SASRecValDataset(
        user_sequences, val_items, num_items, int(scfg.max_seq_len)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(scfg.batch_size),
        shuffle=True,
        num_workers=0 if platform.system() == "Windows" else min(4, os.cpu_count() or 1),
        pin_memory=device.startswith("cuda"),
        drop_last=True,
        worker_init_fn=_worker_init_fn,
    )

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(scfg.lr),
        betas=(0.9, 0.98),
        weight_decay=float(scfg.get("weight_decay", 0.0)),
    )
    scheduler = _build_lr_scheduler(
        optimizer,
        warmup_epochs=int(scfg.get("warmup_epochs", 0)),
        total_epochs=int(scfg.epochs),
    )
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(scfg.get("grad_clip_norm", 1.0))

    best_recall = 0.0
    best_state: Optional[dict] = None
    validate_every = int(scfg.get("validate_every_epochs", 1))
    early_stop_patience = int(scfg.get("early_stop_patience", 20))
    min_epochs = int(scfg.get("min_epochs", validate_every))
    patience_counter = 0

    for epoch in range(int(scfg.epochs)):
        model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(
            train_loader,
            desc=f"SASRec Epoch {epoch + 1}/{int(scfg.epochs)}",
            leave=False,
        ):
            if loss_type == "bpr":
                input_seq, target_pos, target_neg = batch
                target_neg = target_neg.to(device)
            else:
                input_seq, target_pos = batch
            input_seq = input_seq.to(device)
            target_pos = target_pos.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if loss_type == "bpr":
                    pos_logits, neg_logits = model(input_seq, target_pos, target_neg)
                    mask = (target_pos != 0).float()
                    loss = compute_bpr_loss(pos_logits, neg_logits, mask)
                else:
                    hidden = model(input_seq)
                    loss = compute_softmax_ce_loss(hidden, target_pos, model.item_embedding)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
                optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        scheduler.step()

        avg_loss = total_loss / max(num_batches, 1)
        current_lr = optimizer.param_groups[0]["lr"]
        log_metrics(
            {"sasrec/train_loss": avg_loss, "sasrec/lr": current_lr},
            step=epoch,
        )

        # Validate every epoch (we actually want the trajectory).
        # The validate_every gate now controls only the patience-counter cadence.
        if (epoch + 1) % validate_every == 0 or epoch == int(scfg.epochs) - 1:
            recall = compute_recall_at_k(
                model, val_dataset, k=50, device=device
            )
            log_metrics({"sasrec/val_recall@50": recall}, step=epoch)
            logger.info(
                "Epoch %d: loss=%.4f lr=%.2e Recall@50=%.4f (best=%.4f)",
                epoch + 1,
                avg_loss,
                current_lr,
                recall,
                best_recall,
            )

            if recall > best_recall:
                best_recall = recall
                patience_counter = 0
                best_state = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }
            elif epoch + 1 >= min_epochs:
                patience_counter += 1
                if patience_counter >= early_stop_patience:
                    logger.info(
                        "Stopping SASRec early after %d epochs with best Recall@50=%.4f",
                        epoch + 1,
                        best_recall,
                    )
                    break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Extract embeddings (skip padding row 0)
    embeddings = model.get_item_embeddings()[1:]  # [num_items, export_dim]

    return model, embeddings
