"""Sequential recommendation datasets for LLM training.

Provides:
  - autoregressive next-item training pairs from user sequences
  - leave-one-out evaluation pairs for validation/test
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch.utils.data import Dataset


class SeqRecDataset(Dataset):
    """Dataset returning (history_item_ids, target_item_id) pairs.

    When a sid_converter callable is provided (after RQ-VAE training),
    item IDs are also converted to SID token strings.

    Args:
        user_sequences: {user_id: [item_id, ...]} chronological train sequences
        targets: {user_id: target_item_id} — val or test item
        max_history_len: truncate history to last N items (default 10)
        sid_converter: optional callable mapping item_id → SID string
    """

    def __init__(
        self,
        user_sequences: dict[int, list[int]],
        targets: dict[int, int],
        max_history_len: int = 10,
        sid_converter: Optional[Callable[[int], str]] = None,
    ):
        self.max_history_len = max_history_len
        self.sid_converter = sid_converter

        self.samples: list[tuple[list[int], int]] = []
        for uid in sorted(user_sequences.keys()):
            if uid not in targets:
                continue
            seq = user_sequences[uid]
            history = seq[-max_history_len:]
            self.samples.append((history, targets[uid]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        history, target = self.samples[idx]
        history = [int(item_id) for item_id in history]
        target = int(target)

        result = {
            "history_ids": history,
            "target_id": target,
        }

        if self.sid_converter is not None:
            result["history_sids"] = [self.sid_converter(iid) for iid in history]
            result["target_sid"] = self.sid_converter(target)

        return result

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        """Custom collate that left-pads variable-length histories."""
        max_len = max(len(b["history_ids"]) for b in batch)

        padded_histories = []
        for b in batch:
            h = b["history_ids"]
            padded_histories.append([0] * (max_len - len(h)) + h)

        result = {
            "history_ids": torch.LongTensor(padded_histories),
            "target_id": torch.LongTensor([b["target_id"] for b in batch]),
        }

        if "history_sids" in batch[0]:
            result["history_sids"] = [b["history_sids"] for b in batch]
            result["target_sid"] = [b["target_sid"] for b in batch]

        return result


class NextItemTrainDataset(Dataset):
    """Autoregressive next-item training pairs built from train sequences.

    For a sequence ``[i1, i2, i3, i4]`` this dataset emits:
      - history=[i1],       target=i2
      - history=[i1, i2],   target=i3
      - history=[i2, i3],   target=i4   (if ``max_history_len`` is 2)
    """

    def __init__(
        self,
        user_sequences: dict[int, list[int]],
        max_history_len: int = 10,
        sid_converter: Optional[Callable[[int], str]] = None,
    ):
        self.max_history_len = max_history_len
        self.sid_converter = sid_converter

        self.samples: list[tuple[list[int], int]] = []
        for uid in sorted(user_sequences.keys()):
            seq = user_sequences[uid]
            if len(seq) < 2:
                continue

            for target_idx in range(1, len(seq)):
                history = seq[max(0, target_idx - max_history_len) : target_idx]
                target = seq[target_idx]
                if not history:
                    continue
                self.samples.append((history, target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        history, target = self.samples[idx]
        history = [int(item_id) for item_id in history]
        target = int(target)

        result = {
            "history_ids": history,
            "target_id": target,
        }

        if self.sid_converter is not None:
            result["history_sids"] = [self.sid_converter(iid) for iid in history]
            result["target_sid"] = self.sid_converter(target)

        return result

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        return SeqRecDataset.collate_fn(batch)
