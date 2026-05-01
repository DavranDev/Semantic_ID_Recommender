"""Recommendation metrics used during training and result aggregation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from torch.utils.data import DataLoader


def hit_rate_at_k(predictions: Sequence[int], target: int, k: int) -> float:
    """Compute hit rate at ``k`` for one ranked prediction list."""
    return float(target in predictions[:k])


def ndcg_at_k(predictions: Sequence[int], target: int, k: int) -> float:
    """Compute nDCG at ``k`` for one ranked prediction list."""
    try:
        rank = predictions[:k].index(target)
    except ValueError:
        return 0.0
    return 1.0 / math.log2(rank + 2.0)


def compute_rec_metrics(
    ranked_predictions: Iterable[Sequence[int]],
    targets: Iterable[int],
    ks: Sequence[int] = (5, 10),
) -> dict[str, float]:
    """Aggregate HR/nDCG metrics over a batch or full evaluation set."""
    predictions_list = list(ranked_predictions)
    targets_list = list(targets)
    if len(predictions_list) != len(targets_list):
        raise ValueError("predictions and targets must have the same length")
    if not predictions_list:
        return {f"{metric}_{k}": 0.0 for metric in ("hr", "ndcg") for k in ks}

    metrics: dict[str, float] = {}
    for k in ks:
        hr = sum(hit_rate_at_k(preds, target, k) for preds, target in zip(predictions_list, targets_list))
        ndcg = sum(ndcg_at_k(preds, target, k) for preds, target in zip(predictions_list, targets_list))
        metrics[f"hr_{k}"] = hr / len(predictions_list)
        metrics[f"ndcg_{k}"] = ndcg / len(predictions_list)
    return metrics


def evaluate_strategy(
    strategy: Any,
    dataloader: DataLoader,
    ks: Sequence[int] = (5, 10),
    beam_size: int = 20,
    constrained: bool = True,
    max_examples: int | None = None,
) -> dict[str, float]:
    """Run recommendation evaluation by calling ``strategy.generate`` per sample."""
    ranked_predictions: list[list[int]] = []
    targets: list[int] = []

    for batch in dataloader:
        histories = batch["history_sids"]
        target_ids = batch["target_id"].tolist()

        for history_sids, target_id in zip(histories, target_ids):
            predictions = strategy.generate(
                history_sids,
                beam_size=beam_size,
                constrained=constrained,
            )
            ranked_predictions.append(list(predictions))
            targets.append(int(target_id))

            if max_examples is not None and len(targets) >= max_examples:
                return compute_rec_metrics(ranked_predictions, targets, ks=ks)

    return compute_rec_metrics(ranked_predictions, targets, ks=ks)
