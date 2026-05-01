"""Helpers for scaling evaluation workloads without changing model logic."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset, Subset


def normalize_sample_ratio(sample_ratio: float | None) -> float | None:
    """Validate an optional sampling ratio."""
    if sample_ratio is None:
        return None

    ratio = float(sample_ratio)
    if ratio <= 0.0 or ratio > 1.0:
        raise ValueError("sample_ratio must be in the interval (0, 1].")
    return ratio


def resolve_sample_cap(
    total_items: int,
    requested_cap: int | None = None,
    sample_ratio: float | None = None,
) -> int | None:
    """Resolve an integer cap after applying an optional sampling ratio."""
    if total_items < 0:
        raise ValueError("total_items must be non-negative.")

    effective_cap = None if requested_cap is None else int(requested_cap)
    if effective_cap is not None and effective_cap <= 0:
        raise ValueError("requested_cap must be positive when provided.")

    ratio = normalize_sample_ratio(sample_ratio)
    if ratio is None or ratio == 1.0:
        return effective_cap

    base_cap = total_items
    if effective_cap is not None:
        base_cap = min(effective_cap, total_items) if total_items > 0 else effective_cap

    return max(1, int(base_cap * ratio)) if base_cap > 0 else 0


def scale_eval_limit(limit: int | float | None, sample_ratio: float | None = None) -> int | float | None:
    """Scale an lm-eval limit by an optional sampling ratio."""
    ratio = normalize_sample_ratio(sample_ratio)
    if ratio is None or ratio == 1.0:
        return limit

    if limit is None:
        return ratio

    if isinstance(limit, int):
        return max(1, int(limit * ratio))

    return float(limit) * ratio


def materialize_dataset_sample(
    dataset: Dataset[Any],
    requested_cap: int | None = None,
    sample_ratio: float | None = None,
    seed: int = 42,
) -> tuple[Dataset[Any], int | None]:
    """Return a deterministic sampled dataset instead of prefix-truncating evals.

    The previous ``max_examples`` path stopped after the first ``N`` examples in
    dataloader order, which effectively evaluated only the lowest-sorted user IDs.
    Sampling a seeded subset once keeps runs reproducible while making partial
    validation/test metrics more representative.
    """
    effective_cap = resolve_sample_cap(
        total_items=len(dataset),
        requested_cap=requested_cap,
        sample_ratio=sample_ratio,
    )
    if effective_cap is None or effective_cap >= len(dataset):
        return dataset, None

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    indices = torch.randperm(len(dataset), generator=generator)[:effective_cap].tolist()
    return Subset(dataset, indices), effective_cap
