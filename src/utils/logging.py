"""Lightweight local logging helpers for the SID forgetting study."""

from __future__ import annotations

import logging
from typing import Any

from omegaconf import DictConfig

logger = logging.getLogger(__name__)
_SUMMARY: dict[str, Any] = {}


def init_run_logging(cfg: DictConfig) -> None:
    """Initialize local run tracking.

    The helper keeps the existing call sites simple while ensuring runs stay
    fully local and never require a remote logging backend.
    """
    parts = [str(cfg.strategy.name), str(cfg.data.name)]
    if hasattr(cfg.strategy, "lora") and hasattr(cfg.strategy.lora, "rank"):
        parts.append(f"r{cfg.strategy.lora.rank}")
    logger.info("Local run tracking enabled for %s", "_".join(parts))


def log_metrics(metrics: dict[str, Any], step: int | None = None) -> None:
    """Log metrics locally to the process log."""
    if not metrics:
        return
    if step is None:
        logger.info("Metrics: %s", metrics)
    else:
        logger.info("Metrics @ step %s: %s", step, metrics)


def log_summary(metrics: dict[str, Any]) -> None:
    """Track summary metrics in-memory and mirror them to the log."""
    if not metrics:
        return
    _SUMMARY.update(metrics)
    logger.info("Updated local summary with %d fields", len(metrics))


def finish_run_logging() -> None:
    """Finish local run tracking."""
    if _SUMMARY:
        logger.info("Final local summary: %s", _SUMMARY)
        _SUMMARY.clear()
