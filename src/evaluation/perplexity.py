"""WikiText perplexity evaluation for adapted and base language models."""

from __future__ import annotations

import logging
import math
import sys
from typing import Any

import torch
from datasets import load_dataset

from src.evaluation.sampling import resolve_sample_cap

logger = logging.getLogger(__name__)
MAX_FLOAT_LOG = math.log(sys.float_info.max)


def compute_wikitext_perplexity(
    model: torch.nn.Module,
    tokenizer: Any,
    model_family: str,
    batch_size: int = 4,
    max_length: int = 512,
    split: str = "validation",
    max_samples: int | None = None,
    sample_ratio: float | None = None,
) -> dict[str, float | bool | None]:
    """Compute token-level perplexity on WikiText-103 validation."""
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)
    texts = [
        row["text"].strip()
        for row in dataset
        if isinstance(row.get("text"), str) and row["text"].strip()
    ]
    effective_max_samples = resolve_sample_cap(
        total_items=len(texts),
        requested_cap=max_samples,
        sample_ratio=sample_ratio,
    )
    if effective_max_samples is not None:
        texts = texts[:effective_max_samples]

    if not texts:
        raise ValueError("WikiText split produced no non-empty text samples.")

    device = next(model.parameters()).device
    model.eval()
    avg_nll: float | None = 0.0
    total_tokens = 0
    nonfinite_loss_batches = 0

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}

            if model_family == "seq2seq":
                labels = tokenizer(
                    text_target=batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )["input_ids"].to(device)
                labels[labels == tokenizer.pad_token_id] = -100
                outputs = model(**encoded, labels=labels)
                token_count = int((labels != -100).sum().item())
            else:
                labels = encoded["input_ids"].clone()
                labels[encoded["attention_mask"] == 0] = -100
                outputs = model(**encoded, labels=labels)
                token_count = int(
                    (encoded["attention_mask"].sum(dim=1) - 1).clamp(min=0).sum().item()
                )

            if token_count <= 0:
                continue

            try:
                batch_nll = float(outputs.loss.item())
            except (OverflowError, RuntimeError, ValueError):
                logger.warning("WikiText batch loss could not be converted to a finite float.")
                batch_nll = float("inf")

            if not math.isfinite(batch_nll):
                nonfinite_loss_batches += 1
                avg_nll = None
                total_tokens += token_count
                continue

            if avg_nll is None:
                total_tokens += token_count
                continue

            new_total_tokens = total_tokens + token_count
            avg_nll += (batch_nll - avg_nll) * (token_count / new_total_tokens)
            total_tokens = new_total_tokens

    if total_tokens <= 0:
        raise ValueError("Perplexity evaluation saw zero valid target tokens.")

    if avg_nll is None:
        logger.warning(
            "WikiText perplexity saw %d non-finite loss batch(es); recording perplexity as null.",
            nonfinite_loss_batches,
        )
        return {
            "perplexity": None,
            "perplexity_overflow": True,
            "avg_nll": None,
            "num_tokens": float(total_tokens),
            "num_samples": float(len(texts)),
        }

    perplexity, perplexity_overflow = safe_exp_perplexity(avg_nll)
    return {
        "perplexity": perplexity,
        "perplexity_overflow": perplexity_overflow,
        "avg_nll": float(avg_nll),
        "num_tokens": float(total_tokens),
        "num_samples": float(len(texts)),
    }


def safe_exp_perplexity(avg_nll: float) -> tuple[float | None, bool]:
    """Exponentiate average NLL without crashing on pathological checkpoints."""
    if not math.isfinite(avg_nll):
        logger.warning(
            "WikiText average NLL is non-finite (%s); recording perplexity as null.",
            avg_nll,
        )
        return None, True

    if avg_nll > MAX_FLOAT_LOG:
        logger.warning(
            "WikiText average NLL %.4f is too large to exponentiate safely; "
            "recording perplexity as null and preserving avg_nll.",
            avg_nll,
        )
        return None, True

    try:
        return float(math.exp(avg_nll)), False
    except OverflowError:
        logger.warning(
            "WikiText average NLL %.4f overflowed during exponentiation; "
            "recording perplexity as null and preserving avg_nll.",
            avg_nll,
        )
        return None, True
