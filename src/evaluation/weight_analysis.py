"""Weight-delta analysis for adapted language models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch

logger = logging.getLogger(__name__)

ATTN_PATTERNS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "self_attn",
    "encoder_attn",
    ".q.",
    ".k.",
    ".v.",
)
FFN_PATTERNS = (
    "up_proj",
    "down_proj",
    "gate_proj",
    "wi",
    "wo",
    "ffn",
    "mlp",
    "fc1",
    "fc2",
    "DenseReluDense",
)


def analyze_weight_deltas(
    adapted_model: torch.nn.Module,
    base_model: torch.nn.Module,
    save_dir: str | Path,
    run_name: str,
    max_singular_values: int = 128,
    fro_threshold: float = 0.90,
) -> dict[str, Any]:
    """Compare adapted and base weights and save an SVD decay plot + JSON."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    base_params = _collect_analyzable_params(base_model)
    adapted_params = _collect_analyzable_params(adapted_model)

    shared_names = sorted(set(base_params).intersection(adapted_params))
    summaries = []
    all_singular_values: list[float] = []
    skipped: list[str] = []

    for name in shared_names:
        adapted_tensor = adapted_params[name]
        base_tensor = base_params[name]
        if adapted_tensor.shape != base_tensor.shape:
            logger.warning(
                "Skipping %s: shape mismatch between adapted=%s and base=%s.",
                name,
                tuple(adapted_tensor.shape),
                tuple(base_tensor.shape),
            )
            skipped.append(name)
            continue

        delta = (adapted_tensor - base_tensor).float()
        singular_values, approximate = _singular_values(delta, max_rank=max_singular_values)
        effective_rank = _effective_rank(singular_values, threshold=fro_threshold)
        fro_norm = float(torch.linalg.norm(delta).item())
        all_singular_values.extend(float(value) for value in singular_values.tolist())
        summaries.append(
            {
                "name": name,
                "shape": list(delta.shape),
                "fro_norm": fro_norm,
                "effective_rank": effective_rank,
                "approximate": approximate,
                "singular_values": [float(value) for value in singular_values.tolist()],
            }
        )

    combined_singular_values = sorted(all_singular_values, reverse=True)
    overall_effective_rank = _effective_rank(
        torch.tensor(combined_singular_values, dtype=torch.float32),
        threshold=fro_threshold,
    )

    json_path = save_dir / f"{run_name}.json"
    plot_path = save_dir / f"{run_name}.pdf"

    payload = {
        "run_name": run_name,
        "num_matrices": len(summaries),
        "effective_rank": overall_effective_rank,
        "top_singular_values": combined_singular_values[:max_singular_values],
        "matrices": summaries,
    }
    if skipped:
        payload["skipped_matrices"] = skipped
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    _plot_singular_value_decay(combined_singular_values, plot_path, title=run_name)
    return {
        "effective_rank": float(overall_effective_rank),
        "num_analyzed_matrices": float(len(summaries)),
        "weight_analysis_path": str(json_path),
        "svd_plot_path": str(plot_path),
    }


def _collect_analyzable_params(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Materialize analyzable 2D weights to dense CPU tensors.

    Adapted checkpoints can carry bitsandbytes 4-bit packed weights (via a
    saved ``quantization_config``); those need dequantizing before they can
    be subtracted against the full-precision base model.
    """
    collected: dict[str, torch.Tensor] = {}
    for name, parameter in model.named_parameters():
        if not _is_analyzable_matrix(name, parameter):
            continue
        tensor = _materialize_dense(parameter)
        if tensor is None or tensor.ndim != 2:
            continue
        collected[name] = tensor
    return collected


def _materialize_dense(parameter: torch.nn.Parameter) -> torch.Tensor | None:
    """Return a dense CPU tensor with the parameter's logical shape."""
    quant_state = getattr(parameter, "quant_state", None)
    if quant_state is not None:
        try:
            import bitsandbytes.functional as bnb_functional  # type: ignore
        except ImportError:
            logger.warning(
                "bitsandbytes is required to dequantize a 4-bit parameter for weight analysis."
            )
            return None
        try:
            dense = bnb_functional.dequantize_4bit(parameter.data, quant_state)
        except Exception as exc:  # noqa: BLE001 - we want to skip on any bnb failure
            logger.warning("Could not dequantize 4-bit parameter: %s", exc)
            return None
        return dense.detach().to(device="cpu", dtype=torch.float32)

    return parameter.detach().to(device="cpu", dtype=torch.float32)


def _is_analyzable_matrix(name: str, parameter: torch.nn.Parameter) -> bool:
    quant_state = getattr(parameter, "quant_state", None)
    if quant_state is not None:
        logical_shape = getattr(quant_state, "shape", None)
        if logical_shape is None or len(tuple(logical_shape)) != 2:
            return False
    elif parameter.ndim != 2:
        return False
    lowered = name.lower()
    if "embed" in lowered or "lm_head" in lowered:
        return False
    return any(pattern in lowered for pattern in ATTN_PATTERNS + FFN_PATTERNS)


def _singular_values(matrix: torch.Tensor, max_rank: int) -> tuple[torch.Tensor, bool]:
    if matrix.numel() == 0:
        return torch.empty(0), False
    if torch.count_nonzero(matrix).item() == 0:
        return torch.zeros(1), False

    rank_limit = min(matrix.shape)
    if rank_limit <= max_rank:
        return torch.linalg.svdvals(matrix), False

    q = min(rank_limit, max_rank)
    _, singular_values, _ = torch.svd_lowrank(matrix, q=q)
    singular_values, _ = torch.sort(singular_values, descending=True)
    return singular_values, True


def _effective_rank(singular_values: torch.Tensor, threshold: float) -> int:
    if singular_values.numel() == 0:
        return 0
    energy = singular_values.pow(2)
    total = float(energy.sum().item())
    if total <= 0:
        return 0

    cumulative = torch.cumsum(energy, dim=0) / total
    indices = torch.nonzero(cumulative >= threshold, as_tuple=False)
    if indices.numel() == 0:
        return int(singular_values.numel())
    return int(indices[0].item() + 1)


def _plot_singular_value_decay(values: list[float], path: Path, title: str) -> None:
    if not values:
        values = [0.0]

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(values) + 1), values, linewidth=2)
    if any(value > 0 for value in values):
        plt.yscale("log")
    plt.xlabel("Singular Value Rank")
    plt.ylabel("Singular Value Magnitude")
    plt.title(f"SVD Decay: {title}")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    logger.info("Wrote %s", path)
