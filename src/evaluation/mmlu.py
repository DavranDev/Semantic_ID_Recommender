"""MMLU subset evaluation via lm-evaluation-harness."""

from __future__ import annotations

import logging
import os
from statistics import mean
from typing import Any, Sequence

from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

from src.evaluation.common import MMLU_TASKS

logger = logging.getLogger(__name__)


def evaluate_mmlu(
    model,
    tokenizer,
    model_family: str,
    tasks: Sequence[str] | None = None,
    batch_size: int | str = 1,
    num_fewshot: int = 5,
    limit: int | float | None = None,
    device: str | None = None,
) -> dict[str, float]:
    """Evaluate the configured model on the selected MMLU subcategories."""
    selected_tasks = list(tasks or MMLU_TASKS)
    backend = "seq2seq" if model_family == "seq2seq" else "causal"
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend=backend,
        batch_size=batch_size,
        device=device,
    )

    try:
        output = simple_evaluate(
            model=lm,
            tasks=selected_tasks,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            device=device,
            limit=limit,
            log_samples=False,
            verbosity="WARNING",
        )
    except ConnectionError as exc:
        cache_root = (
            os.environ.get("HF_DATASETS_CACHE")
            or os.path.join(os.environ.get("HF_HOME", "models"), "datasets")
        )
        raise RuntimeError(
            "MMLU is unavailable in offline mode. Prefetch the eval datasets into "
            f"{cache_root} by running `SID_PREFETCH_EVAL_DATA=1 bash jobs/setup_env.sh` "
            "on Grace, then rerun eval."
        ) from exc

    results = output.get("results", {})
    accuracies: dict[str, float] = {}
    for task_name in selected_tasks:
        task_metrics = results.get(task_name, {})
        accuracy = _extract_accuracy(task_metrics)
        accuracies[task_name] = accuracy

    mean_accuracy = mean(accuracies.values()) if accuracies else 0.0
    return {
        "mmlu_accuracy": float(mean_accuracy),
        **{f"mmlu/{task}": float(value) for task, value in accuracies.items()},
    }


def _extract_accuracy(task_metrics: dict[str, Any]) -> float:
    for key in ("acc,none", "acc_norm,none", "acc", "exact_match,none"):
        if key in task_metrics:
            return float(task_metrics[key])
    for key, value in task_metrics.items():
        if str(key).startswith("acc"):
            return float(value)
    raise KeyError(f"Could not find an accuracy metric in {task_metrics}")
