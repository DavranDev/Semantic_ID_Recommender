"""Evaluate language retention and weight deltas for trained strategy checkpoints."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.common import (
    experiment_name_from_cfg,
    get_language_model_bundle,
    load_base_language_model,
    load_result_payload,
    load_strategy_checkpoint,
    release_memory,
    save_result_payload,
)
from src.evaluation.mmlu import evaluate_mmlu
from src.evaluation.perplexity import compute_wikitext_perplexity
from src.evaluation.sampling import scale_eval_limit
from src.evaluation.weight_analysis import analyze_weight_deltas
from src.utils.config import get_device, get_results_dir, load_config, print_config
from src.utils.reproducibility import seed_everything

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args, overrides = parse_args()

    config_dir = Path(__file__).resolve().parent.parent / "configs"
    base_cfg = load_config(config_dir, overrides=overrides)
    seed_everything(base_cfg.project.seed)

    result_name, result_path = resolve_result_output(
        cfg=base_cfg,
        result_tag=args.result_tag,
        result_path=args.result_path,
    )
    if not result_path.exists():
        raise FileNotFoundError(
            f"Missing experiment results at {result_path}. Run scripts/04_run_strategy.py first."
        )

    payload = load_result_payload(result_path)
    payload.setdefault("language_retention", {})
    device = get_device()
    dataset_names = list(payload.get("datasets", {}).keys())
    if args.datasets:
        requested = {name.strip() for name in args.datasets.split(",") if name.strip()}
        dataset_names = [name for name in dataset_names if name in requested]
    else:
        requested_dataset = _explicit_dataset_override(overrides)
        if requested_dataset is not None:
            dataset_names = [name for name in dataset_names if name == requested_dataset]

    if not dataset_names:
        raise ValueError("No datasets found to evaluate in the result JSON.")

    logger.info("Evaluating %s on datasets=%s using device=%s", experiment_name_from_cfg(base_cfg), dataset_names, device)
    mmlu_limit = scale_eval_limit(args.mmlu_limit, args.sample_ratio)

    metric_cfg = load_config(
        config_dir,
        overrides=_eval_overrides(overrides, dataset_names[0], disable_quantization=args.disable_quantization),
    )
    print_config(metric_cfg)
    base_bundle = load_base_language_model(metric_cfg, device=device)
    try:
        base_perplexity = compute_wikitext_perplexity(
            base_bundle.model,
            base_bundle.tokenizer,
            base_bundle.model_family,
            batch_size=args.perplexity_batch_size,
            max_length=int(metric_cfg.backbone.max_seq_len),
            max_samples=args.perplexity_max_samples,
            sample_ratio=args.sample_ratio,
        )
        base_mmlu = evaluate_mmlu(
            base_bundle.model,
            base_bundle.tokenizer,
            base_bundle.model_family,
            batch_size=args.mmlu_batch_size,
            num_fewshot=args.mmlu_fewshot,
            limit=mmlu_limit,
            device=device,
        )
    finally:
        release_memory(base_bundle)
        base_bundle = None

    analysis_dir = Path(args.analysis_dir) if args.analysis_dir else get_results_dir() / "weight_analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    experiment_name = payload.get("experiment_name") or result_name

    for dataset_name in dataset_names:
        dataset_payload = payload.get("datasets", {}).get(dataset_name, {})
        checkpoint_path = dataset_payload.get("best_checkpoint")
        if not checkpoint_path:
            logger.warning("Skipping %s: no best checkpoint recorded.", dataset_name)
            continue

        cfg = load_config(
            config_dir,
            overrides=_eval_overrides(
                overrides,
                dataset_name,
                disable_quantization=args.disable_quantization,
            ),
        )

        strategy = load_strategy_checkpoint(
            cfg=cfg,
            dataset_name=dataset_name,
            checkpoint_path=checkpoint_path,
            device=device,
        )

        try:
            adapted_bundle = get_language_model_bundle(
                strategy,
                merge_lora=str(cfg.strategy.type) == "lora",
            )
            perplexity = compute_wikitext_perplexity(
                adapted_bundle.model,
                adapted_bundle.tokenizer,
                adapted_bundle.model_family,
                batch_size=args.perplexity_batch_size,
                max_length=int(cfg.backbone.max_seq_len),
                max_samples=args.perplexity_max_samples,
                sample_ratio=args.sample_ratio,
            )
            mmlu = evaluate_mmlu(
                adapted_bundle.model,
                adapted_bundle.tokenizer,
                adapted_bundle.model_family,
                batch_size=args.mmlu_batch_size,
                num_fewshot=args.mmlu_fewshot,
                limit=mmlu_limit,
                device=device,
            )

            if str(device).startswith("cuda"):
                logger.info("Offloading adapted model to CPU before weight analysis to avoid GPU OOM.")
                release_memory(adapted_bundle.model)

            base_for_analysis = load_base_language_model(cfg, device="cpu")
            try:
                weight_metrics = analyze_weight_deltas(
                    adapted_model=adapted_bundle.model,
                    base_model=base_for_analysis.model,
                    save_dir=analysis_dir,
                    run_name=f"{experiment_name}_{dataset_name}",
                    max_singular_values=args.max_singular_values,
                )
            finally:
                release_memory(base_for_analysis)
                base_for_analysis = None

            combined_metrics = {
                "perplexity": perplexity["perplexity"],
                "base_perplexity": base_perplexity["perplexity"],
                "base_perplexity_overflow": base_perplexity.get("perplexity_overflow", False),
                "perplexity_delta_pct": pct_delta(
                    perplexity["perplexity"], base_perplexity["perplexity"]
                ),
                "mmlu_accuracy": mmlu["mmlu_accuracy"],
                "base_mmlu_accuracy": base_mmlu["mmlu_accuracy"],
                "mmlu_delta_pct": pct_delta(
                    mmlu["mmlu_accuracy"], base_mmlu["mmlu_accuracy"]
                ),
                **{
                    key: value
                    for key, value in {**perplexity, **mmlu, **weight_metrics}.items()
                    if key not in {"perplexity", "mmlu_accuracy"}
                },
            }
            payload["language_retention"][dataset_name] = combined_metrics
            save_result_payload(result_path, payload)
            logger.info("Updated language_retention[%s] in %s", dataset_name, result_path)

        finally:
            release_memory(strategy)
            strategy = None


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-tag", default=None)
    parser.add_argument("--result-path", default=None)
    parser.add_argument("--analysis-dir", default=None)
    parser.add_argument("--datasets", default=None, help="Optional comma-separated subset to evaluate.")
    parser.add_argument("--perplexity-max-samples", type=int, default=None)
    parser.add_argument("--sample-ratio", type=float, default=None)
    parser.add_argument("--perplexity-batch-size", type=int, default=4)
    parser.add_argument("--mmlu-limit", type=float, default=None)
    parser.add_argument("--mmlu-batch-size", default=1)
    parser.add_argument("--mmlu-fewshot", type=int, default=5)
    parser.add_argument("--max-singular-values", type=int, default=128)
    parser.add_argument(
        "--keep-quantization",
        action="store_true",
        help="Keep any strategy quantization enabled during eval instead of loading full weights.",
    )
    args, overrides = parser.parse_known_args()
    args.disable_quantization = not args.keep_quantization
    return args, overrides


def resolve_result_output(
    cfg,
    result_tag: str | None,
    result_path: str | None,
) -> tuple[str, Path]:
    default_name = experiment_name_from_cfg(cfg)
    if result_path:
        path = Path(result_path)
        return path.stem, path
    if result_tag:
        return result_tag, get_results_dir() / f"{result_tag}.json"
    return default_name, get_results_dir() / f"{default_name}.json"


def _eval_overrides(
    overrides: list[str],
    dataset_name: str,
    disable_quantization: bool,
) -> list[str]:
    dataset_free_overrides = [override for override in overrides if not override.startswith("data=")]
    merged = [*dataset_free_overrides, f"data={dataset_name}"]
    if disable_quantization:
        merged.append("strategy.quantization.enabled=false")
    return merged


def _explicit_dataset_override(overrides: list[str]) -> str | None:
    for override in overrides:
        if override.startswith("data="):
            return override.split("=", 1)[1].strip() or None
    return None


def pct_delta(value: float | None, base: float | None) -> float | None:
    if value is None or base is None:
        return None
    if not math.isfinite(value) or not math.isfinite(base):
        return None
    if base == 0:
        return 0.0
    delta = 100.0 * ((value - base) / base)
    return delta if math.isfinite(delta) else None


if __name__ == "__main__":
    main()
