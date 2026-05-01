"""Evaluate recommendation metrics from saved strategy checkpoints."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.amazon_dataset import AmazonDatasetProcessor
from src.data.seq_dataset import SeqRecDataset
from src.evaluation.common import (
    experiment_name_from_cfg,
    load_result_payload,
    load_strategy_checkpoint,
    release_memory,
    save_result_payload,
)
from src.evaluation.rec_metrics import evaluate_strategy
from src.evaluation.sampling import materialize_dataset_sample
from src.utils.config import get_device, get_results_dir, load_config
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
    payload = load_or_initialize_payload(
        result_path=result_path,
        result_name=result_name,
        cfg=base_cfg,
    )

    dataset_names = resolve_dataset_names(
        requested=args.datasets,
        overrides=overrides,
        payload=payload,
    )
    if not dataset_names:
        raise ValueError("No datasets found to evaluate. Pass data=<dataset> or --datasets.")

    if args.checkpoint_path and len(dataset_names) != 1:
        raise ValueError("--checkpoint-path can only be used when evaluating exactly one dataset.")

    device = get_device()
    logger.info(
        "Evaluating recommendation metrics for %s on split=%s datasets=%s using device=%s",
        result_name,
        args.split,
        dataset_names,
        device,
    )

    payload.setdefault("recommendation_eval", {})
    payload.setdefault("split_evaluations", {})
    payload["split_evaluations"].setdefault(args.split, {})

    for dataset_name in dataset_names:
        cfg = load_config(config_dir, overrides=_dataset_overrides(overrides, dataset_name))
        processor = AmazonDatasetProcessor(cfg)
        processed = processor.load_processed()

        dataset_payload = payload.setdefault("datasets", {}).setdefault(dataset_name, {})
        checkpoint_path = str(dataset_payload.get("best_checkpoint") or "").strip()
        if not checkpoint_path:
            checkpoint_path = args.checkpoint_path or ""
        if not checkpoint_path:
            raise FileNotFoundError(
                f"No best checkpoint recorded for dataset={dataset_name} in {result_path}. "
                "Pass --checkpoint-path to seed an eval-only run."
            )

        strategy = load_strategy_checkpoint(
            cfg=cfg,
            dataset_name=dataset_name,
            checkpoint_path=checkpoint_path,
            device=device,
        )
        split_key = _items_key_for_split(args.split)
        try:
            eval_dataset = SeqRecDataset(
                processed["user_sequences"],
                processed[split_key],
                max_history_len=int(cfg.data.max_history_len),
                sid_converter=strategy.sid_tokenizer,
            )
            eval_dataset, effective_max_examples = materialize_dataset_sample(
                eval_dataset,
                requested_cap=args.max_examples,
                sample_ratio=args.sample_ratio,
                seed=int(cfg.project.seed),
            )
            eval_loader = DataLoader(
                eval_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=0,
                pin_memory=str(device).startswith("cuda"),
                collate_fn=SeqRecDataset.collate_fn,
            )

            beam_size = args.beam_size or int(cfg.eval.beam_search.beam_size)
            constrained = not args.unconstrained and bool(cfg.eval.beam_search.constrained)
            metrics = evaluate_strategy(
                strategy,
                eval_loader,
                ks=(5, 10),
                beam_size=beam_size,
                constrained=constrained,
            )
        finally:
            release_memory(strategy)
            strategy = None

        dataset_payload.setdefault("status", "completed")
        dataset_payload.setdefault("best_checkpoint", checkpoint_path)

        eval_record = {
            "checkpoint_path": checkpoint_path,
            "split": args.split,
            "beam_size": beam_size,
            "constrained": constrained,
            "max_examples": effective_max_examples,
            "sample_ratio": args.sample_ratio,
            "evaluated_at": utcnow(),
            **metrics,
        }
        payload["split_evaluations"][args.split][dataset_name] = eval_record
        if args.split == "val":
            payload["recommendation_eval"][dataset_name] = eval_record
        save_result_payload(result_path, payload)
        logger.info(
            "Updated %s recommendation metrics for %s in %s",
            args.split,
            dataset_name,
            result_path,
        )


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-tag", default=None)
    parser.add_argument("--result-path", default=None)
    parser.add_argument("--datasets", default=None, help="Optional comma-separated subset to evaluate.")
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional checkpoint path used to seed an eval-only result JSON.",
    )
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--sample-ratio", type=float, default=None)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--unconstrained", action="store_true")
    return parser.parse_known_args()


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


def load_or_initialize_payload(
    result_path: Path,
    result_name: str,
    cfg,
) -> dict:
    if result_path.exists():
        return load_result_payload(result_path)

    payload = {
        "experiment_name": result_name,
        "checkpoint_group": str(cfg.strategy.name),
        "strategy": str(cfg.strategy.type),
        "strategy_name": str(cfg.strategy.name),
        "backbone": str(cfg.backbone.name),
        "backbone_model_id": str(cfg.backbone.model_id),
        "datasets": {},
        "recommendation_eval": {},
        "status": "completed",
    }
    save_result_payload(result_path, payload)
    return payload


def resolve_dataset_names(
    requested: str | None,
    overrides: list[str],
    payload: dict,
) -> list[str]:
    if requested:
        return [name.strip() for name in requested.split(",") if name.strip()]

    explicit_dataset = _explicit_dataset_override(overrides)
    if explicit_dataset is not None:
        return [explicit_dataset]

    return list(payload.get("datasets", {}).keys())


def _dataset_overrides(overrides: list[str], dataset_name: str) -> list[str]:
    dataset_free_overrides = [override for override in overrides if not override.startswith("data=")]
    return [*dataset_free_overrides, f"data={dataset_name}"]


def _explicit_dataset_override(overrides: list[str]) -> str | None:
    for override in overrides:
        if override.startswith("data="):
            return override.split("=", 1)[1].strip() or None
    return None


def _items_key_for_split(split: str) -> str:
    if split == "val":
        return "val_items"
    if split == "test":
        return "test_items"
    raise ValueError(f"Unsupported split: {split}")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
