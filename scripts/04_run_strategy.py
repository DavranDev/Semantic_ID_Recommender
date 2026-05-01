"""Train one SID integration strategy on one or both datasets.

Usage:
    python scripts/04_run_strategy.py strategy=lora_t5
    python scripts/04_run_strategy.py strategy=qlora_llama strategy.lora.rank=16
    python scripts/04_run_strategy.py data=beauty strategy=cross_attn_t5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.amazon_dataset import AmazonDatasetProcessor
from src.rqvae import SIDTokenizer
from src.strategies import build_strategy
from src.training import StrategyTrainer
from src.utils.config import (
    get_device,
    get_results_dir,
    get_runtime_checkpoint_root,
    load_config,
    print_config,
)
from src.utils.logging import finish_run_logging, init_run_logging
from src.utils.reproducibility import seed_everything

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    args, raw_overrides = parse_args()
    datasets, overrides = _extract_dataset_selection(raw_overrides)
    config_dir = Path(__file__).resolve().parent.parent / "configs"

    base_cfg = load_config(config_dir, overrides=overrides)
    seed_everything(base_cfg.project.seed)
    checkpoint_group = _experiment_name(base_cfg)
    result_name, results_path = _resolve_result_output(
        args=args,
        default_name=checkpoint_group,
    )
    checkpoints_root = get_runtime_checkpoint_root() / checkpoint_group
    is_main_process = _is_main_process()

    result_payload: dict = {
        "experiment_name": result_name,
        "checkpoint_group": checkpoint_group,
        "strategy": str(base_cfg.strategy.type),
        "strategy_name": str(base_cfg.strategy.name),
        "backbone": str(base_cfg.backbone.name),
        "backbone_model_id": str(base_cfg.backbone.model_id),
        "datasets": {},
        "status": "running",
    }
    if "lora" in base_cfg.strategy and "rank" in base_cfg.strategy.lora:
        result_payload["lora_rank"] = int(base_cfg.strategy.lora.rank)
    if is_main_process:
        _write_json(results_path, result_payload)

    device = _resolve_device()
    logger.info("Running %s on datasets=%s using device=%s", result_name, datasets, device)

    for dataset_name in datasets:
        cfg = load_config(config_dir, overrides=[*overrides, f"data={dataset_name}"])
        print_config(cfg)

        processor = AmazonDatasetProcessor(cfg)
        processed = processor.load_processed()

        tokenizer_path = Path("data") / dataset_name / "processed" / "sid_tokenizer.pt"
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Missing SID tokenizer at {tokenizer_path}. "
                "Run scripts/03_train_rqvae.py for this dataset first."
            )

        sid_tokenizer = SIDTokenizer.load(tokenizer_path)
        strategy = build_strategy(cfg, sid_tokenizer, device=device, auto_setup=False)

        if is_main_process:
            init_run_logging(cfg)

        try:
            trainer = StrategyTrainer(
                cfg=cfg,
                strategy=strategy,
                dataset_name=dataset_name,
                user_sequences=processed["user_sequences"],
                val_items=processed["val_items"],
                checkpoint_dir=checkpoints_root / dataset_name,
            )
            artifacts = trainer.fit()
            result_payload["datasets"][dataset_name] = {
                "status": "completed",
                **artifacts.metrics,
                "validation_metrics": dict(artifacts.metrics),
                "train_time_sec": artifacts.train_time_sec,
                "peak_vram_gb": artifacts.peak_vram_gb,
                "optimizer_steps": artifacts.optimizer_steps,
                "epochs_completed": artifacts.epochs_completed,
                "train_samples": artifacts.train_samples,
                "val_samples": artifacts.val_samples,
                "trainable_params": artifacts.trainable_params,
                "total_params": artifacts.total_params,
                "best_checkpoint": artifacts.best_checkpoint,
                "last_checkpoint": artifacts.last_checkpoint,
            }
        except Exception as exc:
            logger.exception("Training failed for %s on %s", result_name, dataset_name)
            result_payload["datasets"][dataset_name] = {
                "status": "failed",
                "error": str(exc),
            }
            result_payload["status"] = "failed"
            if is_main_process:
                _write_json(results_path, result_payload)
            raise
        finally:
            if is_main_process:
                finish_run_logging()

        if is_main_process:
            _write_json(results_path, result_payload)

    if result_payload["status"] != "failed":
        result_payload["status"] = "completed"
    if is_main_process:
        _write_json(results_path, result_payload)
        logger.info("Saved structured results to %s", results_path)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-tag",
        default=None,
        help="Optional structured result name (written under results/<tag>.json).",
    )
    parser.add_argument(
        "--result-path",
        default=None,
        help="Optional explicit structured result JSON path.",
    )
    return parser.parse_known_args()


def _extract_dataset_selection(overrides: list[str]) -> tuple[list[str], list[str]]:
    datasets = ["beauty", "sports"]
    filtered: list[str] = []

    for override in overrides:
        if override.startswith("datasets="):
            value = override.split("=", 1)[1]
            datasets = [part.strip() for part in value.split(",") if part.strip()]
            continue
        if override.startswith("data="):
            datasets = [override.split("=", 1)[1]]
            continue
        filtered.append(override)

    return datasets, filtered


def _experiment_name(cfg) -> str:
    name = str(cfg.strategy.name)
    if "lora" in cfg.strategy and "rank" in cfg.strategy.lora:
        return f"{name}_r{int(cfg.strategy.lora.rank)}"
    return name


def _resolve_result_output(
    args: argparse.Namespace,
    default_name: str,
) -> tuple[str, Path]:
    if args.result_path:
        result_path = Path(args.result_path)
        return result_path.stem, result_path
    if args.result_tag:
        return args.result_tag, get_results_dir() / f"{args.result_tag}.json"
    return default_name, get_results_dir() / f"{default_name}.json"


def _resolve_device() -> str:
    if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
        return f"cuda:{int(os.environ['LOCAL_RANK'])}"
    return get_device()


def _is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0 and int(os.environ.get("LOCAL_RANK", "0")) == 0


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)


if __name__ == "__main__":
    main()
