"""Shared helpers for Phase 5 language and weight evaluation."""

from __future__ import annotations

import gc
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from peft import PeftModel
except ImportError:  # pragma: no cover
    PeftModel = None

from src.rqvae import SIDTokenizer
from src.strategies import build_strategy
from src.utils.config import get_device, get_results_dir

logger = logging.getLogger(__name__)

MMLU_TASKS = [
    "mmlu_abstract_algebra",
    "mmlu_anatomy",
    "mmlu_college_chemistry",
    "mmlu_marketing",
    "mmlu_professional_law",
    "mmlu_world_religions",
]


@dataclass
class LanguageModelBundle:
    """Model bundle used for perplexity and MMLU evaluation."""

    model: torch.nn.Module
    tokenizer: Any
    model_family: str
    source: str


def experiment_name_from_cfg(cfg: DictConfig) -> str:
    """Reproduce the result-file experiment naming convention."""
    name = str(cfg.strategy.name)
    if "lora" in cfg.strategy and "rank" in cfg.strategy.lora:
        return f"{name}_r{int(cfg.strategy.lora.rank)}"
    return name


def get_result_json_path(cfg: DictConfig) -> Path:
    """Return the structured results JSON path for an experiment."""
    return get_results_dir() / f"{experiment_name_from_cfg(cfg)}.json"


def load_result_payload(path: str | Path) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_result_payload(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_sid_tokenizer(dataset_name: str) -> SIDTokenizer:
    """Load the Phase 2 SID tokenizer for a dataset."""
    path = Path("data") / dataset_name / "processed" / "sid_tokenizer.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing SID tokenizer at {path}. Run scripts/03_train_rqvae.py first."
        )
    return SIDTokenizer.load(path)


def load_strategy_checkpoint(
    cfg: DictConfig,
    dataset_name: str,
    checkpoint_path: str | Path,
    device: str | None = None,
) -> Any:
    """Instantiate a strategy for one dataset and load a saved checkpoint."""
    sid_tokenizer = load_sid_tokenizer(dataset_name)
    strategy = build_strategy(cfg, sid_tokenizer, device=device or get_device(), auto_setup=False)
    strategy.load_checkpoint(checkpoint_path)
    return strategy


def get_language_model_bundle(strategy: Any, merge_lora: bool = False) -> LanguageModelBundle:
    """Return the model/tokenizer pair that should be used for language evaluation."""
    if str(strategy.strategy_cfg.type) == "cross_attention":
        if strategy.backbone_model is None or strategy.tokenizer is None:
            raise RuntimeError("Cross-attention strategy is not fully initialized.")
        return LanguageModelBundle(
            model=strategy.backbone_model,
            tokenizer=strategy.tokenizer,
            model_family=strategy.model_family,
            source="frozen_backbone",
        )

    if strategy.model is None or strategy.tokenizer is None:
        raise RuntimeError("Strategy model is not initialized.")

    model = strategy.model
    if merge_lora and PeftModel is not None and isinstance(model, PeftModel):
        logger.info("Merging LoRA adapter weights into the base model for evaluation.")
        model = model.merge_and_unload()
        if not str(strategy.device).startswith("cuda"):
            model.to(strategy.device)

    return LanguageModelBundle(
        model=model,
        tokenizer=strategy.tokenizer,
        model_family=strategy.model_family,
        source="adapted_model",
    )


def load_base_language_model(
    cfg: DictConfig,
    device: str | None = None,
) -> LanguageModelBundle:
    """Load the untouched backbone model for delta comparisons."""
    model_family = "seq2seq" if "t5" in str(cfg.backbone.model_id).lower() else "causal"
    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})

    model_cls = AutoModelForSeq2SeqLM if model_family == "seq2seq" else AutoModelForCausalLM
    load_kwargs: dict[str, Any] = {}
    runtime_device = device or get_device()
    if runtime_device.startswith("cuda") and bool(cfg.training.get("bf16", False)):
        load_kwargs["torch_dtype"] = torch.bfloat16

    model = model_cls.from_pretrained(cfg.backbone.model_id, **load_kwargs)
    model.to(runtime_device)
    model.eval()
    return LanguageModelBundle(
        model=model,
        tokenizer=tokenizer,
        model_family=model_family,
        source="base_model",
    )


def release_memory(*objects: Any) -> None:
    """Best-effort cleanup between heavyweight eval stages."""
    seen: set[int] = set()
    for obj in objects:
        _move_to_cpu(obj, seen)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _move_to_cpu(obj: Any, seen: set[int]) -> None:
    """Recursively offload modules/tensors to CPU before cache cleanup."""
    if obj is None:
        return

    obj_id = id(obj)
    if obj_id in seen:
        return
    seen.add(obj_id)

    if isinstance(obj, torch.nn.Module):
        try:
            obj.to("cpu")
        except Exception:
            logger.debug("Could not move module %s to CPU during cleanup.", type(obj).__name__)
        return

    if isinstance(obj, torch.Tensor):
        try:
            if obj.is_cuda:
                obj.cpu()
        except Exception:
            logger.debug("Could not move tensor to CPU during cleanup.")
        return

    if isinstance(obj, dict):
        for value in obj.values():
            _move_to_cpu(value, seen)
        return

    if isinstance(obj, (list, tuple, set)):
        for value in obj:
            _move_to_cpu(value, seen)
        return

    if hasattr(obj, "__dict__"):
        for value in vars(obj).values():
            _move_to_cpu(value, seen)
