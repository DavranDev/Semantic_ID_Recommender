"""OmegaConf-based configuration helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from omegaconf import DictConfig, OmegaConf


def load_config(
    config_dir: str | Path,
    config_name: str = "base",
    overrides: Iterable[str] | None = None,
) -> DictConfig:
    """Load the repo config stack without requiring Hydra's CLI runtime.

    This keeps the same `configs/base.yaml` + config groups layout while
    avoiding Hydra/argparse compatibility issues on newer Python versions.
    """
    config_dir = Path(config_dir)
    overrides = list(overrides or [])

    base_cfg = OmegaConf.load(config_dir / f"{config_name}.yaml")
    defaults = list(base_cfg.get("defaults", []))

    group_names = {p.name for p in config_dir.iterdir() if p.is_dir()}
    group_overrides: dict[str, str] = {}
    value_overrides: list[str] = []

    for override in overrides:
        if "=" not in override:
            continue
        key, value = override.split("=", 1)
        if "." not in key and key in group_names:
            group_overrides[key] = value
        else:
            value_overrides.append(override)

    merged_parts = []
    for default in defaults:
        if default == "_self_":
            continue
        if not OmegaConf.is_dict(default):
            continue

        group, selection = next(iter(default.items()))
        selection = group_overrides.get(group, selection)
        group_cfg_path = config_dir / group / f"{selection}.yaml"
        merged_parts.append(OmegaConf.create({group: OmegaConf.load(group_cfg_path)}))

    base_cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
    if "defaults" in base_cfg:
        del base_cfg["defaults"]
    merged_parts.append(base_cfg)

    cfg = OmegaConf.merge(*merged_parts)
    for override in value_overrides:
        key, value = override.split("=", 1)
        parsed_value = OmegaConf.create(f"value: {value}")["value"]
        OmegaConf.update(cfg, key, parsed_value, merge=True)

    # Strategy configs carry backbone/training overrides under `strategy.*`.
    # Mirror the resolved values into the root sections so downstream code can
    # rely on `cfg.backbone` / `cfg.training` consistently.
    # OmegaConf.merge gives priority to the LAST argument, so strategy-specific
    # values must come second to override the base defaults.
    if "strategy" in cfg:
        if "backbone" in cfg.strategy:
            cfg.backbone = OmegaConf.merge(cfg.get("backbone", {}), cfg.strategy.backbone)
        if "training" in cfg.strategy:
            cfg.training = OmegaConf.merge(cfg.get("training", {}), cfg.strategy.training)

    return cfg


def print_config(cfg: DictConfig) -> None:
    """Pretty-print the resolved config."""
    print(OmegaConf.to_yaml(cfg, resolve=True))


def get_output_dir(cfg: DictConfig) -> Path:
    """Return the resolved output directory, creating it if needed."""
    out = Path(cfg.project.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_checkpoint_dir(cfg: DictConfig) -> Path:
    """Return the resolved checkpoint directory, creating it if needed."""
    ckpt = Path(cfg.project.checkpoint_dir)
    ckpt.mkdir(parents=True, exist_ok=True)
    return ckpt


def get_runtime_root() -> Path:
    """Return the preferred experiment runtime root.

    Priority:
      1. ``SID_RUNTIME_ROOT``
      2. ``$SCRATCH/sid-recommender`` on cluster machines
      3. local repo root
    """
    custom_root = os.environ.get("SID_RUNTIME_ROOT")
    if custom_root:
        root = Path(custom_root)
        root.mkdir(parents=True, exist_ok=True)
        return root

    scratch = os.environ.get("SCRATCH")
    if scratch:
        root = Path(scratch) / "sid-recommender"
        root.mkdir(parents=True, exist_ok=True)
        return root

    return Path.cwd()


def _runtime_subdir(name: str) -> Path:
    path = get_runtime_root() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_results_dir() -> Path:
    """Return the structured results directory."""
    return _runtime_subdir("results")


def get_runtime_checkpoint_root() -> Path:
    """Return the checkpoint root under the runtime directory."""
    return _runtime_subdir("checkpoints")


def get_device() -> str:
    """Return the best available device string."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def count_parameters(model) -> dict[str, int]:
    """Count total and trainable parameters in a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "trainable_pct": round(100 * trainable / total, 2) if total > 0 else 0,
    }
