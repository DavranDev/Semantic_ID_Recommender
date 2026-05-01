"""Strategy implementations for Phase 3 SID integration experiments."""

from __future__ import annotations

from omegaconf import DictConfig

from src.rqvae import SIDTokenizer
from src.strategies.base import (
    BaseLMStrategy,
    BaseStrategy,
    extract_sid_tokens,
    normalize_sid_text,
)
from src.strategies.cross_attention import CrossAttentionStrategy
from src.strategies.full_finetune import FullFineTuneStrategy
from src.strategies.lora import LoRAStrategy
from src.strategies.vocab_extension import VocabularyExtensionStrategy


def build_strategy(
    cfg: DictConfig,
    sid_tokenizer: SIDTokenizer,
    device: str | None = None,
    auto_setup: bool = True,
) -> BaseStrategy:
    """Factory for strategy instances from the config name/type."""
    strategy_type = str(cfg.strategy.type)
    if strategy_type == "full_finetune":
        return FullFineTuneStrategy(cfg, sid_tokenizer, device=device, auto_setup=auto_setup)
    if strategy_type == "lora":
        return LoRAStrategy(cfg, sid_tokenizer, device=device, auto_setup=auto_setup)
    if strategy_type == "cross_attention":
        return CrossAttentionStrategy(cfg, sid_tokenizer, device=device, auto_setup=auto_setup)
    if strategy_type == "vocab_extension":
        return VocabularyExtensionStrategy(
            cfg, sid_tokenizer, device=device, auto_setup=auto_setup
        )
    raise ValueError(f"Unknown strategy type: {strategy_type}")


__all__ = [
    "BaseStrategy",
    "BaseLMStrategy",
    "CrossAttentionStrategy",
    "FullFineTuneStrategy",
    "LoRAStrategy",
    "VocabularyExtensionStrategy",
    "build_strategy",
    "extract_sid_tokens",
    "normalize_sid_text",
]
