"""Shared strategy abstractions and utilities for SID recommendation models."""

from __future__ import annotations

import json
import logging
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

try:
    from peft import PeftModel
except ImportError:  # pragma: no cover - PEFT is installed in the project env
    PeftModel = None

from src.data.prompt_templates import (
    format_llama_prompt,
    format_llama_target,
    format_t5_prompt,
    format_t5_target,
)
from src.rqvae import SIDTokenizer
from src.utils.config import get_device

logger = logging.getLogger(__name__)

SID_TOKEN_PATTERN = re.compile(r"<SID_\d+_\d+>")


def extract_sid_tokens(text: str) -> list[str]:
    """Extract atomic SID tokens from text."""
    return SID_TOKEN_PATTERN.findall(text)


def normalize_sid_text(text: str) -> str:
    """Normalize a concatenated SID string to a space-separated token sequence."""
    tokens = extract_sid_tokens(text)
    return " ".join(tokens) if tokens else text


def build_item_sid_lookup(tokenizer: SIDTokenizer) -> dict[str, list[int]]:
    """Build a reverse lookup from normalized SID text to one or more item IDs."""
    lookup: dict[str, list[int]] = {}
    for item_id in range(1, tokenizer.item_codes.shape[0] + 1):
        sid_text = normalize_sid_text(tokenizer(item_id))
        lookup.setdefault(sid_text, []).append(item_id)
    return lookup


def find_module_names(model: nn.Module, modules: Sequence[nn.Module | None]) -> list[str]:
    """Find module names for concrete module objects."""
    target_ids = {id(module) for module in modules if module is not None}
    names: list[str] = []
    for name, module in model.named_modules():
        if id(module) in target_ids:
            names.append(name)
    return names


def apply_row_gradient_mask(parameter: nn.Parameter, row_ids: Sequence[int]) -> None:
    """Zero gradients for every row except the selected row IDs."""
    if parameter.ndim == 0 or parameter.shape[0] == 0:
        return

    unique_row_ids = sorted(set(int(row_id) for row_id in row_ids))
    mask = torch.zeros(parameter.shape[0], dtype=torch.float32)
    mask[unique_row_ids] = 1.0

    def _hook(grad: torch.Tensor) -> torch.Tensor:
        grad_mask = mask.to(device=grad.device, dtype=grad.dtype)
        view_shape = [grad_mask.shape[0]] + [1] * (grad.ndim - 1)
        return grad * grad_mask.view(*view_shape)

    parameter.register_hook(_hook)


class PrefixTrie:
    """Trie over fixed-length token sequences for constrained SID decoding."""

    def __init__(self, sequences: Iterable[Sequence[int]] | None = None):
        self.root: dict[int, dict] = {}
        if sequences is not None:
            for sequence in sequences:
                self.insert(sequence)

    def insert(self, sequence: Sequence[int]) -> None:
        node = self.root
        for token in sequence:
            token = int(token)
            node = node.setdefault(token, {})

    def allowed_tokens(self, prefix: Sequence[int]) -> list[int]:
        node = self.root
        for token in prefix:
            token = int(token)
            if token not in node:
                return []
            node = node[token]
        return sorted(int(token) for token in node.keys())


class BaseStrategy(ABC):
    """Common interface for all SID integration strategies."""

    def __init__(
        self,
        cfg: DictConfig,
        sid_tokenizer: SIDTokenizer,
        device: str | None = None,
        auto_setup: bool = True,
    ):
        self.cfg = cfg
        self.sid_tokenizer = sid_tokenizer
        self.device = device or get_device()
        self.strategy_cfg = cfg.strategy
        self.training_cfg = cfg.training
        self.backbone_cfg = cfg.backbone
        self.model_family = self._infer_model_family(self.backbone_cfg.model_id)

        self.model: nn.Module | None = None
        self.tokenizer: PreTrainedTokenizerBase | None = None

        self.num_codebooks = sid_tokenizer.num_codebooks
        self.atomic_sid_tokens = sid_tokenizer.get_all_tokens()
        self.atomic_sid_to_index = {
            token: idx for idx, token in enumerate(self.atomic_sid_tokens)
        }
        self.sid_to_item_ids = build_item_sid_lookup(sid_tokenizer)
        self.valid_sid_prefix_trie = self._build_atomic_sid_prefix_trie()
        self.original_vocab_size = 0
        self.sid_token_ids: list[int] = []
        self.valid_lm_sid_prefix_trie: PrefixTrie | None = None

        if auto_setup:
            self.setup_model()

    @staticmethod
    def _infer_model_family(model_id: str) -> str:
        model_id = model_id.lower()
        return "seq2seq" if "t5" in model_id else "causal"

    def get_trainable_params(self) -> list[nn.Parameter]:
        """Return all parameters that are currently trainable."""
        if self.model is None:
            raise RuntimeError("Model has not been set up yet.")
        return [param for param in self.model.parameters() if param.requires_grad]

    def _normalize_history(self, history_sids: Sequence[str]) -> list[str]:
        return [normalize_sid_text(sid) for sid in history_sids]

    def _normalize_target(self, target_sid: str) -> str:
        return normalize_sid_text(target_sid)

    def _atomic_ids_from_sid_text(self, sid_text: str) -> list[int]:
        tokens = extract_sid_tokens(sid_text)
        if len(tokens) != self.num_codebooks:
            raise ValueError(
                f"Expected {self.num_codebooks} SID tokens, got {len(tokens)} from {sid_text!r}"
            )
        return [self.atomic_sid_to_index[token] for token in tokens]

    def _decode_item_ids(self, atomic_sid_tokens: Sequence[str]) -> list[int]:
        normalized = " ".join(atomic_sid_tokens)
        return self.sid_to_item_ids.get(normalized, [])

    def _build_atomic_sid_prefix_trie(self) -> PrefixTrie:
        """Build the constrained-decoding trie in atomic SID token-id space.

        Each codebook occupies its own contiguous slice inside
        ``self.atomic_sid_tokens``. If we accidentally insert raw code indices
        (``0..codebook_size-1`` for every position) instead of atomic token ids,
        constrained decoding silently walks the wrong branch space and can return
        no valid item candidates at all.
        """
        atomic_sequences: list[list[int]] = []
        codebook_size = int(self.sid_tokenizer.codebook_size)

        for row in self.sid_tokenizer.item_codes.tolist():
            atomic_sequence: list[int] = []
            for codebook, code in enumerate(row):
                token = self.atomic_sid_to_index[f"<SID_{codebook}_{int(code)}>"]
                lower = codebook * codebook_size
                upper = lower + codebook_size
                if not lower <= token < upper:
                    raise ValueError(
                        "Atomic SID trie token fell outside the expected codebook range: "
                        f"codebook={codebook} code={int(code)} token={token} "
                        f"expected=[{lower}, {upper})"
                    )
                atomic_sequence.append(token)
            atomic_sequences.append(atomic_sequence)

        return PrefixTrie(atomic_sequences)

    def _build_prompt(self, history_sids: Sequence[str]) -> str:
        history_sids = self._normalize_history(history_sids)
        if self.model_family == "seq2seq":
            return format_t5_prompt(history_sids)
        return format_llama_prompt(history_sids)

    def _build_target(self, target_sid: str) -> str:
        if self.model_family == "seq2seq":
            return format_t5_target(self._normalize_target(target_sid))
        # Causal BPE tokenizers (Qwen) turn a space between SID tokens into a
        # stray token (id=220 for Qwen), which breaks sid_constrained loss. Use
        # the raw no-space concatenation — each <SID_i_j> is an added special.
        tokens = extract_sid_tokens(target_sid)
        concat = "".join(tokens) if tokens else target_sid
        return format_llama_target(concat)

    def _load_tokenizer(self, add_sid_tokens: bool) -> PreTrainedTokenizerBase:
        tokenizer = AutoTokenizer.from_pretrained(
            self.backbone_cfg.model_id,
            use_fast=True,
        )
        self.original_vocab_size = len(tokenizer)

        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.add_special_tokens({"pad_token": "<pad>"})

        if add_sid_tokens:
            tokenizer.add_special_tokens(
                {"additional_special_tokens": self.atomic_sid_tokens}
            )
            self.sid_token_ids = tokenizer.convert_tokens_to_ids(self.atomic_sid_tokens)

        if self.model_family == "causal":
            tokenizer.padding_side = "right"

        return tokenizer

    def _build_quantization_config(self) -> BitsAndBytesConfig | None:
        if "quantization" not in self.strategy_cfg or not self.strategy_cfg.quantization.enabled:
            return None
        if not str(self.device).startswith("cuda"):
            logger.warning("Disabling quantization because CUDA is not available.")
            return None

        qcfg = self.strategy_cfg.quantization
        compute_dtype = getattr(torch, str(qcfg.compute_dtype))
        return BitsAndBytesConfig(
            load_in_4bit=int(qcfg.bits) == 4,
            load_in_8bit=int(qcfg.bits) == 8,
            bnb_4bit_quant_type=qcfg.quant_type,
            bnb_4bit_use_double_quant=bool(qcfg.double_quant),
            bnb_4bit_compute_dtype=compute_dtype,
        )

    def _model_load_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if str(self.device).startswith("cuda") and self.training_cfg.get("bf16", False):
            kwargs["torch_dtype"] = torch.bfloat16

        quantization_config = self._build_quantization_config()
        if quantization_config is not None:
            kwargs["quantization_config"] = quantization_config
            kwargs["device_map"] = {"": self._local_cuda_index()}

        return kwargs

    def _local_cuda_index(self) -> int:
        device_str = str(self.device)
        if ":" in device_str:
            return int(device_str.split(":", 1)[1])
        local_rank = os.environ.get("LOCAL_RANK")
        if local_rank is not None and local_rank.isdigit():
            return int(local_rank)
        return 0

    def _maybe_enable_gradient_checkpointing(self) -> None:
        if self.model is None:
            return
        if self.training_cfg.get("gradient_checkpointing", False):
            self.model.gradient_checkpointing_enable()
            if hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = False

    @abstractmethod
    def setup_model(self) -> nn.Module:
        """Instantiate the strategy model and tokenizer."""

    @abstractmethod
    def train_step(self, batch: Mapping[str, Any], **kwargs: Any) -> dict[str, torch.Tensor]:
        """Run one training step worth of forward computation."""

    @abstractmethod
    def generate(self, history_sids: Sequence[str], **kwargs: Any) -> list[int]:
        """Generate candidate next-item IDs."""

    @abstractmethod
    def save_checkpoint(self, path: str | Path) -> None:
        """Persist the strategy checkpoint to disk."""

    @abstractmethod
    def load_checkpoint(self, path: str | Path) -> None:
        """Load a previously saved strategy checkpoint."""


class BaseLMStrategy(BaseStrategy):
    """Shared language-model-backed path for Full FT, LoRA, and VocabExt."""

    def setup_model(self) -> nn.Module:
        if self.model is not None and self.tokenizer is not None:
            return self.model

        self.tokenizer = self._load_tokenizer(add_sid_tokens=True)
        self._build_valid_sid_token_trie()
        self.model = self._load_backbone_model()
        self._resize_token_embeddings()
        self._maybe_enable_gradient_checkpointing()
        self._configure_generation()
        return self.model

    def _build_valid_sid_token_trie(self) -> None:
        if not self.sid_token_ids:
            self.valid_lm_sid_prefix_trie = None
            return

        sequences = []
        for row in self.sid_tokenizer.item_codes.tolist():
            sequence: list[int] = []
            for codebook, code in enumerate(row):
                atomic_index = codebook * int(self.sid_tokenizer.codebook_size) + int(code)
                if atomic_index >= len(self.sid_token_ids):
                    raise ValueError(
                        "LM SID trie token fell outside the tokenizer SID-vocab range: "
                        f"codebook={codebook} code={int(code)} atomic_index={atomic_index} "
                        f"sid_vocab_size={len(self.sid_token_ids)}"
                    )
                sequence.append(int(self.sid_token_ids[atomic_index]))
            sequences.append(sequence)
        self.valid_lm_sid_prefix_trie = PrefixTrie(sequences)

    def _restore_loaded_tokenizer_state(self) -> None:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer must be loaded before restoring SID tokenizer state.")

        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "<pad>"})
        if self.model_family == "causal":
            self.tokenizer.padding_side = "right"

        self.original_vocab_size = max(0, len(self.tokenizer) - len(self.atomic_sid_tokens))
        self.sid_token_ids = self.tokenizer.convert_tokens_to_ids(self.atomic_sid_tokens)
        self._build_valid_sid_token_trie()

    def _prefix_allowed_tokens_fn(self, prompt_len: int = 0):
        if self.tokenizer is None or self.valid_lm_sid_prefix_trie is None:
            raise RuntimeError("Tokenizer and SID prefix trie must be initialized first.")

        decoder_start_token_id = getattr(
            self.model.generation_config, "decoder_start_token_id", None
        )
        eos_token_id = self.tokenizer.eos_token_id
        pad_token_id = self.tokenizer.pad_token_id
        fallback_token_id = eos_token_id if eos_token_id is not None else pad_token_id

        def _allowed(_batch_id: int, input_ids: torch.LongTensor) -> list[int]:
            prefix = input_ids.tolist()
            if self.model_family == "causal":
                prefix = prefix[prompt_len:]
            elif (
                prefix
                and decoder_start_token_id is not None
                and prefix[0] == decoder_start_token_id
            ):
                prefix = prefix[1:]

            allowed = self.valid_lm_sid_prefix_trie.allowed_tokens(prefix)
            if allowed:
                return allowed
            if fallback_token_id is not None:
                return [int(fallback_token_id)]
            return list(self.sid_token_ids[:1])

        return _allowed

    def _load_backbone_model(self) -> PreTrainedModel:
        model_cls = (
            AutoModelForSeq2SeqLM if self.model_family == "seq2seq" else AutoModelForCausalLM
        )
        model = model_cls.from_pretrained(
            self.backbone_cfg.model_id,
            **self._model_load_kwargs(),
        )
        if self._build_quantization_config() is None:
            model.to(self.device)
        return model

    def _resize_token_embeddings(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Tokenizer and model must be loaded before resizing embeddings.")
        input_embeddings = self.model.get_input_embeddings()
        if input_embeddings is None:
            return
        if input_embeddings.num_embeddings != len(self.tokenizer):
            self.model.resize_token_embeddings(len(self.tokenizer))

    def _configure_generation(self) -> None:
        if self.model is None or self.tokenizer is None:
            return
        if hasattr(self.model.generation_config, "pad_token_id"):
            self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        if hasattr(self.model.generation_config, "eos_token_id"):
            self.model.generation_config.eos_token_id = self.tokenizer.eos_token_id

    def _prepare_seq2seq_batch(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        assert self.tokenizer is not None
        prompts = [self._build_prompt(history) for history in batch["history_sids"]]
        targets = [self._build_target(target) for target in batch["target_sid"]]

        model_inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.backbone_cfg.max_seq_len,
            return_tensors="pt",
        )
        labels = self.tokenizer(
            text_target=targets,
            padding=True,
            truncation=True,
            max_length=self.num_codebooks + 4,
            return_tensors="pt",
        )["input_ids"]
        labels[labels == self.tokenizer.pad_token_id] = -100

        model_inputs["labels"] = labels
        return {key: value.to(self.device) for key, value in model_inputs.items()}

    def _prepare_causal_batch(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        assert self.tokenizer is not None
        prompts = [self._build_prompt(history) for history in batch["history_sids"]]
        full_texts = [
            f"{prompt}{self._build_target(target)}"
            for prompt, target in zip(prompts, batch["target_sid"])
        ]

        prompt_tokens = self.tokenizer(
            prompts,
            padding=False,
            truncation=True,
            max_length=self.backbone_cfg.max_seq_len,
            add_special_tokens=False,
        )
        full_tokens = self.tokenizer(
            full_texts,
            padding=True,
            truncation=True,
            max_length=self.backbone_cfg.max_seq_len,
            add_special_tokens=False,
            return_tensors="pt",
        )

        labels = full_tokens["input_ids"].clone()
        labels[full_tokens["attention_mask"] == 0] = -100

        for row, prompt_ids in enumerate(prompt_tokens["input_ids"]):
            prompt_len = min(len(prompt_ids), labels.shape[1])
            labels[row, :prompt_len] = -100

        full_tokens["labels"] = labels
        return {key: value.to(self.device) for key, value in full_tokens.items()}

    def prepare_batch(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if "history_sids" not in batch or "target_sid" not in batch:
            raise KeyError(
                "Strategy batches must include 'history_sids' and 'target_sid'. "
                "Build the SeqRecDataset with an SIDTokenizer first."
            )
        if self.model_family == "seq2seq":
            return self._prepare_seq2seq_batch(batch)
        return self._prepare_causal_batch(batch)

    def train_step(self, batch: Mapping[str, Any], **_: Any) -> dict[str, torch.Tensor]:
        if self.model is None:
            raise RuntimeError("Call setup_model() before train_step().")

        model_inputs = self.prepare_batch(batch)
        outputs = self.model(**model_inputs)
        return {
            "loss": outputs.loss,
            "rec_loss": outputs.loss,
            "logits": outputs.logits,
        }

    def _extract_generated_sid_tokens(self, token_ids: Sequence[int]) -> list[str]:
        assert self.tokenizer is not None
        sid_tokens = [
            token
            for token in self.tokenizer.convert_ids_to_tokens(list(token_ids))
            if token in self.atomic_sid_to_index
        ]
        if len(sid_tokens) >= self.num_codebooks:
            return sid_tokens[: self.num_codebooks]

        decoded = self.tokenizer.decode(token_ids, skip_special_tokens=False)
        fallback_tokens = extract_sid_tokens(decoded)
        return fallback_tokens[: self.num_codebooks]

    def sid_constrained_recommendation_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Score only valid SID-token choices at each target position.

        Vocabulary-extension training otherwise compares each SID target token
        against the entire LM vocabulary, where frozen natural-language rows can
        dominate the logits by hundreds of points before the new SID rows have
        been adapted. Restricting the loss to the valid codebook slice matches
        constrained decoding at evaluation time and keeps the optimization scale
        meaningful.
        """
        if not self.sid_token_ids:
            raise RuntimeError("SID token ids must be initialized before computing SID loss.")

        allowed_by_step: list[torch.LongTensor] = []
        local_index_by_step: list[dict[int, int]] = []
        codebook_size = int(self.sid_tokenizer.codebook_size)
        for step in range(self.num_codebooks):
            start = step * codebook_size
            end = start + codebook_size
            token_ids = [int(token_id) for token_id in self.sid_token_ids[start:end]]
            allowed_by_step.append(torch.tensor(token_ids, device=logits.device, dtype=torch.long))
            local_index_by_step.append({token_id: idx for idx, token_id in enumerate(token_ids)})

        per_token_losses: list[torch.Tensor] = []
        for batch_idx in range(labels.shape[0]):
            sid_step = 0
            for position, target_id in enumerate(labels[batch_idx].tolist()):
                if target_id == -100:
                    continue
                if sid_step >= self.num_codebooks:
                    break

                target_id = int(target_id)
                local_index = local_index_by_step[sid_step].get(target_id)
                if local_index is None:
                    raise ValueError(
                        "Encountered a non-SID target token while computing SID-constrained loss: "
                        f"batch={batch_idx} position={position} token_id={target_id} "
                        f"sid_step={sid_step}"
                    )

                allowed_ids = allowed_by_step[sid_step]
                step_logits = logits[batch_idx, position].index_select(0, allowed_ids)
                target = torch.tensor([local_index], device=logits.device, dtype=torch.long)
                per_token_losses.append(F.cross_entropy(step_logits.unsqueeze(0), target))
                sid_step += 1

            if sid_step != self.num_codebooks:
                raise ValueError(
                    "Expected one target token per SID codebook during vocab-extension training, "
                    f"but found {sid_step} for batch row {batch_idx}."
                )

        if not per_token_losses:
            raise ValueError("No SID target tokens were found when computing recommendation loss.")
        return torch.stack(per_token_losses).mean()

    def generate(self, history_sids: Sequence[str], **kwargs: Any) -> list[int]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call setup_model() before generate().")
        model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model

        prompt = self._build_prompt(history_sids)
        model_inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.backbone_cfg.max_seq_len,
            add_special_tokens=self.model_family == "seq2seq",
        )
        model_inputs = {key: value.to(self.device) for key, value in model_inputs.items()}

        num_beams = int(kwargs.get("beam_size", self.cfg.generation.beam_size))
        max_new_tokens = int(kwargs.get("max_new_tokens", self.num_codebooks))
        constrained = bool(kwargs.get("constrained", True))
        generate_kwargs = {
            "num_beams": num_beams,
            "num_return_sequences": num_beams,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if constrained and self.valid_lm_sid_prefix_trie is not None:
            prompt_len = model_inputs["input_ids"].shape[1] if self.model_family == "causal" else 0
            generate_kwargs["prefix_allowed_tokens_fn"] = self._prefix_allowed_tokens_fn(
                prompt_len=prompt_len
            )

        generated = model.generate(
            **model_inputs,
            **generate_kwargs,
        )

        ranked_items: list[int] = []
        seen: set[int] = set()
        prompt_len = model_inputs["input_ids"].shape[1]

        for sequence in generated:
            if self.model_family == "causal":
                generated_ids = sequence[prompt_len:].tolist()
            else:
                generated_ids = sequence.tolist()

            sid_tokens = self._extract_generated_sid_tokens(generated_ids)
            if len(sid_tokens) != self.num_codebooks:
                continue

            for item_id in self._decode_item_ids(sid_tokens):
                item_id = int(item_id)
                if item_id in seen:
                    continue
                seen.add(item_id)
                ranked_items.append(item_id)

        return ranked_items

    def save_checkpoint(self, path: str | Path) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call setup_model() before save_checkpoint().")

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

        meta = {
            "strategy_class": self.__class__.__name__,
            "model_family": self.model_family,
            "backbone_model_id": self.backbone_cfg.model_id,
        }
        with open(path / "strategy_meta.json", "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)

    def load_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
        self._restore_loaded_tokenizer_state()

        if self.model is None:
            self.setup_model()

        if (path / "adapter_config.json").exists() and PeftModel is not None:
            self.model = PeftModel.from_pretrained(self.model, path, is_trainable=True)
        else:
            model_cls = self.model.__class__
            self.model = self._reload_pretrained(model_cls, path)

        if self._build_quantization_config() is None:
            self.model.to(self.device)
        self._after_load_checkpoint()

    def _reload_pretrained(self, model_cls: type, path: Path) -> PreTrainedModel:
        """Reload a checkpoint, suppressing any saved 4-bit/8-bit quantization
        config when the current eval/strategy run has quantization disabled.

        Without this, a checkpoint saved during a bnb-quantized training run
        carries ``quantization_config`` in its ``config.json`` and HuggingFace
        re-applies it on load, leaving FFN/attention weights in 4-bit packed
        byte form that cannot be subtracted against a full-precision base
        model in weight-delta analysis.
        """
        if self._build_quantization_config() is not None:
            return model_cls.from_pretrained(path)

        try:
            saved_config = AutoConfig.from_pretrained(path)
        except Exception as exc:  # noqa: BLE001 - fall back to default load on any config error
            logger.warning("Could not pre-load AutoConfig for %s: %s", path, exc)
            return model_cls.from_pretrained(path)

        if getattr(saved_config, "quantization_config", None) is not None:
            logger.info(
                "Stripping saved quantization_config from %s before reload "
                "because the current run has quantization disabled.",
                path,
            )
            try:
                saved_config.quantization_config = None
            except Exception:  # noqa: BLE001
                if hasattr(saved_config, "__dict__"):
                    saved_config.__dict__.pop("quantization_config", None)

        return model_cls.from_pretrained(path, config=saved_config)

    def _after_load_checkpoint(self) -> None:
        """Hook for subclasses that need to restore trainability/masks after load."""
        self._maybe_enable_gradient_checkpointing()
        self._configure_generation()
        if self.model is not None:
            self.model.eval()
