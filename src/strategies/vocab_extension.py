"""Vocabulary-extension strategy for SID recommendation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

try:
    from peft import prepare_model_for_kbit_training
except ImportError:  # pragma: no cover - PEFT is installed in the project env
    prepare_model_for_kbit_training = None

from src.strategies.base import BaseLMStrategy, apply_row_gradient_mask


class VocabularyExtensionStrategy(BaseLMStrategy):
    """Freeze the backbone and train only the newly added SID-token rows."""

    def _load_backbone_model(self):
        model = super()._load_backbone_model()
        self.model = model
        self._resize_token_embeddings()

        if self._build_quantization_config() is not None and prepare_model_for_kbit_training is not None:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=bool(
                    self.training_cfg.get("gradient_checkpointing", False)
                ),
            )
            self.model = model

        for parameter in model.parameters():
            parameter.requires_grad = False

        self._enable_trainable_sid_rows()
        return model

    def _enable_trainable_sid_rows(self) -> None:
        if self.model is None:
            return

        seen_params: set[int] = set()
        for module in (self.model.get_input_embeddings(), self.model.get_output_embeddings()):
            if module is None:
                continue
            for parameter in module.parameters(recurse=False):
                if id(parameter) in seen_params:
                    continue
                parameter.requires_grad = True
                apply_row_gradient_mask(parameter, self.sid_token_ids)
                seen_params.add(id(parameter))

    def language_model_step(
        self,
        language_batch: Mapping[str, Sequence[str]] | Sequence[str],
    ) -> dict[str, torch.Tensor]:
        """Optional language-retention step used by text mixing in later phases."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call setup_model() before language_model_step().")

        if isinstance(language_batch, Mapping):
            texts = list(language_batch.get("texts", language_batch.get("text", [])))
        else:
            texts = list(language_batch)
        if not texts:
            raise ValueError("language_batch must contain at least one text sample.")

        if self.model_family == "seq2seq":
            model_inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.backbone_cfg.max_seq_len,
                return_tensors="pt",
            )
            labels = self.tokenizer(
                text_target=texts,
                padding=True,
                truncation=True,
                max_length=self.backbone_cfg.max_seq_len,
                return_tensors="pt",
            )["input_ids"]
            labels[labels == self.tokenizer.pad_token_id] = -100
            model_inputs["labels"] = labels
        else:
            model_inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.backbone_cfg.max_seq_len,
                return_tensors="pt",
            )
            labels = model_inputs["input_ids"].clone()
            labels[model_inputs["attention_mask"] == 0] = -100
            model_inputs["labels"] = labels

        model_inputs = {key: value.to(self.device) for key, value in model_inputs.items()}
        outputs = self.model(**model_inputs)
        return {
            "loss": outputs.loss,
            "lm_loss": outputs.loss,
            "logits": outputs.logits,
        }

    def train_step(
        self,
        batch: Mapping[str, Any],
        language_batch: Mapping[str, Sequence[str]] | Sequence[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if self.model is None:
            raise RuntimeError("Call setup_model() before train_step().")

        model_inputs = self.prepare_batch(batch)
        outputs = self.model(**model_inputs)
        rec_loss = self.sid_constrained_recommendation_loss(
            outputs.logits,
            model_inputs["labels"],
        )
        rec_outputs = {
            "loss": rec_loss,
            "rec_loss": rec_loss,
            "logits": outputs.logits,
        }
        if language_batch is None:
            return rec_outputs

        lm_outputs = self.language_model_step(language_batch)
        ratio = float(self.strategy_cfg.text_mixing.ratio)
        loss = (1.0 - ratio) * rec_outputs["rec_loss"] + ratio * lm_outputs["lm_loss"]
        return {
            "loss": loss,
            "rec_loss": rec_outputs["rec_loss"],
            "lm_loss": lm_outputs["lm_loss"],
            "logits": rec_outputs["logits"],
        }

    def _after_load_checkpoint(self) -> None:
        super()._after_load_checkpoint()
        self._enable_trainable_sid_rows()
