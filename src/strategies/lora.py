"""LoRA / QLoRA strategy for SID recommendation."""

from __future__ import annotations

import logging
from typing import Any, Mapping

from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training

from src.strategies.base import BaseLMStrategy, apply_row_gradient_mask, find_module_names

logger = logging.getLogger(__name__)


class LoRAStrategy(BaseLMStrategy):
    """Attach LoRA adapters and keep only adapters + SID rows trainable."""

    def train_step(self, batch: Mapping[str, Any], **_: Any) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Call setup_model() before train_step().")

        model_inputs = self.prepare_batch(batch)
        outputs = self.model(**model_inputs)
        rec_loss = self.sid_constrained_recommendation_loss(
            outputs.logits,
            model_inputs["labels"],
        )
        return {
            "loss": rec_loss,
            "rec_loss": rec_loss,
            "logits": outputs.logits,
        }

    def _load_backbone_model(self):
        model = super()._load_backbone_model()
        self.model = model
        self._resize_token_embeddings()

        if self._build_quantization_config() is not None:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=bool(
                    self.training_cfg.get("gradient_checkpointing", False)
                ),
            )
            self.model = model

        modules_to_save = self._modules_to_save()
        lcfg = self.strategy_cfg.lora
        task_type = getattr(TaskType, str(lcfg.task_type))
        peft_config = LoraConfig(
            task_type=task_type,
            r=int(lcfg.rank),
            lora_alpha=int(lcfg.alpha),
            lora_dropout=float(lcfg.dropout),
            target_modules=list(lcfg.target_modules),
            bias=str(lcfg.bias),
            modules_to_save=modules_to_save or None,
        )

        # Newer PEFT releases try to upcast adapter params through a float8 dtype
        # registry that is not present in some Grace Torch builds. Disabling the
        # adapter autocast keeps LoRA/QLoRA setup compatible across those nodes.
        model = get_peft_model(model, peft_config, autocast_adapter_dtype=False)
        self.model = model
        self._enable_trainable_sid_rows()
        return model

    def _modules_to_save(self) -> list[str]:
        if self.model is None:
            return []
        modules = [
            self.model.get_input_embeddings(),
            self.model.get_output_embeddings(),
        ]
        return sorted(set(find_module_names(self.model, modules)))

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

        logger.info(
            "LoRA strategy keeps %d SID vocabulary rows trainable alongside adapters.",
            len(self.sid_token_ids),
        )

    def _after_load_checkpoint(self) -> None:
        super()._after_load_checkpoint()
        self._enable_trainable_sid_rows()

    def load_checkpoint(self, path) -> None:
        from transformers import AutoTokenizer

        path = str(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
        self._restore_loaded_tokenizer_state()

        model = super()._load_backbone_model()
        self.model = model
        self._resize_token_embeddings()

        if self._build_quantization_config() is not None:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=bool(
                    self.training_cfg.get("gradient_checkpointing", False)
                ),
            )

        self.model = PeftModel.from_pretrained(
            model,
            path,
            is_trainable=True,
            autocast_adapter_dtype=False,
        )
        if self._build_quantization_config() is None:
            self.model.to(self.device)
        self._after_load_checkpoint()
