"""Full fine-tuning strategy for SID recommendation."""

from __future__ import annotations

from src.strategies.base import BaseLMStrategy


class FullFineTuneStrategy(BaseLMStrategy):
    """Train every backbone parameter, including the SID-token rows."""

    def _load_backbone_model(self):
        model = super()._load_backbone_model()
        for parameter in model.parameters():
            parameter.requires_grad = True
        return model
