"""Cross-attention alignment strategy with a frozen backbone."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM

from src.strategies.base import BaseStrategy


class CrossAttentionSIDAdapter(nn.Module):
    """Trainable decoder that predicts SID tokens from history + frozen text memory.

    The adapter operates at a small internal ``hidden_dim`` (e.g. 512) rather
    than the full backbone dimension to keep parameter count in the 20-50M
    range.  A learned linear projection maps the backbone's text memory down
    to ``hidden_dim`` before it enters the transformer decoder.
    """

    def __init__(
        self,
        hidden_dim: int,
        backbone_hidden_dim: int,
        sid_vocab_size: int,
        sid_pad_id: int,
        sid_embed_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        num_codebooks: int,
        max_history_tokens: int,
    ):
        super().__init__()
        self.sid_vocab_size = sid_vocab_size
        self.sid_pad_id = sid_pad_id
        self.num_codebooks = num_codebooks
        self.max_history_tokens = max_history_tokens

        # Project backbone text memory → adapter working dim
        self.text_projection = nn.Linear(backbone_hidden_dim, hidden_dim)

        self.sid_embedding = nn.Embedding(
            sid_vocab_size + 1,
            sid_embed_dim,
            padding_idx=sid_pad_id,
        )
        self.sid_projection = nn.Linear(sid_embed_dim, hidden_dim)
        self.history_position = nn.Embedding(max_history_tokens, hidden_dim)
        self.target_position = nn.Embedding(num_codebooks, hidden_dim)
        self.bos_embedding = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_head = nn.Linear(hidden_dim, sid_vocab_size)

    def _encode_history(
        self,
        history_sid_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = history_sid_ids.shape
        positions = torch.arange(seq_len, device=history_sid_ids.device)
        positions = positions.clamp(max=self.max_history_tokens - 1)

        history_emb = self.sid_projection(self.sid_embedding(history_sid_ids))
        history_emb = history_emb + self.history_position(positions).unsqueeze(0)
        history_pad_mask = history_sid_ids.eq(self.sid_pad_id)
        return history_emb, history_pad_mask

    def _decode(
        self,
        memory: torch.Tensor,
        memory_pad_mask: torch.Tensor,
        prefix_ids: torch.LongTensor,
    ) -> torch.Tensor:
        batch_size = memory.shape[0]
        prefix_len = prefix_ids.shape[1]

        bos = self.bos_embedding.expand(batch_size, 1, -1)
        if prefix_len > 0:
            prefix_emb = self.sid_projection(self.sid_embedding(prefix_ids))
            decoder_inputs = torch.cat([bos, prefix_emb], dim=1)
        else:
            decoder_inputs = bos

        positions = torch.arange(
            decoder_inputs.shape[1],
            device=memory.device,
        ).clamp(max=self.num_codebooks - 1)
        decoder_inputs = decoder_inputs + self.target_position(positions).unsqueeze(0)

        tgt_mask = torch.triu(
            torch.ones(
                decoder_inputs.shape[1],
                decoder_inputs.shape[1],
                device=memory.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        decoded = self.decoder(
            tgt=decoder_inputs,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=memory_pad_mask,
        )
        return self.output_head(self.output_norm(decoded))

    def _prepare_memory(
        self,
        text_memory: torch.Tensor,
        text_attention_mask: torch.Tensor,
        history_sid_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project text memory to adapter dim, concat with history, return memory + mask."""
        history_memory, history_pad_mask = self._encode_history(history_sid_ids)
        adapter_dtype = self.text_projection.weight.dtype
        history_memory = history_memory.to(dtype=adapter_dtype)
        # Validation runs outside AMP, so align the frozen-backbone activations
        # with the adapter projection dtype before the linear layer.
        text_projected = self.text_projection(text_memory.to(dtype=adapter_dtype))
        text_pad_mask = text_attention_mask.eq(0)

        memory = torch.cat([history_memory, text_projected], dim=1)
        memory_pad_mask = torch.cat([history_pad_mask, text_pad_mask], dim=1)
        return memory, memory_pad_mask

    def forward(
        self,
        text_memory: torch.Tensor,
        text_attention_mask: torch.Tensor,
        history_sid_ids: torch.LongTensor,
        target_sid_ids: torch.LongTensor,
    ) -> dict[str, torch.Tensor]:
        memory, memory_pad_mask = self._prepare_memory(
            text_memory, text_attention_mask, history_sid_ids,
        )

        logits = self._decode(memory, memory_pad_mask, target_sid_ids[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, self.sid_vocab_size),
            target_sid_ids.reshape(-1),
        )

        return {
            "loss": loss,
            "rec_loss": loss,
            "logits": logits,
        }

    @torch.no_grad()
    def greedy_decode(
        self,
        text_memory: torch.Tensor,
        text_attention_mask: torch.Tensor,
        history_sid_ids: torch.LongTensor,
    ) -> torch.LongTensor:
        memory, memory_pad_mask = self._prepare_memory(
            text_memory, text_attention_mask, history_sid_ids,
        )

        generated = torch.empty(
            history_sid_ids.shape[0],
            0,
            dtype=torch.long,
            device=history_sid_ids.device,
        )
        for _ in range(self.num_codebooks):
            logits = self._decode(memory, memory_pad_mask, generated)
            next_ids = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_ids], dim=1)

        return generated

    @torch.no_grad()
    def beam_decode(
        self,
        text_memory: torch.Tensor,
        text_attention_mask: torch.Tensor,
        history_sid_ids: torch.LongTensor,
        beam_size: int = 20,
        valid_prefix_trie=None,
    ) -> torch.LongTensor:
        """Beam search over 4 SID tokens. Assumes batch_size=1."""
        memory, memory_pad_mask = self._prepare_memory(
            text_memory, text_attention_mask, history_sid_ids,
        )

        # Expand memory for all beams
        mem = memory.expand(beam_size, -1, -1)          # [beam, seq, dim]
        mem_mask = memory_pad_mask.expand(beam_size, -1)  # [beam, seq]

        beam_scores = torch.zeros(beam_size, device=memory.device)
        beam_seqs = torch.empty(beam_size, 0, dtype=torch.long, device=memory.device)
        active = 1  # start with a single hypothesis

        for step in range(self.num_codebooks):
            logits = self._decode(
                mem[:active], mem_mask[:active], beam_seqs[:active],
            )
            next_log_probs = torch.log_softmax(logits[:, -1, :], dim=-1)  # [active, V]

            candidates: list[tuple[float, int, int]] = []
            for parent_idx in range(active):
                prefix = beam_seqs[parent_idx].tolist()
                if valid_prefix_trie is None:
                    allowed_tokens = range(self.sid_vocab_size)
                else:
                    allowed_tokens = valid_prefix_trie.allowed_tokens(prefix)

                for token_id in allowed_tokens:
                    score = beam_scores[parent_idx] + next_log_probs[parent_idx, token_id]
                    candidates.append((float(score.item()), parent_idx, int(token_id)))

            if not candidates:
                break

            candidates.sort(key=lambda item: item[0], reverse=True)
            top_candidates = candidates[:beam_size]
            parent = torch.tensor(
                [candidate[1] for candidate in top_candidates],
                dtype=torch.long,
                device=memory.device,
            )
            tokens = torch.tensor(
                [candidate[2] for candidate in top_candidates],
                dtype=torch.long,
                device=memory.device,
            )
            beam_scores = torch.tensor(
                [candidate[0] for candidate in top_candidates],
                dtype=torch.float32,
                device=memory.device,
            )
            beam_seqs = torch.cat([beam_seqs[parent], tokens.unsqueeze(1)], dim=1)
            active = len(top_candidates)

        return beam_seqs[:active]


class CrossAttentionStrategy(BaseStrategy):
    """Frozen backbone + trainable cross-attention decoder over SID vocabulary."""

    def __init__(self, *args: Any, **kwargs: Any):
        self.backbone_model: nn.Module | None = None
        self.sid_pad_id = 0
        super().__init__(*args, **kwargs)

    def setup_model(self) -> nn.Module:
        if self.model is not None and self.tokenizer is not None and self.backbone_model is not None:
            return self.model

        self.tokenizer = self._load_tokenizer(add_sid_tokens=False)
        self.backbone_model = self._load_backbone_model()
        self.sid_pad_id = len(self.atomic_sid_tokens)

        max_history_tokens = max(
            64,
            int(self.cfg.data.max_history_len) * self.num_codebooks,
        )
        ca_cfg = self.strategy_cfg.cross_attention
        adapter = CrossAttentionSIDAdapter(
            hidden_dim=int(ca_cfg.adapter_dim),
            backbone_hidden_dim=int(self.backbone_cfg.hidden_dim),
            sid_vocab_size=len(self.atomic_sid_tokens),
            sid_pad_id=self.sid_pad_id,
            sid_embed_dim=int(ca_cfg.sid_embed_dim),
            num_layers=int(ca_cfg.num_layers),
            num_heads=int(ca_cfg.num_heads),
            dropout=float(ca_cfg.dropout),
            num_codebooks=self.num_codebooks,
            max_history_tokens=max_history_tokens,
        )
        adapter.to(self.device)
        self.model = adapter
        return adapter

    def _load_backbone_model(self) -> nn.Module:
        model_cls = (
            AutoModelForSeq2SeqLM if self.model_family == "seq2seq" else AutoModelForCausalLM
        )
        model = model_cls.from_pretrained(
            self.backbone_cfg.model_id,
            **self._model_load_kwargs(),
        )
        if self._build_quantization_config() is None:
            model.to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.eval()
        return model

    def _prepare_history_sid_ids(self, histories: Sequence[Sequence[str]]) -> torch.LongTensor:
        flat_histories: list[list[int]] = []
        for history in histories:
            flat_tokens: list[int] = []
            for sid_text in history:
                flat_tokens.extend(self._atomic_ids_from_sid_text(sid_text))
            flat_histories.append(flat_tokens)

        max_len = max(len(tokens) for tokens in flat_histories)
        padded = [
            tokens + [self.sid_pad_id] * (max_len - len(tokens))
            for tokens in flat_histories
        ]
        return torch.tensor(padded, dtype=torch.long, device=self.device)

    def _prepare_target_sid_ids(self, targets: Sequence[str]) -> torch.LongTensor:
        rows = [self._atomic_ids_from_sid_text(target) for target in targets]
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def prepare_batch(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if self.tokenizer is None:
            raise RuntimeError("Call setup_model() before prepare_batch().")
        if "history_sids" not in batch or "target_sid" not in batch:
            raise KeyError(
                "CrossAttentionStrategy requires 'history_sids' and 'target_sid' in the batch."
            )

        prompts = [self._build_prompt(history) for history in batch["history_sids"]]
        prompt_inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.backbone_cfg.max_seq_len,
            return_tensors="pt",
            add_special_tokens=self.model_family == "seq2seq",
        )

        return {
            "input_ids": prompt_inputs["input_ids"].to(self.device),
            "attention_mask": prompt_inputs["attention_mask"].to(self.device),
            "history_sid_ids": self._prepare_history_sid_ids(batch["history_sids"]),
            "target_sid_ids": self._prepare_target_sid_ids(batch["target_sid"]),
        }

    def _compute_text_memory(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.backbone_model is None:
            raise RuntimeError("Call setup_model() before computing text memory.")

        with torch.no_grad():
            if self.model_family == "seq2seq":
                encoder = self.backbone_model.get_encoder()
                outputs = encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
                return outputs.last_hidden_state

            outputs = self.backbone_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )
            return outputs.hidden_states[-1]

    def train_step(self, batch: Mapping[str, Any], **_: Any) -> dict[str, torch.Tensor]:
        if self.model is None:
            raise RuntimeError("Call setup_model() before train_step().")

        prepared = self.prepare_batch(batch)
        text_memory = self._compute_text_memory(
            prepared["input_ids"],
            prepared["attention_mask"],
        )

        return self.model(
            text_memory=text_memory,
            text_attention_mask=prepared["attention_mask"],
            history_sid_ids=prepared["history_sid_ids"],
            target_sid_ids=prepared["target_sid_ids"],
        )

    def generate(self, history_sids: Sequence[str], **kwargs: Any) -> list[int]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call setup_model() before generate().")
        model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model

        prompt = self._build_prompt(history_sids)
        prompt_inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.backbone_cfg.max_seq_len,
            add_special_tokens=self.model_family == "seq2seq",
        )
        input_ids = prompt_inputs["input_ids"].to(self.device)
        attention_mask = prompt_inputs["attention_mask"].to(self.device)
        history_sid_ids = self._prepare_history_sid_ids([history_sids])

        beam_size = int(kwargs.get("beam_size", self.cfg.generation.beam_size))
        constrained = bool(kwargs.get("constrained", True))
        use_bf16 = str(self.device).startswith("cuda") and bool(self.training_cfg.get("bf16", False))
        with torch.amp.autocast(
            device_type="cuda" if str(self.device).startswith("cuda") else "cpu",
            enabled=use_bf16,
            dtype=torch.bfloat16 if use_bf16 else torch.float32,
        ):
            text_memory = self._compute_text_memory(input_ids, attention_mask)
            generated_ids = model.beam_decode(
                text_memory=text_memory,
                text_attention_mask=attention_mask,
                history_sid_ids=history_sid_ids,
                beam_size=beam_size,
                valid_prefix_trie=self.valid_sid_prefix_trie if constrained else None,
            )

        ranked_items: list[int] = []
        seen: set[int] = set()
        for beam_row in generated_ids.tolist():
            sid_tokens = [self.atomic_sid_tokens[index] for index in beam_row]
            for item_id in self._decode_item_ids(sid_tokens):
                if item_id in seen:
                    continue
                seen.add(int(item_id))
                ranked_items.append(int(item_id))
        return ranked_items

    def save_checkpoint(self, path: str | Path) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call setup_model() before save_checkpoint().")

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(path / "tokenizer")
        torch.save(self.model.state_dict(), path / "cross_attention_adapter.pt")

        meta = {
            "strategy_class": self.__class__.__name__,
            "backbone_model_id": self.backbone_cfg.model_id,
            "model_family": self.model_family,
            "sid_pad_id": self.sid_pad_id,
        }
        with open(path / "strategy_meta.json", "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)

    def load_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        self.setup_model()

        tokenizer_path = path / "tokenizer"
        if tokenizer_path.exists():
            self.tokenizer = self.tokenizer.__class__.from_pretrained(tokenizer_path, use_fast=True)

        if self.model is None:
            raise RuntimeError("Adapter model failed to initialize.")

        state_dict = torch.load(
            path / "cross_attention_adapter.pt",
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()
        if self.backbone_model is not None:
            self.backbone_model.eval()
