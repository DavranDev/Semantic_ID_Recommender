from __future__ import annotations

import unittest

import torch
from omegaconf import OmegaConf

from src.rqvae import SIDTokenizer
from src.strategies.base import BaseLMStrategy, BaseStrategy, PrefixTrie


class DummyStrategy(BaseStrategy):
    def setup_model(self):
        return None

    def train_step(self, batch, **kwargs):
        raise NotImplementedError

    def generate(self, history_sids, **kwargs):
        raise NotImplementedError

    def save_checkpoint(self, path):
        raise NotImplementedError

    def load_checkpoint(self, path):
        raise NotImplementedError


class DummyLMStrategy(BaseLMStrategy):
    pass


class FakeTokenizer:
    def __init__(self, token_map: dict[int, str]) -> None:
        self.token_map = token_map
        self.pad_token_id = 0
        self.eos_token_id = 1

    def __call__(
        self,
        text,
        return_tensors=None,
        truncation=None,
        max_length=None,
        add_special_tokens=None,
    ):
        return {
            "input_ids": torch.tensor([[10, 11]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
        }

    def convert_ids_to_tokens(self, ids):
        return [self.token_map.get(int(token_id), "<unk>") for token_id in ids]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(self.convert_ids_to_tokens(ids))


class FakeGenerationConfig:
    decoder_start_token_id = None


class FakeModel:
    def __init__(self, sequences: list[list[int]]) -> None:
        self._sequences = torch.tensor(sequences, dtype=torch.long)
        self.generation_config = FakeGenerationConfig()
        self.last_generate_kwargs = None

    def generate(self, **kwargs):
        self.last_generate_kwargs = kwargs
        return self._sequences


class SIDConstraintRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        cfg = OmegaConf.create(
            {
                "strategy": {"type": "cross_attention", "name": "dummy", "quantization": {"enabled": False}},
                "training": {"bf16": False, "gradient_checkpointing": False},
                "backbone": {"model_id": "dummy-t5", "max_seq_len": 32},
                "generation": {"beam_size": 2},
            }
        )
        item_codes = torch.tensor(
            [
                [0, 1, 2, 3],
                [4, 5, 6, 7],
            ],
            dtype=torch.long,
        )
        tokenizer = SIDTokenizer(item_codes=item_codes, codebook_size=8)
        self.strategy = DummyStrategy(cfg, tokenizer, device="cpu", auto_setup=False)
        self.tokenizer = tokenizer
        self.lm_strategy = DummyLMStrategy(cfg, tokenizer, device="cpu", auto_setup=False)

    def test_atomic_sid_trie_uses_codebook_offsets(self) -> None:
        trie = self.strategy.valid_sid_prefix_trie

        self.assertEqual(trie.allowed_tokens([]), [0, 4])
        self.assertEqual(trie.allowed_tokens([0]), [9])
        self.assertEqual(trie.allowed_tokens([0, 9]), [18])
        self.assertEqual(trie.allowed_tokens([0, 9, 18]), [27])

    def test_raw_code_trie_recreates_empty_decode_bug(self) -> None:
        bad_trie = PrefixTrie(self.tokenizer.item_codes.tolist())

        # Second-step tokens stay in the first codebook's 0..7 range instead of
        # jumping into the second codebook's atomic-token slice 8..15.
        self.assertEqual(bad_trie.allowed_tokens([0]), [1])

        bad_token_ids = [0, 1, 2, 3]
        bad_sid_tokens = [self.strategy.atomic_sid_tokens[idx] for idx in bad_token_ids]

        self.assertEqual(self.strategy._decode_item_ids(bad_sid_tokens), [])

    def test_lm_sid_trie_uses_codebook_offsets(self) -> None:
        self.lm_strategy.sid_token_ids = list(
            range(100, 100 + len(self.lm_strategy.atomic_sid_tokens))
        )
        self.lm_strategy._build_valid_sid_token_trie()
        trie = self.lm_strategy.valid_lm_sid_prefix_trie

        self.assertIsNotNone(trie)
        assert trie is not None
        self.assertEqual(trie.allowed_tokens([]), [100, 104])
        self.assertEqual(trie.allowed_tokens([100]), [109])
        self.assertEqual(trie.allowed_tokens([100, 109]), [118])
        self.assertEqual(trie.allowed_tokens([100, 109, 118]), [127])

    def test_sid_constrained_loss_ignores_invalid_vocab_competitors(self) -> None:
        self.lm_strategy.sid_token_ids = list(
            range(100, 100 + len(self.lm_strategy.atomic_sid_tokens))
        )
        logits = torch.zeros(1, 5, 200, dtype=torch.float32)
        labels = torch.tensor([[100, 109, 118, 127, 1]], dtype=torch.long)

        logits[0, 0, 5] = 1000.0
        logits[0, 1, 5] = 1000.0
        logits[0, 2, 5] = 1000.0
        logits[0, 3, 5] = 1000.0

        logits[0, 0, 100] = 10.0
        logits[0, 1, 109] = 10.0
        logits[0, 2, 118] = 10.0
        logits[0, 3, 127] = 10.0

        loss = self.lm_strategy.sid_constrained_recommendation_loss(logits, labels)
        self.assertLess(float(loss.item()), 0.01)

    def test_lm_generate_returns_ranked_items_from_multiple_beams(self) -> None:
        self.lm_strategy.tokenizer = FakeTokenizer(
            {
                100: "<SID_0_0>",
                109: "<SID_1_1>",
                118: "<SID_2_2>",
                127: "<SID_3_3>",
                104: "<SID_0_4>",
                113: "<SID_1_5>",
                122: "<SID_2_6>",
                131: "<SID_3_7>",
            }
        )
        self.lm_strategy.model = FakeModel(
            [
                [100, 109, 118, 127],
                [104, 113, 122, 131],
            ]
        )
        self.lm_strategy.sid_token_ids = list(
            range(100, 100 + len(self.lm_strategy.atomic_sid_tokens))
        )

        ranked_items = self.lm_strategy.generate(["<SID_0_0><SID_1_1><SID_2_2><SID_3_3>"], beam_size=2, constrained=False)

        self.assertEqual(ranked_items, [1, 2])
        self.assertEqual(
            self.lm_strategy.model.last_generate_kwargs["num_return_sequences"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
