from __future__ import annotations

import math
import sys
import types
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


class _NoGrad:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, traceback):
        return False


def _load_perplexity_module():
    original_modules = {
        name: sys.modules.get(name)
        for name in ("torch", "datasets", "src.evaluation.sampling")
    }
    torch = types.ModuleType("torch")
    torch.no_grad = _NoGrad
    sys.modules.setdefault("torch", torch)
    datasets = types.ModuleType("datasets")
    datasets.load_dataset = lambda *args, **kwargs: None
    sys.modules.setdefault("datasets", datasets)
    sampling = types.ModuleType("src.evaluation.sampling")
    sampling.resolve_sample_cap = lambda total_items, requested_cap=None, sample_ratio=None: requested_cap
    sys.modules.setdefault("src.evaluation.sampling", sampling)

    try:
        spec = spec_from_file_location(
            "perplexity_test_module",
            REPO_ROOT / "src" / "evaluation" / "perplexity.py",
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Unable to load perplexity module.")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, module in original_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


perplexity_module = _load_perplexity_module()


class _Parameter:
    device = "cpu"


class _Scalar:
    def __init__(self, value: float) -> None:
        self.value = value

    def item(self) -> float:
        return self.value


class _FakeMask:
    def __init__(self, rows: list[list[bool]]) -> None:
        self.rows = rows

    def sum(self) -> _Scalar:
        return _Scalar(float(sum(sum(row) for row in self.rows)))


class _FakeTensor:
    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = rows

    def to(self, device: str):
        return self

    def __eq__(self, value: int) -> _FakeMask:
        return _FakeMask([[entry == value for entry in row] for row in self.rows])

    def __ne__(self, value: int) -> _FakeMask:
        return _FakeMask([[entry != value for entry in row] for row in self.rows])

    def __setitem__(self, mask: _FakeMask, value: int) -> None:
        for row_idx, row in enumerate(mask.rows):
            for col_idx, selected in enumerate(row):
                if selected:
                    self.rows[row_idx][col_idx] = value


class _FakeTokenizer:
    pad_token_id = 0

    def __call__(
        self,
        texts=None,
        text_target=None,
        padding=None,
        truncation=None,
        max_length=None,
        return_tensors=None,
    ) -> dict[str, _FakeTensor]:
        source = text_target if text_target is not None else texts
        rows = [[11, 12, self.pad_token_id] for _ in source]
        return {
            "input_ids": _FakeTensor(rows),
            "attention_mask": _FakeTensor([[1, 1, 0] for _ in source]),
        }


class _FakeOutputs:
    def __init__(self, loss: float) -> None:
        self.loss = _Scalar(loss)


class _FakeModel:
    def __init__(self, losses: list[float]) -> None:
        self.losses = losses
        self.loss_idx = 0

    def parameters(self):
        yield _Parameter()

    def eval(self) -> None:
        return None

    def __call__(self, **kwargs):
        loss = self.losses[self.loss_idx]
        self.loss_idx += 1
        return _FakeOutputs(loss)


def _patch_wikitext(rows: list[dict[str, str]]) -> None:
    perplexity_module.load_dataset = lambda *args, **kwargs: rows


class PerplexityTests(unittest.TestCase):
    def test_safe_exp_perplexity_returns_finite_value(self) -> None:
        perplexity, overflow = perplexity_module.safe_exp_perplexity(math.log(12.0))

        self.assertFalse(overflow)
        self.assertAlmostEqual(perplexity or 0.0, 12.0)

    def test_safe_exp_perplexity_returns_none_on_overflow(self) -> None:
        perplexity, overflow = perplexity_module.safe_exp_perplexity(
            perplexity_module.MAX_FLOAT_LOG + 1.0
        )

        self.assertTrue(overflow)
        self.assertIsNone(perplexity)

    def test_safe_exp_perplexity_returns_none_on_nonfinite_nll(self) -> None:
        perplexity, overflow = perplexity_module.safe_exp_perplexity(float("inf"))

        self.assertTrue(overflow)
        self.assertIsNone(perplexity)

    def test_compute_wikitext_perplexity_with_fake_data(self) -> None:
        _patch_wikitext([{"text": "alpha"}, {"text": "beta"}])

        result = perplexity_module.compute_wikitext_perplexity(
            _FakeModel([1.0, 3.0]),
            _FakeTokenizer(),
            "seq2seq",
            batch_size=1,
        )

        self.assertFalse(result["perplexity_overflow"])
        self.assertAlmostEqual(result["avg_nll"], 2.0)
        self.assertAlmostEqual(result["perplexity"] or 0.0, math.exp(2.0))
        self.assertEqual(result["num_tokens"], 4.0)
        self.assertEqual(result["num_samples"], 2.0)

    def test_compute_wikitext_perplexity_records_null_for_huge_loss(self) -> None:
        _patch_wikitext([{"text": "alpha"}])

        result = perplexity_module.compute_wikitext_perplexity(
            _FakeModel([perplexity_module.MAX_FLOAT_LOG + 1.0]),
            _FakeTokenizer(),
            "seq2seq",
            batch_size=1,
        )

        self.assertTrue(result["perplexity_overflow"])
        self.assertIsNone(result["perplexity"])
        self.assertAlmostEqual(result["avg_nll"] or 0.0, perplexity_module.MAX_FLOAT_LOG + 1.0)

    def test_compute_wikitext_perplexity_records_null_for_infinite_loss(self) -> None:
        _patch_wikitext([{"text": "alpha"}])

        result = perplexity_module.compute_wikitext_perplexity(
            _FakeModel([float("inf")]),
            _FakeTokenizer(),
            "seq2seq",
            batch_size=1,
        )

        self.assertTrue(result["perplexity_overflow"])
        self.assertIsNone(result["perplexity"])
        self.assertIsNone(result["avg_nll"])
        self.assertEqual(result["num_tokens"], 2.0)


if __name__ == "__main__":
    unittest.main()
