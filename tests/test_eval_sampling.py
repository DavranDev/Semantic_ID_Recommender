from __future__ import annotations

import unittest

from src.evaluation.sampling import normalize_sample_ratio, resolve_sample_cap, scale_eval_limit


class EvalSamplingTests(unittest.TestCase):
    def test_resolve_sample_cap_halves_uncapped_eval(self) -> None:
        self.assertEqual(resolve_sample_cap(total_items=1000, sample_ratio=0.5), 500)

    def test_resolve_sample_cap_halves_explicit_cap(self) -> None:
        self.assertEqual(resolve_sample_cap(total_items=1000, requested_cap=64, sample_ratio=0.5), 32)

    def test_scale_eval_limit_halves_fractional_limit(self) -> None:
        self.assertAlmostEqual(scale_eval_limit(0.02, sample_ratio=0.5), 0.01)

    def test_scale_eval_limit_uses_ratio_when_uncapped(self) -> None:
        self.assertEqual(scale_eval_limit(None, sample_ratio=0.5), 0.5)

    def test_invalid_ratio_raises(self) -> None:
        with self.assertRaises(ValueError):
            normalize_sample_ratio(0.0)


if __name__ == "__main__":
    unittest.main()
