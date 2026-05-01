from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def _stub_module(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _load_eval_language_module():
    module_names = [
        "src.evaluation.common",
        "src.evaluation.mmlu",
        "src.evaluation.perplexity",
        "src.evaluation.sampling",
        "src.evaluation.weight_analysis",
        "src.utils.config",
        "src.utils.reproducibility",
    ]
    original_modules = {name: sys.modules.get(name) for name in module_names}

    sys.modules["src.evaluation.common"] = _stub_module(
        "src.evaluation.common",
        experiment_name_from_cfg=lambda cfg: "fake",
        get_language_model_bundle=lambda *args, **kwargs: None,
        load_base_language_model=lambda *args, **kwargs: None,
        load_result_payload=lambda path: {},
        load_strategy_checkpoint=lambda *args, **kwargs: None,
        release_memory=lambda *args, **kwargs: None,
        save_result_payload=lambda *args, **kwargs: None,
    )
    sys.modules["src.evaluation.mmlu"] = _stub_module(
        "src.evaluation.mmlu",
        evaluate_mmlu=lambda *args, **kwargs: {},
    )
    sys.modules["src.evaluation.perplexity"] = _stub_module(
        "src.evaluation.perplexity",
        compute_wikitext_perplexity=lambda *args, **kwargs: {},
    )
    sys.modules["src.evaluation.sampling"] = _stub_module(
        "src.evaluation.sampling",
        scale_eval_limit=lambda limit, sample_ratio=None: limit,
    )
    sys.modules["src.evaluation.weight_analysis"] = _stub_module(
        "src.evaluation.weight_analysis",
        analyze_weight_deltas=lambda *args, **kwargs: {},
    )
    sys.modules["src.utils.config"] = _stub_module(
        "src.utils.config",
        get_device=lambda: "cpu",
        get_results_dir=lambda: REPO_ROOT / "results",
        load_config=lambda *args, **kwargs: {},
        print_config=lambda cfg: None,
    )
    sys.modules["src.utils.reproducibility"] = _stub_module(
        "src.utils.reproducibility",
        seed_everything=lambda seed: None,
    )

    try:
        spec = importlib.util.spec_from_file_location(
            "eval_language_test_module",
            REPO_ROOT / "scripts" / "05_eval_language.py",
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Unable to load eval language script.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, module in original_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


eval_language = _load_eval_language_module()


class EvalLanguageMetricTests(unittest.TestCase):
    def test_pct_delta_returns_none_for_missing_or_nonfinite_values(self) -> None:
        self.assertIsNone(eval_language.pct_delta(None, 1.0))
        self.assertIsNone(eval_language.pct_delta(float("inf"), 1.0))
        self.assertIsNone(eval_language.pct_delta(1.0, float("nan")))

    def test_pct_delta_returns_percent_change_for_finite_values(self) -> None:
        self.assertEqual(eval_language.pct_delta(12.0, 10.0), 20.0)


if __name__ == "__main__":
    unittest.main()
