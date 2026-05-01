from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, relative_path: str):
    module_path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class GraceFamilyPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.orchestrate = _load_module("sid_orchestrate_test", "scripts/orchestrate.py")
        cls.family_runner = _load_module("sid_family_runner_test", "scripts/06_run_strategy_family.py")
        cls.cross_attn_suite = _load_module("sid_cross_attn_suite_test", "scripts/submit_cross_attn_suite.py")
        cls.vocab_ext_suite = _load_module("sid_vocab_ext_suite_test", "scripts/submit_vocab_ext_suite.py")
        cls.lora_qlora_suite = _load_module("sid_lora_qlora_suite_test", "scripts/submit_lora_qlora_suite.py")

    def test_full_pipeline_uses_family_jobs(self) -> None:
        pipeline = self.orchestrate.build_pipeline("full")
        job_names = {job.name for job in pipeline}

        self.assertIn("family_lora_qlora", job_names)
        self.assertIn("family_cross_attn", job_names)
        self.assertIn("family_vocab_ext", job_names)
        self.assertIn("family_full_ft", job_names)
        self.assertNotIn("lora_t5_r16", job_names)
        self.assertNotIn("eval_cross_attn_t5", job_names)

        aggregate_job = next(job for job in pipeline if job.name == "aggregate")
        self.assertEqual(aggregate_job.dependency_condition, "afterany")
        self.assertEqual(
            aggregate_job.deps,
            ["family_lora_qlora", "family_cross_attn", "family_vocab_ext", "family_full_ft"],
        )

    def test_eval_only_pipeline_skips_data_jobs(self) -> None:
        pipeline = self.orchestrate.build_pipeline("eval-only")
        job_names = {job.name for job in pipeline}

        self.assertNotIn("prepare_beauty", job_names)
        self.assertNotIn("rqvae_beauty", job_names)

        family_job = next(job for job in pipeline if job.name == "family_cross_attn")
        self.assertEqual(family_job.args, ["--family", "cross_attn", "--eval-only"])
        self.assertEqual(family_job.deps, [])

    def test_full_ft_family_uses_torchrun(self) -> None:
        variant = self.family_runner.FAMILY_VARIANTS["full_ft"][0]

        class Namespace:
            python = "python"
            overrides = ["data=beauty"]
            perplexity_max_samples = None
            perplexity_batch_size = None
            mmlu_limit = None
            mmlu_batch_size = None
            mmlu_fewshot = None
            max_singular_values = None
            keep_quantization = False

        command = self.family_runner.build_train_command(variant, Namespace())
        self.assertEqual(
            command,
            [
                "python",
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                "scripts/04_run_strategy.py",
                "strategy=full_ft_t5",
                "data=beauty",
            ],
        )

    def test_cross_attn_family_halves_eval_work(self) -> None:
        variant = self.family_runner.FAMILY_VARIANTS["cross_attn"][0]

        class Namespace:
            python = "python"
            overrides = ["data=beauty"]
            perplexity_max_samples = None
            perplexity_batch_size = None
            mmlu_limit = None
            mmlu_batch_size = None
            mmlu_fewshot = None
            max_singular_values = None
            keep_quantization = False

        train_command = self.family_runner.build_train_command(variant, Namespace())
        eval_command = self.family_runner.build_eval_command(variant, Namespace())

        self.assertIn("training.eval_first_step=50", train_command)
        self.assertIn("training.eval_sample_ratio=0.5", train_command)
        self.assertIn("--sample-ratio", eval_command)
        self.assertIn("0.5", eval_command)

    def test_cross_attn_suite_jobs_halve_eval_work(self) -> None:
        class Namespace:
            time_gpu = "09:00:00"
            existing_t5_beauty_checkpoint = "checkpoints/cross_attn_t5/beauty/best"

        pipeline = self.cross_attn_suite.build_pipeline(Namespace())

        train_jobs = [job for job in pipeline if job.name.endswith("_train")]
        rec_eval_jobs = [job for job in pipeline if "_eval_rec" in job.name]
        lang_eval_jobs = [job for job in pipeline if "_eval_lang" in job.name]

        self.assertTrue(train_jobs)
        self.assertTrue(rec_eval_jobs)
        self.assertTrue(lang_eval_jobs)

        for job in train_jobs:
            self.assertIn("training.eval_first_step=50", job.args)
            self.assertIn("training.eval_sample_ratio=0.5", job.args)

        for job in rec_eval_jobs + lang_eval_jobs:
            self.assertIn("--sample-ratio", job.args)
            self.assertIn("0.5", job.args)

    def test_vocab_ext_suite_uses_four_train_and_eight_eval_jobs(self) -> None:
        class Namespace:
            time_gpu = "09:00:00"
            train_gpus = 2
            max_steps = 2500

        pipeline = self.vocab_ext_suite.build_pipeline(Namespace())

        train_jobs = [job for job in pipeline if job.name.endswith("_train")]
        rec_eval_jobs = [job for job in pipeline if "_eval_rec" in job.name]
        lang_eval_jobs = [job for job in pipeline if "_eval_lang" in job.name]

        self.assertEqual(len(train_jobs), 4)
        self.assertEqual(len(rec_eval_jobs), 4)
        self.assertEqual(len(lang_eval_jobs), 4)

        for job in train_jobs:
            self.assertEqual(job.gpus, 2)
            self.assertTrue(job.distributed)
            self.assertIn("training.max_steps=2500", job.args)
            self.assertIn("training.eval_first_step=50", job.args)
            self.assertIn("training.eval_sample_ratio=0.5", job.args)

        for job in rec_eval_jobs + lang_eval_jobs:
            self.assertEqual(job.gpus, 1)
            self.assertIn("--sample-ratio", job.args)
            self.assertIn("0.5", job.args)

    def test_vocab_ext_suite_honors_custom_train_resources(self) -> None:
        class Namespace:
            time_gpu = "15:00:00"
            train_gpus = 1
            max_steps = 2600

        pipeline = self.vocab_ext_suite.build_pipeline(Namespace())
        train_jobs = [job for job in pipeline if job.name.endswith("_train")]

        self.assertEqual(len(train_jobs), 4)
        for job in train_jobs:
            self.assertEqual(job.gpus, 1)
            self.assertFalse(job.distributed)
            self.assertIn("training.max_steps=2600", job.args)
            self.assertEqual(job.time_override, "15:00:00")

    def test_lora_qlora_suite_uses_four_train_and_eight_eval_jobs(self) -> None:
        class Namespace:
            time_gpu = "18:00:00"
            max_steps = 2500
            eval_every_steps = 500
            eval_first_step = 50
            eval_sample_ratio = 0.5
            test_sample_ratio = 0.5
            early_stopping_patience = 2
            early_stopping_min_steps = 1000

        pipeline = self.lora_qlora_suite.build_pipeline(Namespace())

        train_jobs = [job for job in pipeline if job.name.endswith("_train")]
        rec_eval_jobs = [job for job in pipeline if "_eval_rec" in job.name]
        lang_eval_jobs = [job for job in pipeline if "_eval_lang" in job.name]

        self.assertEqual(len(train_jobs), 4)
        self.assertEqual(len(rec_eval_jobs), 4)
        self.assertEqual(len(lang_eval_jobs), 4)

        for job in train_jobs:
            self.assertEqual(job.gpus, 1)
            self.assertFalse(job.distributed)
            self.assertIn("training.max_steps=2500", job.args)
            self.assertIn("training.eval_first_step=50", job.args)
            self.assertIn("training.eval_sample_ratio=0.5", job.args)
            self.assertEqual(job.time_override, "18:00:00")

        for job in rec_eval_jobs + lang_eval_jobs:
            self.assertEqual(job.gpus, 1)
            self.assertIn("--sample-ratio", job.args)
            self.assertIn("0.5", job.args)
            self.assertEqual(job.time_override, "18:00:00")

        for rec_job in rec_eval_jobs:
            self.assertTrue(rec_job.deps)
            self.assertTrue(rec_job.deps[0].endswith("_train"))

        for lang_job in lang_eval_jobs:
            self.assertTrue(lang_job.deps)
            self.assertTrue(lang_job.deps[0].endswith("_eval_rec"))


if __name__ == "__main__":
    unittest.main()
