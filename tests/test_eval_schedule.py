from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, relative_path: str):
    module_path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_schedule = _load_module("sid_eval_schedule_test", "src/training/eval_schedule.py")


class EvalScheduleTests(unittest.TestCase):
    def test_default_schedule_matches_eval_every_steps(self) -> None:
        self.assertFalse(eval_schedule.should_run_eval(50, total_steps=2500, eval_every_steps=500))
        self.assertTrue(eval_schedule.should_run_eval(500, total_steps=2500, eval_every_steps=500))

    def test_offset_schedule_starts_at_fifty_then_every_five_hundred(self) -> None:
        self.assertFalse(eval_schedule.should_run_eval(49, total_steps=2500, eval_every_steps=500, eval_first_step=50))
        self.assertTrue(eval_schedule.should_run_eval(50, total_steps=2500, eval_every_steps=500, eval_first_step=50))
        self.assertTrue(eval_schedule.should_run_eval(550, total_steps=2500, eval_every_steps=500, eval_first_step=50))
        self.assertTrue(eval_schedule.should_run_eval(1050, total_steps=2500, eval_every_steps=500, eval_first_step=50))
        self.assertFalse(eval_schedule.should_run_eval(500, total_steps=2500, eval_every_steps=500, eval_first_step=50))

    def test_last_step_still_forces_eval(self) -> None:
        self.assertTrue(eval_schedule.should_run_eval(225, total_steps=225, eval_every_steps=500, eval_first_step=50))


if __name__ == "__main__":
    unittest.main()
