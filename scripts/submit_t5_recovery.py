"""Submit only the failing T5 jobs without disturbing the main pipeline.

This helper is meant for Grace recovery runs when the broader pipeline is
already in flight and only `full_ft_t5` / `cross_attn_t5` need attention.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orchestrate import JobSpec, load_manifest, print_status, save_manifest, submit_pipeline, submit_resume_pipeline
from src.utils.config import get_results_dir

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    manifest_path = get_results_dir() / "t5_recovery_manifest.json"
    pipeline = build_recovery_pipeline(include_eval=args.include_eval)

    if args.mode == "status":
        print_status(load_manifest(manifest_path))
        return

    if args.mode == "submit":
        manifest = submit_pipeline(
            pipeline,
            args=args,
            previous_manifest=load_manifest(manifest_path),
        )
    elif args.mode == "resume":
        manifest = submit_resume_pipeline(
            pipeline,
            args=args,
            manifest_path=manifest_path,
        )
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    save_manifest(manifest_path, manifest)
    logger.info("Wrote T5 recovery manifest to %s", manifest_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["submit", "resume", "status"], default="submit")
    parser.add_argument("--include-eval", action="store_true")
    parser.add_argument("--python", default=os.environ.get("SID_PYTHON", "python"))
    parser.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT"))
    parser.add_argument("--partition", default=os.environ.get("SLURM_PARTITION"))
    parser.add_argument("--time-gpu", default=os.environ.get("SID_TIME_GPU", "08:00:00"))
    parser.add_argument("--time-cpu", default=os.environ.get("SID_TIME_CPU", "01:00:00"))
    parser.add_argument("--cpus-per-gpu", type=int, default=int(os.environ.get("SID_CPUS_PER_GPU", "24")))
    parser.add_argument("--cpus-cpu-job", type=int, default=int(os.environ.get("SID_CPUS_CPU_JOB", "2")))
    parser.add_argument("--mem-per-gpu", default=os.environ.get("SID_MEM_PER_GPU", "180G"))
    parser.add_argument("--mem-cpu-job", default=os.environ.get("SID_MEM_CPU_JOB", "8G"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_recovery_pipeline(include_eval: bool) -> list[JobSpec]:
    jobs = [
        JobSpec(
            name="retry_full_ft_t5",
            script="04_run_strategy.py",
            args=[
                "strategy=full_ft_t5",
                "training.optimizer=adafactor",
                # The main pipeline used 2 GPUs with grad_accum=64. Running the
                # recovery on a single GPU avoids DDP overhead, so double the
                # accumulation to keep the effective batch roughly aligned.
                "training.grad_accum=128",
            ],
            gpus=1,
            phase="recovery",
        ),
        JobSpec(
            name="retry_cross_attn_t5",
            script="04_run_strategy.py",
            args=["strategy=cross_attn_t5", "training.eval_first_step=50", "training.eval_sample_ratio=0.5"],
            gpus=1,
            phase="recovery",
        ),
    ]

    if include_eval:
        jobs.extend(
            [
                JobSpec(
                    name="retry_eval_full_ft_t5",
                    script="05_eval_language.py",
                    args=["strategy=full_ft_t5"],
                    gpus=1,
                    deps=["retry_full_ft_t5"],
                    phase="recovery",
                ),
                JobSpec(
                    name="retry_eval_cross_attn_t5",
                    script="05_eval_language.py",
                    args=["--sample-ratio", "0.5", "strategy=cross_attn_t5"],
                    gpus=1,
                    deps=["retry_cross_attn_t5"],
                    phase="recovery",
                ),
            ]
        )

    return jobs


if __name__ == "__main__":
    main()
