"""Submit the vocab-extension train/eval suite as separate SLURM jobs.

Pipeline (12 jobs total):
    4 × train            (vocab_ext_{t5,llama} × {beauty,sports})
    4 × eval_rec         (depends on matching train)
    4 × eval_lang        (depends on matching eval_rec)
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shlex
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orchestrate import JobSpec, load_manifest, print_status, query_job_state, save_manifest, scale_memory_spec

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    suite_root = get_suite_root()
    manifest_path = suite_root / "manifest.json"
    pipeline = build_pipeline(args)

    if args.mode == "status":
        print_status(load_manifest(manifest_path))
        return

    if args.mode == "submit":
        manifest = submit_pipeline(
            pipeline=pipeline,
            args=args,
            previous_manifest=load_manifest(manifest_path),
            suite_root=suite_root,
        )
    elif args.mode == "resume":
        manifest = submit_resume_pipeline(
            pipeline=pipeline,
            args=args,
            manifest_path=manifest_path,
            suite_root=suite_root,
        )
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    save_manifest(manifest_path, manifest)
    logger.info("Wrote vocab-ext suite manifest to %s", manifest_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["submit", "resume", "status"], default="submit")
    parser.add_argument("--python", default=os.environ.get("SID_PYTHON", "python"))
    parser.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT"))
    parser.add_argument("--partition", default=os.environ.get("SLURM_PARTITION"))
    parser.add_argument("--time-gpu", default=os.environ.get("SID_TIME_GPU", "09:00:00"))
    parser.add_argument(
        "--train-gpus",
        type=int,
        default=int(os.environ.get("SID_VOCAB_EXT_TRAIN_GPUS", "2")),
        help="Number of GPUs per vocab-extension training job.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=int(os.environ.get("SID_VOCAB_EXT_MAX_STEPS", "2500")),
        help="Maximum training steps for vocab-extension training jobs.",
    )
    parser.add_argument(
        "--eval-sample-ratio",
        type=float,
        default=float(os.environ.get("SID_EVAL_SAMPLE_RATIO", "0.5")),
    )
    parser.add_argument(
        "--test-sample-ratio",
        type=float,
        default=float(os.environ.get("SID_TEST_SAMPLE_RATIO", os.environ.get("SID_EVAL_SAMPLE_RATIO", "0.5"))),
    )
    parser.add_argument("--cpus-per-gpu", type=int, default=int(os.environ.get("SID_CPUS_PER_GPU", "24")))
    parser.add_argument("--mem-per-gpu", default=os.environ.get("SID_MEM_PER_GPU", "180G"))
    parser.add_argument(
        "--gpu-type",
        default=os.environ.get("SID_GPU_TYPE"),
        help="Optional GPU type for --gres (e.g. a100, a40). Leave unset for any.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_pipeline(args: argparse.Namespace) -> list[JobSpec]:
    analysis_dir = "results/vocab_ext/weight_analysis"
    jobs: list[JobSpec] = []

    def result_path(tag: str) -> str:
        return f"results/vocab_ext/structured/{tag}.json"

    def train_job(strategy: str, dataset: str) -> JobSpec:
        tag = f"{strategy}_{dataset}"
        return JobSpec(
            name=f"{tag}_train",
            script="04_run_strategy.py",
            args=[
                "--result-path",
                result_path(tag),
                f"data={dataset}",
                f"strategy={strategy}",
                f"training.max_steps={args.max_steps}",
                "training.eval_every_steps=500",
                "training.eval_first_step=50",
                f"training.eval_sample_ratio={args.eval_sample_ratio}",
                "training.early_stopping.enabled=true",
                "training.early_stopping.patience=2",
            ],
            gpus=args.train_gpus,
            distributed=args.train_gpus > 1,
            phase="vocab_ext_train",
            time_override=args.time_gpu,
        )

    def rec_eval_job(strategy: str, dataset: str, deps: list[str]) -> JobSpec:
        tag = f"{strategy}_{dataset}"
        return JobSpec(
            name=f"{tag}_eval_rec",
            script="05_eval_rec_metrics.py",
            args=[
                "--result-path",
                result_path(tag),
                "--datasets",
                dataset,
                "--split",
                "test",
                "--sample-ratio",
                str(args.test_sample_ratio),
                f"data={dataset}",
                f"strategy={strategy}",
            ],
            gpus=1,
            deps=deps,
            phase="vocab_ext_eval_rec",
            time_override=args.time_gpu,
        )

    def lang_eval_job(strategy: str, dataset: str, deps: list[str]) -> JobSpec:
        tag = f"{strategy}_{dataset}"
        return JobSpec(
            name=f"{tag}_eval_lang",
            script="05_eval_language.py",
            args=[
                "--result-path",
                result_path(tag),
                "--analysis-dir",
                analysis_dir,
                "--datasets",
                dataset,
                "--sample-ratio",
                str(args.test_sample_ratio),
                f"data={dataset}",
                f"strategy={strategy}",
            ],
            gpus=1,
            deps=deps,
            phase="vocab_ext_eval_lang",
            time_override=args.time_gpu,
        )

    train_specs = [
        ("vocab_ext_t5", "beauty"),
        ("vocab_ext_t5", "sports"),
        ("vocab_ext_llama", "beauty"),
        ("vocab_ext_llama", "sports"),
    ]
    for strategy, dataset in train_specs:
        train = train_job(strategy=strategy, dataset=dataset)
        jobs.append(train)
        rec = rec_eval_job(strategy=strategy, dataset=dataset, deps=[train.name])
        jobs.append(rec)
        jobs.append(lang_eval_job(strategy=strategy, dataset=dataset, deps=[rec.name]))

    return jobs


def submit_pipeline(
    pipeline: list[JobSpec],
    args: argparse.Namespace,
    previous_manifest: dict,
    suite_root: Path,
) -> dict:
    manifest = {
        "updated_at": utcnow(),
        "mode": args.mode,
        "jobs": {},
    }

    job_ids: dict[str, str] = {}
    for job in pipeline:
        submitted_id = submit_job(
            job=job,
            args=args,
            dep_job_ids=job_ids,
            previous_manifest=previous_manifest,
            suite_root=suite_root,
        )
        manifest["jobs"][job.name] = {
            **asdict(job),
            "slurm_job_id": submitted_id,
            "status": "SUBMITTED" if submitted_id else "DRY_RUN",
            "submitted_at": utcnow(),
        }
        if submitted_id:
            job_ids[job.name] = submitted_id

    return manifest


def submit_resume_pipeline(
    pipeline: list[JobSpec],
    args: argparse.Namespace,
    manifest_path: Path,
    suite_root: Path,
) -> dict:
    previous_manifest = load_manifest(manifest_path)
    previous_jobs = previous_manifest.get("jobs", {})

    manifest = {
        "updated_at": utcnow(),
        "mode": args.mode,
        "jobs": previous_jobs.copy(),
    }
    new_job_ids: dict[str, str] = {}

    for job in pipeline:
        prior = previous_jobs.get(job.name, {})
        prior_id = str(prior.get("slurm_job_id", "")).strip()
        prior_status = query_job_state(prior_id) if prior_id else prior.get("status", "UNKNOWN")

        if prior_status in {"COMPLETED", "COMPLETING"}:
            manifest["jobs"][job.name] = {
                **asdict(job),
                "slurm_job_id": prior_id,
                "status": prior_status,
                "submitted_at": prior.get("submitted_at"),
            }
            continue

        submitted_id = submit_job(
            job=job,
            args=args,
            dep_job_ids=new_job_ids,
            previous_manifest=manifest,
            suite_root=suite_root,
        )
        manifest["jobs"][job.name] = {
            **asdict(job),
            "slurm_job_id": submitted_id or prior_id,
            "status": "SUBMITTED" if submitted_id else prior_status,
            "submitted_at": utcnow(),
        }
        if submitted_id:
            new_job_ids[job.name] = submitted_id

    return manifest


def submit_job(
    job: JobSpec,
    args: argparse.Namespace,
    dep_job_ids: dict[str, str],
    previous_manifest: dict,
    suite_root: Path,
) -> str | None:
    dep_ids: list[str] = []
    manifest_jobs = previous_manifest.get("jobs", {})
    for dep_name in job.deps:
        if dep_name in dep_job_ids:
            dep_ids.append(dep_job_ids[dep_name])
            continue

        prior = manifest_jobs.get(dep_name, {})
        prior_id = str(prior.get("slurm_job_id", "")).strip()
        prior_status = query_job_state(prior_id) if prior_id else prior.get("status", "")
        if prior_id and prior_status in {"RUNNING", "PENDING", "CONFIGURING"}:
            dep_ids.append(prior_id)

    script_path = write_job_script(job, python_executable=args.python, suite_root=suite_root)
    logs_dir = suite_root / "slurm_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    sbatch_cmd = ["sbatch", "--parsable", f"--job-name={job.name}", "--ntasks=1"]
    if args.account:
        sbatch_cmd.append(f"--account={args.account}")
    if args.partition:
        sbatch_cmd.append(f"--partition={args.partition}")
    if dep_ids:
        sbatch_cmd.append(f"--dependency={job.dependency_condition}:{':'.join(dep_ids)}")

    gres_spec = f"gpu:{args.gpu_type}:{job.gpus}" if args.gpu_type else f"gpu:{job.gpus}"
    sbatch_cmd.append(f"--gres={gres_spec}")
    sbatch_cmd.append(f"--cpus-per-task={max(1, job.gpus * args.cpus_per_gpu)}")
    sbatch_cmd.append(f"--mem={scale_memory_spec(str(args.mem_per_gpu), factor=job.gpus)}")
    sbatch_cmd.append(f"--time={job.time_override or args.time_gpu}")
    sbatch_cmd.append(f"--output={logs_dir / f'{job.name}-%j.out'}")
    sbatch_cmd.append(str(script_path))

    logger.info("Submitting %s: %s", job.name, " ".join(shlex.quote(part) for part in sbatch_cmd))
    if args.dry_run:
        return None

    completed = subprocess.run(sbatch_cmd, capture_output=True, text=True, check=False)
    combined = completed.stdout + completed.stderr
    if completed.stderr.strip():
        logger.warning("sbatch stderr for %s: %s", job.name, completed.stderr.strip())

    match = re.search(r"Submitted batch job (\d+)", combined)
    if match:
        return match.group(1)

    bare_id = completed.stdout.strip()
    if bare_id and bare_id.isdigit():
        return bare_id

    raise RuntimeError(
        f"sbatch did not return a valid job id for {job.name}. "
        f"stdout={completed.stdout!r} stderr={completed.stderr!r} rc={completed.returncode}"
    )


def build_job_command(job: JobSpec, python_executable: str) -> str:
    script_path = f"scripts/{job.script}"
    quoted_args = " ".join(shlex.quote(arg) for arg in job.args)
    if job.distributed and job.gpus > 1:
        return (
            f"{shlex.quote(python_executable)} -m torch.distributed.run --standalone "
            f"--nproc_per_node={job.gpus} {shlex.quote(script_path)} {quoted_args}"
        ).strip()
    return f"{shlex.quote(python_executable)} {shlex.quote(script_path)} {quoted_args}".strip()


def write_job_script(job: JobSpec, python_executable: str, suite_root: Path) -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    scripts_dir = suite_root / "slurm_scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    script_path = scripts_dir / f"{job.name}.sh"

    command = build_job_command(job, python_executable=python_executable)
    contents = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"cd {shlex.quote(str(repo_root))}",
            "source jobs/grace_env.sh",
            command,
            "",
        ]
    )
    script_path.write_text(contents, encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def get_suite_root() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    path = repo_root / "results" / "vocab_ext"
    path.mkdir(parents=True, exist_ok=True)
    (path / "structured").mkdir(parents=True, exist_ok=True)
    (path / "weight_analysis").mkdir(parents=True, exist_ok=True)
    return path


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
