"""SLURM pipeline orchestrator for the Semantic ID experiment DAG."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import get_results_dir

logger = logging.getLogger(__name__)


@dataclass
class JobSpec:
    """One pipeline job definition."""

    name: str
    script: str
    args: list[str] = field(default_factory=list)
    gpus: int = 0
    deps: list[str] = field(default_factory=list)
    distributed: bool = False
    phase: str = "training"
    dependency_condition: str = "afterok"
    time_override: str | None = None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    results_dir = get_results_dir()
    manifest_path = results_dir / "pipeline_manifest.json"
    pipeline = build_pipeline(mode=args.mode)

    if args.mode == "status":
        manifest = load_manifest(manifest_path)
        print_status(manifest)
        return

    if args.mode == "full":
        manifest = submit_pipeline(pipeline, args=args, previous_manifest={})
    elif args.mode == "resume":
        manifest = submit_resume_pipeline(pipeline, args=args, manifest_path=manifest_path)
    elif args.mode == "eval-only":
        manifest = submit_pipeline(pipeline, args=args, previous_manifest=load_manifest(manifest_path))
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    save_manifest(manifest_path, manifest)
    logger.info("Wrote pipeline manifest to %s", manifest_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["full", "status", "resume", "eval-only"], default="full")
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


def build_pipeline(mode: str) -> list[JobSpec]:
    """Build the executable subset of the pipeline for the chosen mode."""
    repo_scripts = Path(__file__).resolve().parent

    data_jobs = [
        JobSpec("prepare_beauty", "01_prepare_data.py", ["data=beauty"], gpus=0, phase="phase1"),
        JobSpec("prepare_sports", "01_prepare_data.py", ["data=sports"], gpus=0, phase="phase1"),
        JobSpec(
            "sasrec_beauty",
            "02_train_sasrec.py",
            ["data=beauty"],
            gpus=1,
            deps=["prepare_beauty"],
            phase="phase1",
        ),
        JobSpec(
            "sasrec_sports",
            "02_train_sasrec.py",
            ["data=sports"],
            gpus=1,
            deps=["prepare_sports"],
            phase="phase1",
        ),
        JobSpec(
            "rqvae_beauty",
            "03_train_rqvae.py",
            ["data=beauty"],
            gpus=1,
            deps=["sasrec_beauty"],
            phase="phase2",
        ),
        JobSpec(
            "rqvae_sports",
            "03_train_rqvae.py",
            ["data=sports"],
            gpus=1,
            deps=["sasrec_sports"],
            phase="phase2",
        ),
    ]

    family_jobs: list[JobSpec] = []
    family_script = repo_scripts / "06_run_strategy_family.py"
    if family_script.exists():
        family_prefix = "family"
        family_time_defaults = {
            "lora_qlora": os.environ.get("SID_TIME_LORA_QLORA", "48:00:00"),
            "cross_attn": os.environ.get("SID_TIME_CROSS_ATTN", "24:00:00"),
            "vocab_ext": os.environ.get("SID_TIME_VOCAB_EXT", "24:00:00"),
            "full_ft": os.environ.get("SID_TIME_FULL_FT", "24:00:00"),
        }
        family_specs = [
            ("lora_qlora", 1),
            ("cross_attn", 1),
            ("vocab_ext", 1),
            ("full_ft", 2),
        ]
        for family_name, gpus in family_specs:
            family_args = ["--family", family_name]
            if mode == "eval-only":
                family_args.append("--eval-only")
            family_jobs.append(
                JobSpec(
                    name=f"{family_prefix}_{family_name}",
                    script="06_run_strategy_family.py",
                    args=family_args,
                    gpus=gpus,
                    deps=[] if mode == "eval-only" else ["rqvae_beauty", "rqvae_sports"],
                    phase="phase5" if mode == "eval-only" else "phase4",
                    time_override=family_time_defaults[family_name],
                )
            )

    aggregate_jobs: list[JobSpec] = []
    aggregate_script = repo_scripts / "07_aggregate_results.py"
    if aggregate_script.exists():
        aggregate_deps = [job.name for job in family_jobs]
        aggregate_jobs.append(
            JobSpec(
                "aggregate",
                "07_aggregate_results.py",
                [],
                gpus=0,
                deps=aggregate_deps,
                phase="phase6",
                dependency_condition="afterany",
            )
        )

    if mode == "eval-only":
        return family_jobs + aggregate_jobs
    return data_jobs + family_jobs + aggregate_jobs


def submit_pipeline(
    pipeline: list[JobSpec],
    args: argparse.Namespace,
    previous_manifest: dict,
) -> dict:
    """Submit a fresh pipeline or a pipeline fragment."""
    manifest = {
        "updated_at": _utcnow(),
        "mode": args.mode,
        "jobs": {},
    }

    job_ids: dict[str, str] = {}
    for job in pipeline:
        submitted_id = submit_job(job, args=args, dep_job_ids=job_ids, previous_manifest=previous_manifest)
        manifest["jobs"][job.name] = {
            **asdict(job),
            "slurm_job_id": submitted_id,
            "status": "SUBMITTED" if submitted_id else "DRY_RUN",
            "submitted_at": _utcnow(),
        }
        if submitted_id:
            job_ids[job.name] = submitted_id

    return manifest


def submit_resume_pipeline(
    pipeline: list[JobSpec],
    args: argparse.Namespace,
    manifest_path: Path,
) -> dict:
    """Resume failed or incomplete work while preserving completed jobs."""
    previous_manifest = load_manifest(manifest_path)
    previous_jobs = previous_manifest.get("jobs", {})

    manifest = {
        "updated_at": _utcnow(),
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
            job,
            args=args,
            dep_job_ids=new_job_ids,
            previous_manifest=manifest,
        )
        manifest["jobs"][job.name] = {
            **asdict(job),
            "slurm_job_id": submitted_id or prior_id,
            "status": "SUBMITTED" if submitted_id else prior_status,
            "submitted_at": _utcnow(),
        }
        if submitted_id:
            new_job_ids[job.name] = submitted_id

    return manifest


def submit_job(
    job: JobSpec,
    args: argparse.Namespace,
    dep_job_ids: dict[str, str],
    previous_manifest: dict,
) -> str | None:
    """Submit one job via ``sbatch --wrap`` and return the SLURM job ID."""
    dep_ids: list[str] = []
    manifest_jobs = previous_manifest.get("jobs", {})
    for dep_name in job.deps:
        if dep_name in dep_job_ids:
            dep_ids.append(dep_job_ids[dep_name])
            continue

        prior = manifest_jobs.get(dep_name, {})
        prior_id = str(prior.get("slurm_job_id", "")).strip()
        prior_status = query_job_state(prior_id) if prior_id else prior.get("status", "")
        # In resume mode, a previously completed dependency is already satisfied
        # and should not be reattached via `afterok:<old_jobid>`. Some Grace
        # submissions reject those historical job IDs as dependency targets.
        if prior_id and prior_status in {"RUNNING", "PENDING", "CONFIGURING"}:
            dep_ids.append(prior_id)

    script_path = write_job_script(job, python_executable=args.python)
    logs_dir = get_results_dir() / "slurm_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    sbatch_cmd = ["sbatch", "--parsable", f"--job-name={job.name}", "--ntasks=1"]
    if args.account:
        sbatch_cmd.append(f"--account={args.account}")
    if args.partition:
        sbatch_cmd.append(f"--partition={args.partition}")
    if dep_ids:
        sbatch_cmd.append(f"--dependency={job.dependency_condition}:{':'.join(dep_ids)}")

    if job.gpus > 0:
        sbatch_cmd.append(f"--gres=gpu:{job.gpus}")
        sbatch_cmd.append(f"--cpus-per-task={max(1, job.gpus * args.cpus_per_gpu)}")
        sbatch_cmd.append(f"--mem={scale_memory_spec(str(args.mem_per_gpu), factor=job.gpus)}")
        sbatch_cmd.append(f"--time={job.time_override or args.time_gpu}")
    else:
        sbatch_cmd.append(f"--cpus-per-task={args.cpus_cpu_job}")
        sbatch_cmd.append(f"--mem={args.mem_cpu_job}")
        sbatch_cmd.append(f"--time={job.time_override or args.time_cpu}")

    sbatch_cmd.append(f"--output={logs_dir / f'{job.name}-%j.out'}")
    sbatch_cmd.append(str(script_path))

    logger.info("Submitting %s: %s", job.name, " ".join(shlex.quote(part) for part in sbatch_cmd))
    if args.dry_run:
        return None

    completed = subprocess.run(sbatch_cmd, capture_output=True, text=True)
    combined = completed.stdout + completed.stderr
    if completed.stderr.strip():
        logger.warning("sbatch stderr for %s: %s", job.name, completed.stderr.strip())

    match = re.search(r"Submitted batch job (\d+)", combined)
    if match:
        return match.group(1)

    # Fallback: check if stdout is just a bare job ID (common with --parsable)
    bare_id = completed.stdout.strip()
    if bare_id and bare_id.isdigit():
        return bare_id

    raise RuntimeError(
        f"sbatch did not return a valid job id for {job.name}. "
        f"stdout={completed.stdout!r} stderr={completed.stderr!r} rc={completed.returncode}"
    )


def build_job_command(job: JobSpec, python_executable: str) -> str:
    """Build the Python or torchrun command for a job script."""
    script_path = f"scripts/{job.script}"
    quoted_args = " ".join(shlex.quote(arg) for arg in job.args)
    if job.distributed and job.gpus > 1:
        base_cmd = (
            f"{shlex.quote(python_executable)} -m torch.distributed.run --standalone --nproc_per_node={job.gpus} "
            f"{shlex.quote(script_path)} {quoted_args}"
        ).strip()
    else:
        base_cmd = f"{shlex.quote(python_executable)} {shlex.quote(script_path)} {quoted_args}".strip()
    return base_cmd


def write_job_script(job: JobSpec, python_executable: str) -> Path:
    """Materialize a small SLURM job script and return its path."""
    repo_root = Path.cwd()
    scripts_dir = get_results_dir() / "slurm_scripts"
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


def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {"jobs": {}}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def query_job_state(job_id: str) -> str:
    """Query one job state from SLURM using ``sacct`` with ``squeue`` fallback."""
    if not job_id:
        return "UNKNOWN"

    sacct_cmd = [
        "sacct",
        "-j",
        job_id,
        "--format=State",
        "--parsable2",
        "--noheader",
    ]
    try:
        completed = subprocess.run(sacct_cmd, check=True, capture_output=True, text=True)
        states = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if states:
            return states[0].split("|", 1)[0]
    except Exception:
        pass

    squeue_cmd = ["squeue", "-j", job_id, "-h", "-o", "%T"]
    try:
        completed = subprocess.run(squeue_cmd, check=True, capture_output=True, text=True)
        state = completed.stdout.strip()
        if state:
            return state.upper()
    except Exception:
        pass

    return "UNKNOWN"


def print_status(manifest: dict) -> None:
    jobs = manifest.get("jobs", {})
    if not jobs:
        print("No manifest found.")
        return

    rows = []
    for name, info in jobs.items():
        job_id = str(info.get("slurm_job_id", "")).strip()
        state = query_job_state(job_id) if job_id else str(info.get("status", "UNKNOWN"))
        rows.append((name, job_id or "-", state, info.get("phase", "-"), info.get("script", "-")))

    name_width = max(len(row[0]) for row in rows)
    state_width = max(len(row[2]) for row in rows)
    print(f"{'JOB':<{name_width}}  {'JOBID':<10}  {'STATE':<{state_width}}  PHASE    SCRIPT")
    for name, job_id, state, phase, script in rows:
        print(f"{name:<{name_width}}  {job_id:<10}  {state:<{state_width}}  {phase:<7}  {script}")


def scale_memory_spec(spec: str, factor: int) -> str:
    """Scale an SLURM memory string like ``180G`` by an integer factor."""
    if factor <= 1:
        return spec

    suffix = ""
    digits = spec
    while digits and digits[-1].isalpha():
        suffix = digits[-1] + suffix
        digits = digits[:-1]

    try:
        value = int(digits)
    except ValueError:
        return spec
    return f"{value * factor}{suffix}"


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
