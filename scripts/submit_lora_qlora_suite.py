"""Submit the LoRA/QLoRA train/eval suite as separate SLURM jobs.

Pipeline (12 jobs total):
    4 x train            (lora_t5 / qlora_llama x beauty / sports)
    4 x eval_rec         (depends on matching train)
    4 x eval_lang        (depends on matching eval_rec to avoid JSON write races)
"""

from __future__ import annotations

import argparse
import importlib.util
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
from src.evaluation.common import MMLU_TASKS

logger = logging.getLogger(__name__)

REQUIRED_DATA_FILES = (
    "stats.json",
    "user_sequences.pt",
    "val.pt",
    "test.pt",
    "sid_tokenizer.pt",
)

REQUIRED_MODELS: dict[str, tuple[str, ...]] = {
    "models/flan-t5-xl": (
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer_config.json",
        "spiece.model",
    ),
    "models/Qwen2.5-7B": (
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ),
}

REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "bitsandbytes",
    "datasets",
    "lm_eval",
)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    suite_root = get_suite_root()
    manifest_path = suite_root / "manifest.json"

    if args.mode == "preflight":
        run_preflight(
            repo_root=Path(__file__).resolve().parent.parent,
            datasets=args.datasets,
            strategies=args.strategies,
        )
        logger.info("LoRA/QLoRA suite preflight passed.")
        return

    pipeline = build_pipeline(args)

    if args.mode == "status":
        print_status(load_manifest(manifest_path))
        return

    if not args.skip_preflight:
        run_preflight(
            repo_root=Path(__file__).resolve().parent.parent,
            datasets=args.datasets,
            strategies=args.strategies,
        )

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
    logger.info("Wrote LoRA/QLoRA suite manifest to %s", manifest_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["submit", "resume", "status", "preflight"], default="submit")
    parser.add_argument("--python", default=os.environ.get("SID_PYTHON", "python"))
    parser.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT"))
    parser.add_argument("--partition", default=os.environ.get("SLURM_PARTITION"))
    parser.add_argument("--time-gpu", default=os.environ.get("SID_TIME_LORA_QLORA", "18:00:00"))
    parser.add_argument(
        "--time-eval-gpu",
        default=os.environ.get("SID_TIME_LORA_QLORA_EVAL", os.environ.get("SID_TIME_LORA_QLORA", "18:00:00")),
        help="Walltime for eval jobs. Defaults to --time-gpu.",
    )
    parser.add_argument("--max-steps", type=int, default=int(os.environ.get("SID_MAX_STEPS", "2500")))
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=int(os.environ.get("SID_EVAL_EVERY_STEPS", "500")),
    )
    parser.add_argument(
        "--eval-first-step",
        type=int,
        default=int(os.environ.get("SID_EVAL_FIRST_STEP", "50")),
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
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=int(os.environ.get("SID_EARLY_STOPPING_PATIENCE", "2")),
    )
    parser.add_argument(
        "--early-stopping-min-steps",
        type=int,
        default=int(os.environ.get("SID_EARLY_STOPPING_MIN_STEPS", "1000")),
    )
    parser.add_argument("--cpus-per-gpu", type=int, default=int(os.environ.get("SID_CPUS_PER_GPU", "24")))
    parser.add_argument(
        "--eval-cpus-per-gpu",
        type=int,
        default=int(os.environ.get("SID_EVAL_CPUS_PER_GPU", os.environ.get("SID_CPUS_PER_GPU", "24"))),
        help="CPUs per GPU for eval jobs. Defaults to --cpus-per-gpu.",
    )
    parser.add_argument("--mem-per-gpu", default=os.environ.get("SID_MEM_PER_GPU", "180G"))
    parser.add_argument(
        "--eval-mem-per-gpu",
        default=os.environ.get("SID_EVAL_MEM_PER_GPU", os.environ.get("SID_MEM_PER_GPU", "180G")),
        help="Memory per GPU for eval jobs. Defaults to --mem-per-gpu.",
    )
    parser.add_argument(
        "--gpu-type",
        default=os.environ.get("SID_GPU_TYPE", "a100"),
        help="GPU type passed to --gres (defaults to a100 for this suite).",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["lora_t5", "qlora_llama"],
        default=["lora_t5", "qlora_llama"],
        help="Strategy subset to submit.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["beauty", "sports"],
        default=["beauty", "sports"],
        help="Dataset subset to submit.",
    )
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_pipeline(args: argparse.Namespace) -> list[JobSpec]:
    analysis_dir = "results/lora_qlora/weight_analysis"
    jobs: list[JobSpec] = []

    def result_path(tag: str) -> str:
        return f"results/lora_qlora/structured/{tag}.json"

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
                f"training.eval_every_steps={args.eval_every_steps}",
                f"training.eval_first_step={args.eval_first_step}",
                f"training.eval_sample_ratio={args.eval_sample_ratio}",
                "training.early_stopping.enabled=true",
                f"training.early_stopping.patience={args.early_stopping_patience}",
                f"training.early_stopping.min_steps={args.early_stopping_min_steps}",
            ],
            gpus=1,
            distributed=False,
            phase="lora_qlora_train",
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
            phase="lora_qlora_eval_rec",
            time_override=args.time_eval_gpu,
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
            phase="lora_qlora_eval_lang",
            time_override=args.time_eval_gpu,
        )

    train_specs = [
        (strategy, dataset)
        for strategy in ("lora_t5", "qlora_llama")
        for dataset in ("beauty", "sports")
        if strategy in args.strategies and dataset in args.datasets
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
    is_eval_job = job.phase in {"lora_qlora_eval_rec", "lora_qlora_eval_lang"}
    cpus_per_gpu = args.eval_cpus_per_gpu if is_eval_job else args.cpus_per_gpu
    mem_per_gpu = args.eval_mem_per_gpu if is_eval_job else args.mem_per_gpu
    sbatch_cmd.append(f"--cpus-per-task={max(1, job.gpus * cpus_per_gpu)}")
    sbatch_cmd.append(f"--mem={scale_memory_spec(str(mem_per_gpu), factor=job.gpus)}")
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


def run_preflight(
    repo_root: Path,
    datasets: list[str] | tuple[str, ...] = ("beauty", "sports"),
    strategies: list[str] | tuple[str, ...] = ("lora_t5", "qlora_llama"),
) -> None:
    issues: list[str] = []
    issues.extend(check_required_packages())
    issues.extend(check_processed_data(repo_root, datasets=datasets))
    issues.extend(check_models(repo_root, strategies=strategies))
    issues.extend(check_eval_caches())

    if not issues:
        return

    bullet_lines = "\n".join(f"  - {issue}" for issue in issues)
    raise RuntimeError(
        "LoRA/QLoRA suite preflight failed:\n"
        f"{bullet_lines}\n\n"
        "Suggested fixes:\n"
        "  - Run `bash jobs/check_setup.sh` on Grace.\n"
        "  - Sync or prefetch the backbone models into `models/flan-t5-xl` and `models/Qwen2.5-7B`.\n"
        "  - Make sure `data/beauty/processed` and `data/sports/processed` contain the Phase 2 artifacts.\n"
        "  - If language eval caches are missing, run `SID_PREFETCH_EVAL_DATA=1 bash jobs/setup_env.sh`.\n"
        "  - Re-run with `--skip-preflight` only if you have already validated the environment manually."
    )


def check_required_packages() -> list[str]:
    issues: list[str] = []
    for package in REQUIRED_PACKAGES:
        if importlib.util.find_spec(package) is None:
            issues.append(f"Missing Python package `{package}` in the active Grace environment.")
    return issues


def check_processed_data(repo_root: Path, datasets: list[str] | tuple[str, ...]) -> list[str]:
    issues: list[str] = []
    for dataset in datasets:
        processed_dir = repo_root / "data" / dataset / "processed"
        for filename in REQUIRED_DATA_FILES:
            path = processed_dir / filename
            if not path.exists():
                issues.append(f"Missing dataset artifact `{path}`.")
    return issues


def check_models(repo_root: Path, strategies: list[str] | tuple[str, ...]) -> list[str]:
    issues: list[str] = []
    required_model_dirs: list[str] = []
    if "lora_t5" in strategies:
        required_model_dirs.append("models/flan-t5-xl")
    if "qlora_llama" in strategies:
        required_model_dirs.append("models/Qwen2.5-7B")

    for model_dir in required_model_dirs:
        required_files = REQUIRED_MODELS[model_dir]
        root = repo_root / model_dir
        if not root.exists():
            issues.append(f"Missing model directory `{root}`.")
            continue
        for filename in required_files:
            path = root / filename
            if not path.exists():
                issues.append(f"Missing model artifact `{path}`.")
        if not any(root.glob("model-*.safetensors")) and not (root / "model.safetensors").exists():
            issues.append(f"Missing model weight shard(s) under `{root}`.")
    return issues


def check_eval_caches() -> list[str]:
    issues: list[str] = []

    try:
        from datasets import load_dataset
    except Exception as exc:  # pragma: no cover - already covered by package checks
        return [f"Unable to import datasets during preflight: {type(exc).__name__}: {exc}"]

    try:
        load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
    except Exception as exc:
        issues.append(
            "WikiText cache is unavailable in offline mode: "
            f"{type(exc).__name__}: {exc}"
        )

    for task in MMLU_TASKS:
        subject = task.removeprefix("mmlu_")
        try:
            load_dataset("cais/mmlu", subject, split="test")
        except Exception as exc:
            issues.append(
                f"MMLU cache for `{subject}` is unavailable in offline mode: "
                f"{type(exc).__name__}: {exc}"
            )

    return issues


def get_suite_root() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    path = repo_root / "results" / "lora_qlora"
    path.mkdir(parents=True, exist_ok=True)
    (path / "structured").mkdir(parents=True, exist_ok=True)
    (path / "weight_analysis").mkdir(parents=True, exist_ok=True)
    return path


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
