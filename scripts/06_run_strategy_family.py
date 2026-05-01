"""Run a family of strategy train/eval tasks sequentially.

This is used by Grace SLURM jobs that group multiple strategy variants into a
single submission. Each variant runs training first and, if that succeeds,
language-retention evaluation immediately afterward. Failures are recorded and
the runner continues with the remaining variants so one bad run does not block
the rest of the family.
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import get_results_dir

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StrategyVariant:
    """One train+eval strategy variant inside a grouped family job."""

    name: str
    overrides: tuple[str, ...]
    distributed_gpus: int = 0


FAMILY_VARIANTS: dict[str, tuple[StrategyVariant, ...]] = {
    "lora_qlora": (
        StrategyVariant("lora_t5_r16", ("strategy=lora_t5", "strategy.lora.rank=16")),
        StrategyVariant("lora_t5_r64", ("strategy=lora_t5", "strategy.lora.rank=64")),
        StrategyVariant("lora_t5_r128", ("strategy=lora_t5", "strategy.lora.rank=128")),
        StrategyVariant("qlora_llama_r16", ("strategy=qlora_llama", "strategy.lora.rank=16")),
        StrategyVariant("qlora_llama_r64", ("strategy=qlora_llama", "strategy.lora.rank=64")),
        StrategyVariant("qlora_llama_r128", ("strategy=qlora_llama", "strategy.lora.rank=128")),
    ),
    "cross_attn": (
        StrategyVariant("cross_attn_t5", ("strategy=cross_attn_t5",)),
        StrategyVariant("cross_attn_llama", ("strategy=cross_attn_llama",)),
    ),
    "vocab_ext": (
        StrategyVariant("vocab_ext_t5", ("strategy=vocab_ext_t5",)),
        StrategyVariant("vocab_ext_llama", ("strategy=vocab_ext_llama",)),
    ),
    "full_ft": (
        StrategyVariant("full_ft_t5", ("strategy=full_ft_t5",), distributed_gpus=2),
    ),
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    family_runs = FAMILY_VARIANTS[args.family]

    summary_dir = get_results_dir() / "family_runs"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_path) if args.summary_path else summary_dir / f"{args.family}.json"

    logger.info(
        "Running strategy family %s with %d variants (eval_only=%s dry_run=%s)",
        args.family,
        len(family_runs),
        args.eval_only,
        args.dry_run,
    )

    summary_payload = {
        "family": args.family,
        "eval_only": args.eval_only,
        "dry_run": args.dry_run,
        "python": args.python,
        "config_overrides": list(args.overrides),
        "started_at": _utcnow(),
        "runs": [],
    }

    failures = 0
    for variant in family_runs:
        run_summary = run_variant(variant, args)
        summary_payload["runs"].append(run_summary)
        if run_summary["status"] != "completed":
            failures += 1
        _write_json(summary_path, summary_payload)

    summary_payload["finished_at"] = _utcnow()
    summary_payload["num_failures"] = failures
    summary_payload["status"] = "completed" if failures == 0 else "failed"
    _write_json(summary_path, summary_payload)

    _log_summary(summary_payload, summary_path)
    if failures > 0 and not args.dry_run:
        raise SystemExit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=sorted(FAMILY_VARIANTS), required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--perplexity-max-samples", type=int, default=None)
    parser.add_argument("--perplexity-batch-size", type=int, default=None)
    parser.add_argument("--mmlu-limit", type=float, default=None)
    parser.add_argument("--mmlu-batch-size", default=None)
    parser.add_argument("--mmlu-fewshot", type=int, default=None)
    parser.add_argument("--max-singular-values", type=int, default=None)
    parser.add_argument("--keep-quantization", action="store_true")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional config overrides forwarded to both train and eval, e.g. data=beauty.",
    )
    return parser.parse_args()


def run_variant(variant: StrategyVariant, args: argparse.Namespace) -> dict:
    run_summary = {
        "name": variant.name,
        "variant": asdict(variant),
        "train_command": None,
        "train_return_code": None,
        "train_duration_sec": None,
        "eval_command": None,
        "eval_return_code": None,
        "eval_duration_sec": None,
        "status": "pending",
    }

    if not args.eval_only:
        train_cmd = build_train_command(variant, args)
        run_summary["train_command"] = shlex.join(train_cmd)
        train_result = execute_command(f"{variant.name}:train", train_cmd, dry_run=args.dry_run)
        run_summary["train_return_code"] = train_result.return_code
        run_summary["train_duration_sec"] = train_result.duration_sec
        if train_result.return_code != 0:
            run_summary["status"] = "train_failed"
            return run_summary

    eval_cmd = build_eval_command(variant, args)
    run_summary["eval_command"] = shlex.join(eval_cmd)
    eval_result = execute_command(f"{variant.name}:eval", eval_cmd, dry_run=args.dry_run)
    run_summary["eval_return_code"] = eval_result.return_code
    run_summary["eval_duration_sec"] = eval_result.duration_sec
    run_summary["status"] = "completed" if eval_result.return_code == 0 else "eval_failed"
    return run_summary


@dataclass(frozen=True)
class CommandResult:
    return_code: int
    duration_sec: float


def build_train_command(variant: StrategyVariant, args: argparse.Namespace) -> list[str]:
    command = [args.python]
    if variant.distributed_gpus > 1:
        command.extend(
            [
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={variant.distributed_gpus}",
            ]
        )
    command.append("scripts/04_run_strategy.py")
    command.extend(variant.overrides)
    if _uses_half_sized_cross_attn_evals(variant):
        command.append("training.eval_first_step=50")
        command.append("training.eval_sample_ratio=0.5")
    command.extend(args.overrides)
    return command


def build_eval_command(variant: StrategyVariant, args: argparse.Namespace) -> list[str]:
    command = [args.python, "scripts/05_eval_language.py", *variant.overrides, *args.overrides]
    if _uses_half_sized_cross_attn_evals(variant):
        command.extend(["--sample-ratio", "0.5"])
    if args.perplexity_max_samples is not None:
        command.extend(["--perplexity-max-samples", str(args.perplexity_max_samples)])
    if args.perplexity_batch_size is not None:
        command.extend(["--perplexity-batch-size", str(args.perplexity_batch_size)])
    if args.mmlu_limit is not None:
        command.extend(["--mmlu-limit", str(args.mmlu_limit)])
    if args.mmlu_batch_size is not None:
        command.extend(["--mmlu-batch-size", str(args.mmlu_batch_size)])
    if args.mmlu_fewshot is not None:
        command.extend(["--mmlu-fewshot", str(args.mmlu_fewshot)])
    if args.max_singular_values is not None:
        command.extend(["--max-singular-values", str(args.max_singular_values)])
    if args.keep_quantization:
        command.append("--keep-quantization")
    return command


def _uses_half_sized_cross_attn_evals(variant: StrategyVariant) -> bool:
    return variant.name.startswith("cross_attn")


def execute_command(label: str, command: list[str], dry_run: bool) -> CommandResult:
    logger.info("%s -> %s", label, shlex.join(command))
    if dry_run:
        return CommandResult(return_code=0, duration_sec=0.0)

    started = time.perf_counter()
    try:
        completed = subprocess.run(command, check=False)
    except OSError as exc:
        duration_sec = time.perf_counter() - started
        logger.error("%s failed to launch after %.1fs: %s", label, duration_sec, exc)
        return CommandResult(return_code=127, duration_sec=duration_sec)
    duration_sec = time.perf_counter() - started
    if completed.returncode == 0:
        logger.info("%s completed in %.1fs", label, duration_sec)
    else:
        logger.error("%s failed with rc=%s after %.1fs", label, completed.returncode, duration_sec)
    return CommandResult(return_code=completed.returncode, duration_sec=duration_sec)


def _log_summary(summary_payload: dict, summary_path: Path) -> None:
    logger.info(
        "Strategy family %s finished with status=%s failures=%s summary=%s",
        summary_payload["family"],
        summary_payload["status"],
        summary_payload["num_failures"],
        summary_path,
    )
    for run in summary_payload["runs"]:
        logger.info(
            "  %-18s status=%-12s train_rc=%s eval_rc=%s",
            run["name"],
            run["status"],
            run["train_return_code"],
            run["eval_return_code"],
        )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
