"""Helpers for deciding when periodic validation should run."""

from __future__ import annotations


def should_run_eval(
    global_step: int,
    total_steps: int,
    eval_every_steps: int,
    eval_first_step: int | None = None,
) -> bool:
    """Return whether validation should run at the current optimizer step."""
    if global_step <= 0:
        return False
    if global_step >= total_steps:
        return True

    if eval_every_steps <= 0:
        raise ValueError("eval_every_steps must be positive.")

    first_step = eval_first_step if eval_first_step is not None else eval_every_steps
    if first_step <= 0:
        raise ValueError("eval_first_step must be positive when provided.")

    if global_step < first_step:
        return False

    return (global_step - first_step) % eval_every_steps == 0
