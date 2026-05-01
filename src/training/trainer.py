"""Unified trainer for Phase 4 SID recommendation experiments."""

from __future__ import annotations

import logging
import math
import os
import platform
import time
from datetime import timedelta
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.distributed as dist
from datasets import load_dataset
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import get_cosine_schedule_with_warmup

try:
    from transformers import Adafactor
except ImportError:  # pragma: no cover - available in the project training env
    Adafactor = None

from src.data.seq_dataset import NextItemTrainDataset, SeqRecDataset
from src.evaluation.rec_metrics import evaluate_strategy
from src.evaluation.sampling import materialize_dataset_sample
from src.training.eval_schedule import should_run_eval
from src.utils.config import count_parameters
from src.utils.logging import log_metrics, log_summary

logger = logging.getLogger(__name__)


@dataclass
class TrainerArtifacts:
    """Summary returned after training one strategy on one dataset."""

    metrics: dict[str, float]
    best_checkpoint: str
    last_checkpoint: str
    train_time_sec: float
    peak_vram_gb: float
    optimizer_steps: int
    epochs_completed: int
    train_samples: int
    val_samples: int
    trainable_params: int
    total_params: int


class StrategyTrainer:
    """Trainer that wraps strategy objects with unified optimization/eval logic."""

    def __init__(
        self,
        cfg: DictConfig,
        strategy: Any,
        dataset_name: str,
        user_sequences: dict[int, list[int]],
        val_items: dict[int, int],
        checkpoint_dir: str | Path,
    ):
        self.cfg = cfg
        self.strategy = strategy
        self.dataset_name = dataset_name
        self.user_sequences = user_sequences
        self.val_items = val_items
        self.checkpoint_dir = Path(checkpoint_dir)
        self.training_cfg = cfg.training

        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.is_distributed = self.world_size > 1
        self.is_main_process = not self.is_distributed or self.local_rank == 0

        self._train_loader: DataLoader | None = None
        self._val_loader: DataLoader | None = None
        self._eval_loader: DataLoader | None = None
        self._train_sampler: DistributedSampler | None = None
        self._language_iterator: Iterator[list[str]] | None = None
        self._wrapped_for_ddp = False

    def fit(self) -> TrainerArtifacts:
        """Train the configured strategy and return metrics/artifact paths."""
        self._maybe_init_distributed()
        self._setup_strategy_model()
        train_loader, val_loader = self._build_dataloaders()
        self._train_loader = train_loader
        self._val_loader = val_loader
        self._eval_loader = self._build_eval_loader(val_loader.dataset)
        self._language_iterator = self._build_language_iterator()

        params = self.strategy.get_trainable_params()
        if not params:
            raise RuntimeError("Strategy exposes no trainable parameters.")

        optimizer = self._build_optimizer(params)

        steps_per_epoch = max(1, math.ceil(len(train_loader) / int(self.training_cfg.grad_accum)))
        max_steps_cfg = self.training_cfg.get("max_steps")
        total_steps = (
            int(max_steps_cfg)
            if max_steps_cfg is not None
            else int(self.training_cfg.epochs) * steps_per_epoch
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(self.training_cfg.warmup_steps),
            num_training_steps=max(1, total_steps),
        )

        device_type = "cuda" if str(self.strategy.device).startswith("cuda") else "cpu"
        use_amp = device_type == "cuda"
        amp_dtype = torch.bfloat16 if bool(self.training_cfg.get("bf16", False)) else torch.float16
        use_scaler = use_amp and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_metric = float("-inf")
        best_metrics: dict[str, float] = {}
        best_step = 0
        stale_evals = 0
        global_step = 0
        optimizer_steps = 0
        total_seen = 0
        train_start = time.perf_counter()
        last_log_time = train_start
        last_log_seen = 0

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt = self.checkpoint_dir / "best"
        last_ckpt = self.checkpoint_dir / "last"

        if device_type == "cuda":
            torch.cuda.reset_peak_memory_stats(device=self._cuda_device_index())

        logger.info(
            "Training %s on %s | train_samples=%d val_samples=%d total_steps=%d",
            self.cfg.strategy.name,
            self.dataset_name,
            len(train_loader.dataset),
            len(val_loader.dataset),
            total_steps,
        )
        optimizer.zero_grad(set_to_none=True)

        stop_training = False
        for epoch in range(int(self.training_cfg.epochs)):
            if self._train_sampler is not None:
                self._train_sampler.set_epoch(epoch)

            for micro_step, batch in enumerate(train_loader, start=1):
                language_batch = self._next_language_batch()

                with torch.amp.autocast(device_type=device_type, enabled=use_amp, dtype=amp_dtype):
                    outputs = self.strategy.train_step(batch, language_batch=language_batch)
                    loss = outputs["loss"] / int(self.training_cfg.grad_accum)

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                total_seen += int(batch["target_id"].shape[0])
                should_step = (
                    micro_step % int(self.training_cfg.grad_accum) == 0
                    or micro_step == len(train_loader)
                )
                if not should_step:
                    continue

                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.strategy.get_trainable_params(),
                    float(self.training_cfg.max_grad_norm),
                )

                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

                optimizer_steps += 1
                global_step += 1

                if global_step % int(self.training_cfg.log_every_steps) == 0:
                    now = time.perf_counter()
                    elapsed = max(now - last_log_time, 1e-6)
                    samples = total_seen - last_log_seen
                    metrics = {
                        "train/loss": float(outputs["loss"].detach().item()),
                        "train/lr": float(scheduler.get_last_lr()[0]),
                        "train/epoch": float(epoch + 1),
                        "train/throughput_examples_per_sec": samples / elapsed,
                    }
                    if "rec_loss" in outputs:
                        metrics["train/rec_loss"] = float(outputs["rec_loss"].detach().item())
                    if "lm_loss" in outputs:
                        metrics["train/lm_loss"] = float(outputs["lm_loss"].detach().item())
                    if device_type == "cuda":
                        metrics["train/gpu_memory_gb"] = self._peak_vram_gb()
                    if self.is_main_process:
                        log_metrics(metrics, step=global_step)
                    last_log_time = now
                    last_log_seen = total_seen

                if should_run_eval(
                    global_step=global_step,
                    total_steps=total_steps,
                    eval_every_steps=int(self.training_cfg.eval_every_steps),
                    eval_first_step=self.training_cfg.get("eval_first_step"),
                ):
                    val_metrics = self.evaluate()
                    if self.is_main_process:
                        log_metrics(
                            {f"val/{key}": value for key, value in val_metrics.items()},
                            step=global_step,
                        )

                    monitored = float(val_metrics.get("ndcg_10", 0.0))
                    if monitored > best_metric:
                        best_metric = monitored
                        best_metrics = dict(val_metrics)
                        best_step = global_step
                        stale_evals = 0
                        if self.is_main_process:
                            self._save_checkpoint(best_ckpt)
                    else:
                        patience = int(self.training_cfg.early_stopping.patience)
                        min_steps = int(self.training_cfg.early_stopping.get("min_steps", 0) or 0)
                        if global_step < min_steps:
                            logger.info(
                                "Skipping early-stopping patience count for %s on %s at step %d "
                                "because min_steps=%d",
                                self.cfg.strategy.name,
                                self.dataset_name,
                                global_step,
                                min_steps,
                            )
                        else:
                            stale_evals += 1
                            logger.info(
                                "No validation improvement for %s on %s at step %d "
                                "(best_step=%d stale_evals=%d/%d)",
                                self.cfg.strategy.name,
                                self.dataset_name,
                                global_step,
                                best_step,
                                stale_evals,
                                patience,
                            )
                        if (
                            bool(self.training_cfg.early_stopping.enabled)
                            and global_step >= min_steps
                            and stale_evals >= patience
                        ):
                            logger.info(
                                "Early stopping triggered for %s on %s at step %d",
                                self.cfg.strategy.name,
                                self.dataset_name,
                                global_step,
                            )
                            stop_training = True
                            break

                if global_step >= total_steps:
                    stop_training = True
                    break

            if stop_training:
                break

        if self.is_main_process:
            self._save_checkpoint(last_ckpt)

        if self.is_distributed:
            dist.barrier()

        final_metrics = best_metrics or self.evaluate()
        train_time_sec = time.perf_counter() - train_start
        peak_vram_gb = self._peak_vram_gb()
        param_stats = count_parameters(self._unwrap_model())

        summary = {
            "best_step": float(best_step),
            "train_time_sec": float(train_time_sec),
            "peak_vram_gb": float(peak_vram_gb),
            **{f"best/{k}": v for k, v in final_metrics.items()},
        }
        if self.is_main_process:
            log_summary(summary)

        return TrainerArtifacts(
            metrics=final_metrics,
            best_checkpoint=str(best_ckpt),
            last_checkpoint=str(last_ckpt),
            train_time_sec=float(train_time_sec),
            peak_vram_gb=float(peak_vram_gb),
            optimizer_steps=optimizer_steps,
            epochs_completed=epoch + 1,
            train_samples=len(train_loader.dataset),
            val_samples=len(val_loader.dataset),
            trainable_params=int(param_stats["trainable_params"]),
            total_params=int(param_stats["total_params"]),
        )

    def evaluate(self) -> dict[str, float]:
        """Run validation recommendation metrics."""
        if self._val_loader is None or self._eval_loader is None:
            raise RuntimeError("Validation loader has not been created.")

        if self.is_distributed:
            dist.barrier()

        metrics: dict[str, float]
        if self.is_main_process:
            wrapped_model = self.strategy.model
            unwrapped_model = self._unwrap_model()
            was_training = unwrapped_model.training
            if isinstance(wrapped_model, DistributedDataParallel):
                self.strategy.model = wrapped_model.module
            unwrapped_model.eval()
            try:
                metrics = evaluate_strategy(
                    self.strategy,
                    self._eval_loader,
                    ks=(5, 10),
                    beam_size=int(self.cfg.generation.beam_size),
                )
            finally:
                if was_training:
                    unwrapped_model.train()
                if isinstance(wrapped_model, DistributedDataParallel):
                    self.strategy.model = wrapped_model
        else:
            metrics = {}

        if self.is_distributed:
            payload = [metrics]
            dist.broadcast_object_list(payload, src=0)
            metrics = payload[0]
        return metrics

    def _setup_strategy_model(self) -> None:
        if self.strategy.model is None:
            self.strategy.setup_model()

        if self.is_distributed and not self._wrapped_for_ddp:
            model = self.strategy.model
            if model is None:
                raise RuntimeError("Strategy model failed to initialize.")
            self.strategy.model = DistributedDataParallel(
                model,
                device_ids=[self.local_rank] if str(self.strategy.device).startswith("cuda") else None,
                output_device=self.local_rank if str(self.strategy.device).startswith("cuda") else None,
                find_unused_parameters=False,
            )
            self._wrapped_for_ddp = True

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        max_history_len = int(self.cfg.data.max_history_len)
        sid_converter = self.strategy.sid_tokenizer

        train_dataset = NextItemTrainDataset(
            self.user_sequences,
            max_history_len=max_history_len,
            sid_converter=sid_converter,
        )
        val_dataset = SeqRecDataset(
            self.user_sequences,
            self.val_items,
            max_history_len=max_history_len,
            sid_converter=sid_converter,
        )
        train_dataset = self._maybe_sample_dataset(
            dataset=train_dataset,
            label="train",
            requested_cap=self.training_cfg.get("train_max_examples"),
            sample_ratio=self.training_cfg.get("train_sample_ratio"),
        )

        num_workers = 0 if platform.system() == "Windows" else 4
        train_sampler = None
        if self.is_distributed:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=self.world_size,
                rank=self.local_rank,
                shuffle=True,
            )
        self._train_sampler = train_sampler

        train_loader = DataLoader(
            train_dataset,
            batch_size=int(self.training_cfg.batch_size),
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=str(self.strategy.device).startswith("cuda"),
            collate_fn=NextItemTrainDataset.collate_fn,
            persistent_workers=num_workers > 0,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=str(self.strategy.device).startswith("cuda"),
            collate_fn=SeqRecDataset.collate_fn,
        )
        return train_loader, val_loader

    def _build_eval_loader(self, dataset) -> DataLoader:
        eval_dataset = self._maybe_sample_dataset(
            dataset=dataset,
            label="val",
            requested_cap=self.training_cfg.get("eval_max_examples"),
            sample_ratio=self.training_cfg.get("eval_sample_ratio"),
        )
        return DataLoader(
            eval_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=str(self.strategy.device).startswith("cuda"),
            collate_fn=SeqRecDataset.collate_fn,
        )

    def _maybe_sample_dataset(
        self,
        dataset,
        label: str,
        requested_cap: int | None,
        sample_ratio: float | None,
    ):
        sampled_dataset, effective_cap = materialize_dataset_sample(
            dataset=dataset,
            requested_cap=requested_cap,
            sample_ratio=sample_ratio,
            seed=int(self.cfg.project.seed),
        )
        if effective_cap is None:
            return dataset

        logger.info(
            "Sampling %s dataset for %s on %s: %d -> %d examples",
            label,
            self.cfg.strategy.name,
            self.dataset_name,
            len(dataset),
            effective_cap,
        )
        return sampled_dataset

    def _build_language_iterator(self) -> Iterator[list[str]] | None:
        if not self.cfg.strategy.get("text_mixing", {}).get("enabled", False):
            return None

        try:
            dataset = load_dataset(
                path=str(self.cfg.strategy.text_mixing.dataset),
                name=self.cfg.strategy.text_mixing.get("subset"),
                split="train",
                streaming=True,
            )
        except Exception as exc:  # pragma: no cover - depends on network availability
            logger.warning("Failed to create text-mixing dataset: %s", exc)
            return None

        batch_size = int(self.training_cfg.batch_size)

        def _iterator() -> Iterator[list[str]]:
            while True:
                batch: list[str] = []
                for row in dataset:
                    text = row.get("text")
                    if isinstance(text, str) and text.strip():
                        batch.append(text.strip())
                    if len(batch) >= batch_size:
                        yield batch
                        batch = []

        return _iterator()

    def _next_language_batch(self) -> list[str] | None:
        if self._language_iterator is None:
            return None
        return next(self._language_iterator)

    def _maybe_init_distributed(self) -> None:
        if not self.is_distributed or dist.is_initialized():
            return

        backend = "nccl" if torch.cuda.is_available() else "gloo"
        timeout = self._distributed_timeout()
        logger.info(
            "Initializing distributed process group | backend=%s world_size=%d local_rank=%d timeout=%s",
            backend,
            self.world_size,
            self.local_rank,
            timeout,
        )
        dist.init_process_group(backend=backend, timeout=timeout)
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)

    def _distributed_timeout(self) -> timedelta:
        env_override = os.environ.get("SID_DDP_TIMEOUT_MINUTES")
        if env_override is not None:
            try:
                minutes = int(env_override)
                if minutes > 0:
                    return timedelta(minutes=minutes)
            except ValueError:
                logger.warning(
                    "Ignoring invalid SID_DDP_TIMEOUT_MINUTES=%r; expected a positive integer.",
                    env_override,
                )

        configured = self.training_cfg.get("distributed_timeout_minutes")
        if configured is not None:
            try:
                minutes = int(configured)
                if minutes > 0:
                    return timedelta(minutes=minutes)
            except (TypeError, ValueError):
                logger.warning(
                    "Ignoring invalid training.distributed_timeout_minutes=%r; expected a positive integer.",
                    configured,
                )

        # Cross-attention validation can take well over 10 minutes on Beauty/Sports,
        # so PyTorch's default NCCL timeout is too short for rank0-only eval.
        return timedelta(minutes=180)

    def _build_optimizer(self, params: Sequence[torch.nn.Parameter]) -> torch.optim.Optimizer:
        optimizer_name = str(self.training_cfg.get("optimizer", "adamw")).lower()
        lr = float(self.training_cfg.lr)
        weight_decay = float(self.training_cfg.weight_decay)

        if optimizer_name == "adamw":
            return torch.optim.AdamW(
                params,
                lr=lr,
                weight_decay=weight_decay,
            )

        if optimizer_name == "adafactor":
            if Adafactor is None:
                raise ImportError(
                    "transformers.Adafactor is unavailable; install transformers in the training env."
                )
            # Full T5 fine-tuning on Grace runs out of memory with AdamW because
            # the optimizer state mirrors every parameter tensor. Adafactor keeps
            # factored state for matrix weights and is much lighter on GPU memory.
            return Adafactor(
                params,
                lr=lr,
                weight_decay=weight_decay,
                scale_parameter=False,
                relative_step=False,
                warmup_init=False,
            )

        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    def _save_checkpoint(self, path: Path) -> None:
        model = self.strategy.model
        if model is None:
            raise RuntimeError("Strategy model has not been initialized.")

        if isinstance(model, DistributedDataParallel):
            self.strategy.model = model.module
            try:
                self.strategy.save_checkpoint(path)
            finally:
                self.strategy.model = model
        else:
            self.strategy.save_checkpoint(path)

    def _unwrap_model(self) -> torch.nn.Module:
        model = self.strategy.model
        if model is None:
            raise RuntimeError("Strategy model has not been initialized.")
        if isinstance(model, DistributedDataParallel):
            return model.module
        return model

    def _cuda_device_index(self) -> int | None:
        if not str(self.strategy.device).startswith("cuda"):
            return None
        if ":" in str(self.strategy.device):
            return int(str(self.strategy.device).split(":", 1)[1])
        return torch.cuda.current_device()

    def _peak_vram_gb(self) -> float:
        device_index = self._cuda_device_index()
        if device_index is None or not torch.cuda.is_available():
            return 0.0
        return float(torch.cuda.max_memory_allocated(device=device_index) / 1e9)
