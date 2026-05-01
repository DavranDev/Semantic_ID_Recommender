"""Inspect cross-attention SID predictions on a small evaluation slice.

This script is meant to answer questions like:
  - Is the model always predicting the same SID?
  - Are predictions valid SID sequences but mapped to the wrong items?
  - How different is the current evaluator from a beam-aware item ranking?

Example:
    python scripts/debug_cross_attn_samples.py --dataset beauty --num-samples 8

Typical cluster usage:
    python scripts/debug_cross_attn_samples.py \
        --dataset beauty \
        --results-json results/cross_attn_t5.json \
        --num-samples 8
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data.amazon_dataset import AmazonDatasetProcessor
from src.data.seq_dataset import SeqRecDataset
from src.evaluation.rec_metrics import compute_rec_metrics
from src.rqvae import SIDTokenizer
from src.strategies import build_strategy
from src.utils.config import get_device, load_config
from src.utils.reproducibility import seed_everything


@dataclass
class BeamCandidate:
    score: float
    token_ids: list[int]
    sid_tokens: list[str]
    item_ids: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="beauty")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--random-sample", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beam-size", type=int, default=20)
    parser.add_argument("--show-beams", type=int, default=5)
    parser.add_argument("--topk-items", type=int, default=10)
    parser.add_argument(
        "--results-json",
        default=None,
        help="Optional structured result JSON used to resolve best_checkpoint.",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Explicit checkpoint directory. Overrides --results-json.",
    )
    parser.add_argument(
        "--sid-tokenizer-path",
        default=None,
        help="Explicit sid_tokenizer.pt path. Defaults to data/<dataset>/processed/sid_tokenizer.pt.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override device, e.g. cpu or cuda.",
    )
    parser.add_argument(
        "--no-constrained",
        action="store_true",
        help="Disable constrained SID decoding for debugging.",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="Evaluate the checkpoint on the full validation/test split instead of printing samples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_config(
        REPO_ROOT / "configs",
        overrides=[f"data={args.dataset}", "strategy=cross_attn_t5"],
    )
    seed_everything(cfg.project.seed)

    sid_tokenizer_path = _resolve_sid_tokenizer_path(args.dataset, args.sid_tokenizer_path)
    checkpoint_path = _resolve_checkpoint_path(args.dataset, args.checkpoint_path, args.results_json)
    device = args.device or get_device()

    if not sid_tokenizer_path.exists():
        raise FileNotFoundError(
            "Missing SID tokenizer at "
            f"{sid_tokenizer_path}. Sync data/{args.dataset}/processed/sid_tokenizer.pt "
            "from HPRC or rerun scripts/03_train_rqvae.py."
        )
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "Missing checkpoint at "
            f"{checkpoint_path}. If you are running locally, sync the best checkpoint "
            "from HPRC or pass a local path with --checkpoint-path."
        )

    sid_tokenizer = SIDTokenizer.load(sid_tokenizer_path)
    dataset, reverse_item_map = _load_eval_dataset(cfg, sid_tokenizer, args.split)

    strategy = build_strategy(cfg, sid_tokenizer, device=device, auto_setup=False)
    strategy.load_checkpoint(checkpoint_path)
    _set_strategy_eval_mode(strategy)

    constrained = not args.no_constrained

    print(
        f"Inspecting cross_attn_t5 on dataset={args.dataset} split={args.split} "
        f"device={device} checkpoint={checkpoint_path}",
        flush=True,
    )
    print(f"Using SID tokenizer: {sid_tokenizer_path}", flush=True)
    print("", flush=True)

    if args.full_eval:
        try:
            _run_full_eval(
                strategy=strategy,
                dataset=dataset,
                beam_size=args.beam_size,
                constrained=constrained,
            )
        finally:
            del strategy
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return

    sample_indices = _select_indices(
        dataset_size=len(dataset),
        start_index=args.start_index,
        num_samples=args.num_samples,
        random_sample=args.random_sample,
        seed=args.seed,
    )

    top1_sid_counter: Counter[str] = Counter()
    current_eval_hits = 0
    beam_item_hits = 0
    current_lengths: list[int] = []
    beam_lengths: list[int] = []

    try:
        for sample_idx in sample_indices:
            sample = dataset[sample_idx]
            history_ids = sample["history_ids"]
            history_sids = sample["history_sids"]
            target_id = int(sample["target_id"])
            target_sid = sample["target_sid"]

            current_predictions = strategy.generate(
                history_sids,
                beam_size=args.beam_size,
                constrained=constrained,
            )
            beam_candidates = _collect_beam_candidates(
                strategy=strategy,
                history_sids=history_sids,
                beam_size=args.beam_size,
                constrained=constrained,
            )
            beam_ranked_items = _flatten_ranked_item_ids(beam_candidates)

            current_lengths.append(len(current_predictions))
            beam_lengths.append(len(beam_ranked_items))
            current_eval_hit = target_id in current_predictions[: args.topk_items]
            beam_item_hit = target_id in beam_ranked_items[: args.topk_items]
            current_eval_hits += int(current_eval_hit)
            beam_item_hits += int(beam_item_hit)

            if beam_candidates:
                top1_sid_counter[" ".join(beam_candidates[0].sid_tokens)] += 1

            print(f"Sample {sample_idx}", flush=True)
            print(f"  history_ids: {history_ids}", flush=True)
            print(f"  history_asins: {_map_item_ids(history_ids, reverse_item_map)}", flush=True)
            print(f"  target_id: {target_id}", flush=True)
            print(f"  target_asin: {_map_item_ids([target_id], reverse_item_map)[0]}", flush=True)
            print(f"  target_sid: {target_sid}", flush=True)
            print(
                "  current_eval_predictions: "
                f"{_format_item_ids(current_predictions, reverse_item_map)}",
                flush=True,
            )
            print(
                f"  current_eval_hit@{args.topk_items}: {current_eval_hit}",
                flush=True,
            )
            print(
                "  beam_ranked_items: "
                f"{_format_item_ids(beam_ranked_items[: args.topk_items], reverse_item_map)}",
                flush=True,
            )
            print(f"  beam_item_hit@{args.topk_items}: {beam_item_hit}", flush=True)
            print("  top_beam_candidates:", flush=True)
            for rank, candidate in enumerate(beam_candidates[: args.show_beams], start=1):
                print(
                    f"    {rank}. score={candidate.score:.4f} "
                    f"sid={' '.join(candidate.sid_tokens)} "
                    f"items={_format_item_ids(candidate.item_ids[:5], reverse_item_map)} "
                    f"count={len(candidate.item_ids)} "
                    f"contains_target={target_id in candidate.item_ids}",
                    flush=True,
                )
            print("", flush=True)
    finally:
        del strategy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("Summary", flush=True)
    print(
        f"  sampled_examples: {len(sample_indices)}",
        flush=True,
    )
    print(
        f"  current_eval_hit@{args.topk_items}: "
        f"{current_eval_hits}/{len(sample_indices)}",
        flush=True,
    )
    print(
        f"  beam_ranked_hit@{args.topk_items}: "
        f"{beam_item_hits}/{len(sample_indices)}",
        flush=True,
    )
    print(
        "  avg_current_eval_candidate_count: "
        f"{_safe_mean(current_lengths):.2f}",
        flush=True,
    )
    print(
        "  avg_beam_ranked_item_count: "
        f"{_safe_mean(beam_lengths):.2f}",
        flush=True,
    )
    print("  most_common_top1_sids:", flush=True)
    for sid_text, count in top1_sid_counter.most_common(min(5, len(top1_sid_counter))):
        print(f"    {count}x {sid_text}", flush=True)


def _resolve_sid_tokenizer_path(dataset_name: str, explicit_path: str | None) -> Path:
    if explicit_path is not None:
        return Path(explicit_path)
    return REPO_ROOT / "data" / dataset_name / "processed" / "sid_tokenizer.pt"


def _resolve_checkpoint_path(
    dataset_name: str,
    explicit_checkpoint: str | None,
    results_json: str | None,
) -> Path:
    if explicit_checkpoint is not None:
        return Path(explicit_checkpoint)

    results_path = _resolve_results_json_path(results_json)
    if not results_path.exists():
        raise FileNotFoundError(
            "Could not resolve a result JSON. Pass --results-json or --checkpoint-path. "
            f"Tried {results_path}."
        )

    with open(results_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    checkpoint_str = payload.get("datasets", {}).get(dataset_name, {}).get("best_checkpoint")
    if not checkpoint_str:
        raise KeyError(
            f"No best_checkpoint found for dataset={dataset_name} in {results_path}."
        )
    return Path(checkpoint_str)


def _resolve_results_json_path(explicit_path: str | None) -> Path:
    if explicit_path is not None:
        return Path(explicit_path)

    candidates = [
        REPO_ROOT / "results_from_hprc" / "results" / "cross_attn_t5.json",
        REPO_ROOT / "results" / "cross_attn_t5.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _load_eval_dataset(
    cfg,
    sid_tokenizer: SIDTokenizer,
    split: str,
) -> tuple[SeqRecDataset, dict[int, str]]:
    processor = AmazonDatasetProcessor(cfg)
    processed = processor.load_processed()
    targets = processed["val_items"] if split == "val" else processed["test_items"]
    dataset = SeqRecDataset(
        processed["user_sequences"],
        targets,
        max_history_len=int(cfg.data.max_history_len),
        sid_converter=sid_tokenizer,
    )

    mappings_path = REPO_ROOT / "data" / cfg.data.name / "processed" / "mappings.json"
    reverse_item_map: dict[int, str] = {}
    if mappings_path.exists():
        with open(mappings_path, "r", encoding="utf-8") as handle:
            mappings = json.load(handle)
        reverse_item_map = {
            int(item_id): str(raw_item)
            for raw_item, item_id in mappings.get("item_map", {}).items()
        }

    return dataset, reverse_item_map


def _select_indices(
    dataset_size: int,
    start_index: int,
    num_samples: int,
    random_sample: bool,
    seed: int,
) -> list[int]:
    if dataset_size <= 0:
        return []

    if random_sample:
        rng = random.Random(seed)
        population = list(range(dataset_size))
        sample_size = min(num_samples, dataset_size)
        return sorted(rng.sample(population, k=sample_size))

    stop_index = min(start_index + num_samples, dataset_size)
    return list(range(start_index, stop_index))


def _run_full_eval(
    strategy,
    dataset: SeqRecDataset,
    beam_size: int,
    constrained: bool,
) -> None:
    ranked_predictions: list[list[int]] = []
    targets: list[int] = []
    nonempty_predictions = 0

    for idx in range(len(dataset)):
        sample = dataset[idx]
        predictions = strategy.generate(
            sample["history_sids"],
            beam_size=beam_size,
            constrained=constrained,
        )
        ranked_predictions.append(list(predictions))
        targets.append(int(sample["target_id"]))
        nonempty_predictions += int(bool(predictions))

        if (idx + 1) % 1000 == 0 or idx + 1 == len(dataset):
            print(
                f"Processed {idx + 1}/{len(dataset)} examples "
                f"(nonempty={nonempty_predictions})",
                flush=True,
            )

    metrics = compute_rec_metrics(ranked_predictions, targets, ks=(5, 10))
    print("Full Eval Summary", flush=True)
    print(f"  split_size: {len(dataset)}", flush=True)
    print(f"  constrained: {constrained}", flush=True)
    print(
        f"  nonempty_predictions: {nonempty_predictions}/{len(dataset)}",
        flush=True,
    )
    rate = (nonempty_predictions / len(dataset)) if len(dataset) > 0 else 0.0
    print(f"  nonempty_prediction_rate: {rate:.6f}", flush=True)
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value:.6f}", flush=True)


@torch.no_grad()
def _collect_beam_candidates(
    strategy,
    history_sids: Sequence[str],
    beam_size: int,
    constrained: bool,
) -> list[BeamCandidate]:
    if strategy.model is None or strategy.tokenizer is None:
        raise RuntimeError("Strategy must be loaded before collecting beam candidates.")

    prompt = strategy._build_prompt(history_sids)
    prompt_inputs = strategy.tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=strategy.backbone_cfg.max_seq_len,
        add_special_tokens=strategy.model_family == "seq2seq",
    )
    input_ids = prompt_inputs["input_ids"].to(strategy.device)
    attention_mask = prompt_inputs["attention_mask"].to(strategy.device)
    history_sid_ids = strategy._prepare_history_sid_ids([history_sids])
    text_memory = strategy._compute_text_memory(input_ids, attention_mask)

    model = strategy.model
    memory, memory_pad_mask = model._prepare_memory(
        text_memory,
        attention_mask,
        history_sid_ids,
    )
    memory = memory.expand(beam_size, -1, -1)
    memory_pad_mask = memory_pad_mask.expand(beam_size, -1)

    beam_scores = torch.zeros(beam_size, device=memory.device)
    beam_seqs = torch.empty(beam_size, 0, dtype=torch.long, device=memory.device)
    active = 1
    valid_prefix_trie = strategy.valid_sid_prefix_trie if constrained else None

    for _ in range(strategy.num_codebooks):
        logits = model._decode(
            memory[:active],
            memory_pad_mask[:active],
            beam_seqs[:active],
        )
        next_log_probs = torch.log_softmax(logits[:, -1, :], dim=-1)

        candidates: list[tuple[float, int, int]] = []
        for parent_idx in range(active):
            prefix = beam_seqs[parent_idx].tolist()
            if valid_prefix_trie is None:
                allowed_tokens = range(model.sid_vocab_size)
            else:
                allowed_tokens = valid_prefix_trie.allowed_tokens(prefix)

            for token_id in allowed_tokens:
                score = beam_scores[parent_idx] + next_log_probs[parent_idx, token_id]
                candidates.append((float(score.item()), parent_idx, int(token_id)))

        if not candidates:
            break

        candidates.sort(key=lambda item: item[0], reverse=True)
        top_candidates = candidates[:beam_size]
        parent = torch.tensor(
            [candidate[1] for candidate in top_candidates],
            dtype=torch.long,
            device=memory.device,
        )
        tokens = torch.tensor(
            [candidate[2] for candidate in top_candidates],
            dtype=torch.long,
            device=memory.device,
        )
        beam_scores = torch.tensor(
            [candidate[0] for candidate in top_candidates],
            dtype=torch.float32,
            device=memory.device,
        )
        beam_seqs = torch.cat([beam_seqs[parent], tokens.unsqueeze(1)], dim=1)
        active = len(top_candidates)

    results: list[BeamCandidate] = []
    for score, token_ids in zip(beam_scores[:active].tolist(), beam_seqs[:active].tolist()):
        sid_tokens = [strategy.atomic_sid_tokens[index] for index in token_ids]
        item_ids = strategy._decode_item_ids(sid_tokens)
        results.append(
            BeamCandidate(
                score=float(score),
                token_ids=[int(token_id) for token_id in token_ids],
                sid_tokens=sid_tokens,
                item_ids=item_ids,
            )
        )
    return results


def _flatten_ranked_item_ids(candidates: Sequence[BeamCandidate]) -> list[int]:
    ranked_items: list[int] = []
    seen: set[int] = set()
    for candidate in candidates:
        for item_id in candidate.item_ids:
            if item_id in seen:
                continue
            ranked_items.append(int(item_id))
            seen.add(int(item_id))
    return ranked_items


def _map_item_ids(item_ids: Sequence[int], reverse_item_map: dict[int, str]) -> list[str]:
    return [reverse_item_map.get(int(item_id), f"<missing:{int(item_id)}>") for item_id in item_ids]


def _format_item_ids(item_ids: Sequence[int], reverse_item_map: dict[int, str]) -> str:
    if not item_ids:
        return "[]"
    parts = []
    for item_id in item_ids:
        raw_item = reverse_item_map.get(int(item_id), f"<missing:{int(item_id)}>")
        parts.append(f"{int(item_id)}:{raw_item}")
    return "[" + ", ".join(parts) + "]"


def _safe_mean(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _set_strategy_eval_mode(strategy) -> None:
    """Keep debugging deterministic by disabling dropout after checkpoint load."""
    if getattr(strategy, "model", None) is not None:
        strategy.model.eval()
    if getattr(strategy, "backbone_model", None) is not None:
        strategy.backbone_model.eval()


if __name__ == "__main__":
    main()
