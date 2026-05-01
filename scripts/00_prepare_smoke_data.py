"""Build a tiny processed Amazon subset for fast local smoke tests.

Usage:
    python scripts/00_prepare_smoke_data.py --data-config beauty_smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.amazon_dataset import AmazonDatasetProcessor
from src.rqvae import SIDTokenizer
from src.utils.config import load_config
from src.utils.reproducibility import seed_everything

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    config_dir = Path(__file__).resolve().parent.parent / "configs"
    cfg = load_config(config_dir, overrides=[f"data={args.data_config}"])
    seed_everything(args.seed)

    processor = AmazonDatasetProcessor(cfg)
    processed_dir = processor.save_dir
    sid_tokenizer_path = processed_dir / "sid_tokenizer.pt"

    if (
        not args.force
        and (processed_dir / "stats.json").exists()
        and sid_tokenizer_path.exists()
    ):
        logger.info("Found existing smoke dataset at %s", processed_dir)
        return

    raw_df = processor._download()
    sampled_df, sampled_user_count = sample_users(
        raw_df,
        sample_ratio=args.sample_ratio,
        max_users=args.max_users,
        seed=args.seed,
    )

    remapped_df, user_map, item_map = processor._remap_ids(sampled_df)
    train_df, val_df, test_df = processor._leave_one_out_split(remapped_df)
    user_sequences = processor._build_user_sequences(train_df)
    stats = processor._compute_stats(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        num_users=len(user_map),
        num_items=len(item_map),
        user_sequences=user_sequences,
    )
    processor._save(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        user_sequences=user_sequences,
        user_map=user_map,
        item_map=item_map,
        stats=stats,
    )

    sid_tokenizer = build_sid_tokenizer(
        num_items=len(item_map),
        num_codebooks=args.num_codebooks,
        codebook_size=args.codebook_size,
    )
    sid_tokenizer.save(sid_tokenizer_path)

    manifest = {
        "data_config": args.data_config,
        "sample_ratio": args.sample_ratio,
        "requested_max_users": args.max_users,
        "sampled_users_before_split": sampled_user_count,
        "saved_users": stats["num_users"],
        "saved_items": stats["num_items"],
        "num_codebooks": args.num_codebooks,
        "codebook_size": args.codebook_size,
        "seed": args.seed,
    }
    with open(processed_dir / "smoke_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    logger.info(
        "Prepared smoke dataset %s with users=%d items=%d train=%d val=%d test=%d",
        cfg.data.name,
        stats["num_users"],
        stats["num_items"],
        stats["num_train"],
        stats["num_val"],
        stats["num_test"],
    )
    logger.info("Saved SID tokenizer to %s", sid_tokenizer_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="beauty_smoke")
    parser.add_argument("--sample-ratio", type=float, default=0.001)
    parser.add_argument("--max-users", type=int, default=None)
    parser.add_argument("--num-codebooks", type=int, default=4)
    parser.add_argument("--codebook-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sample_users(
    df,
    sample_ratio: float,
    max_users: int | None,
    seed: int,
):
    unique_users = sorted(df["user_id"].unique().tolist())
    if not unique_users:
        raise ValueError("Dataset contains no users.")

    requested_users = max(1, math.ceil(len(unique_users) * float(sample_ratio)))
    if max_users is not None:
        requested_users = min(requested_users, int(max_users))
    requested_users = min(requested_users, len(unique_users))

    rng = random.Random(seed)
    sampled_users = set(rng.sample(unique_users, requested_users))
    sampled_df = df[df["user_id"].isin(sampled_users)].copy()
    sampled_df.sort_values(["user_id", "timestamp"], inplace=True)
    sampled_df.reset_index(drop=True, inplace=True)

    logger.info(
        "Sampled %d/%d users (ratio=%.6f) -> %d interactions",
        requested_users,
        len(unique_users),
        float(sample_ratio),
        len(sampled_df),
    )
    return sampled_df, requested_users


def build_sid_tokenizer(
    num_items: int,
    num_codebooks: int,
    codebook_size: int,
) -> SIDTokenizer:
    capacity = codebook_size ** num_codebooks
    if num_items > capacity:
        raise ValueError(
            f"Cannot assign unique SID tuples for num_items={num_items} with "
            f"num_codebooks={num_codebooks} and codebook_size={codebook_size}."
        )

    item_codes = torch.zeros((num_items, num_codebooks), dtype=torch.long)
    for item_idx in range(num_items):
        value = item_idx
        digits = [0] * num_codebooks
        for position in range(num_codebooks - 1, -1, -1):
            digits[position] = value % codebook_size
            value //= codebook_size
        item_codes[item_idx] = torch.tensor(digits, dtype=torch.long)

    return SIDTokenizer(
        item_codes=item_codes,
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
    )


if __name__ == "__main__":
    main()
