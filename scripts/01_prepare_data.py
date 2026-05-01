"""Download and preprocess Amazon Reviews dataset.

Usage:
    python scripts/01_prepare_data.py data=beauty
    python scripts/01_prepare_data.py data=sports
"""

import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.amazon_dataset import AmazonDatasetProcessor
from src.utils.reproducibility import seed_everything
from src.utils.config import load_config, print_config

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(Path(__file__).resolve().parent.parent / "configs", overrides=sys.argv[1:])
    seed_everything(cfg.project.seed)
    print_config(cfg)

    processor = AmazonDatasetProcessor(cfg)

    # Check if already processed
    if (processor.save_dir / "stats.json").exists():
        logger.info(f"Found existing processed data at {processor.save_dir}")
        data = processor.load_processed()
        stats = data["stats"]
    else:
        stats = processor.process()

    # Print stats
    logger.info("=" * 60)
    logger.info(f"Dataset: {cfg.data.name} ({cfg.data.category})")
    logger.info(f"  Users:        {stats['num_users']:,}")
    logger.info(f"  Items:        {stats['num_items']:,}")
    logger.info(f"  Train:        {stats['num_train']:,}")
    logger.info(f"  Val:          {stats['num_val']:,}")
    logger.info(f"  Test:         {stats['num_test']:,}")
    logger.info(f"  Total:        {stats['num_total']:,}")
    logger.info(f"  Avg seq len:  {stats['avg_seq_len']:.1f}")
    logger.info(f"  Sparsity:     {stats['sparsity']:.6f}")
    logger.info("=" * 60)

    # Sanity check against expected values
    expected = cfg.data.expected
    for key, expected_val in [
        ("num_users", expected.num_users),
        ("num_items", expected.num_items),
    ]:
        actual = stats[key]
        pct_diff = abs(actual - expected_val) / expected_val
        if pct_diff > 0.15:
            logger.warning(
                f"{key}: {actual:,} differs from expected {expected_val:,} "
                f"by {pct_diff:.0%} (>15%)"
            )
        else:
            logger.info(f"{key}: {actual:,} (expected ~{expected_val:,}, diff {pct_diff:.0%})")


if __name__ == "__main__":
    main()
