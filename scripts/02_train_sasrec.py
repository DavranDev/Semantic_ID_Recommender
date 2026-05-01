"""Train SASRec on processed data and extract item embeddings.

Usage:
    python scripts/02_train_sasrec.py data=beauty
    python scripts/02_train_sasrec.py data=sports

Outputs:
    data/{name}/processed/sasrec_model.pt      — model checkpoint
    data/{name}/processed/item_embeddings.pt   — Tensor[num_items, 768]
"""

import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.amazon_dataset import AmazonDatasetProcessor
from src.data.sasrec import SASRec, SASRecValDataset, compute_recall_at_k, train_sasrec
from src.utils.reproducibility import seed_everything
from src.utils.config import load_config, print_config, get_device, count_parameters
from src.utils.logging import finish_run_logging, init_run_logging, log_summary

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(Path(__file__).resolve().parent.parent / "configs", overrides=sys.argv[1:])
    seed_everything(cfg.project.seed)
    print_config(cfg)

    device = get_device()
    logger.info(f"Using device: {device}")

    # Load processed data
    processor = AmazonDatasetProcessor(cfg)
    data = processor.load_processed()

    user_sequences = data["user_sequences"]
    val_items = data["val_items"]
    num_items = data["stats"]["num_items"]

    logger.info(f"Loaded {len(user_sequences)} user sequences, {num_items} items")

    init_run_logging(cfg)

    # Train SASRec
    model, item_embeddings = train_sasrec(
        cfg=cfg,
        user_sequences=user_sequences,
        val_items=val_items,
        num_items=num_items,
        device=device,
    )

    # Log model stats
    param_stats = count_parameters(model)
    logger.info(f"SASRec parameters: {param_stats}")
    log_summary({"sasrec/" + k: v for k, v in param_stats.items()})

    # Verify shape
    export_dim = int(cfg.rqvae.sasrec.get("export_dim", cfg.rqvae.sasrec.hidden_dim))
    expected_shape = (num_items, export_dim)
    assert item_embeddings.shape == expected_shape, (
        f"Expected {expected_shape}, got {item_embeddings.shape}"
    )

    # Final validation BEFORE writing anything to disk — if SASRec collapsed,
    # refuse to write garbage embeddings that would silently poison RQ-VAE
    # and every downstream language-model strategy.
    val_dataset = SASRecValDataset(
        user_sequences, val_items, num_items, cfg.rqvae.sasrec.max_seq_len
    )
    final_recall = compute_recall_at_k(model, val_dataset, k=50, device=device)
    logger.info(f"Final Recall@50: {final_recall:.4f}")
    log_summary({"sasrec/final_recall@50": final_recall})

    abort_threshold = float(cfg.rqvae.sasrec.get("abort_recall_threshold", 0.02))
    if final_recall < abort_threshold:
        finish_run_logging()
        raise RuntimeError(
            f"SASRec Recall@50 = {final_recall:.4f} below abort threshold "
            f"{abort_threshold:.4f}. Refusing to write garbage embeddings — "
            f"downstream RQ-VAE and language-model phases would inherit noise. "
            f"Tune sasrec config or invoke sentence-embedding fallback."
        )

    # Save outputs (only after the gate passes).
    save_dir = Path("data") / cfg.data.name / "processed"
    save_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), save_dir / "sasrec_model.pt")
    logger.info(f"Saved SASRec model to {save_dir / 'sasrec_model.pt'}")

    torch.save(item_embeddings, save_dir / "item_embeddings.pt")
    logger.info(
        f"Saved item embeddings: shape={item_embeddings.shape}, "
        f"dtype={item_embeddings.dtype}"
    )

    finish_run_logging()
    logger.info("Done.")


if __name__ == "__main__":
    main()
