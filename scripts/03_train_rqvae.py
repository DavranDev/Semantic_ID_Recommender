"""Train RQ-VAE on SASRec item embeddings and produce Semantic IDs.

Usage:
    python scripts/03_train_rqvae.py data=beauty
    python scripts/03_train_rqvae.py data=sports
    python scripts/03_train_rqvae.py data=beauty rqvae.iterations=100  # smoke test

Outputs:
    data/{name}/processed/rqvae_model.pt    — model state_dict
    data/{name}/processed/sid_tokenizer.pt  — SIDTokenizer (primary downstream artifact)
"""

import logging
import platform
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rqvae import RQVAE, SIDTokenizer
from src.utils.config import load_config, print_config, get_device, count_parameters
from src.utils.logging import finish_run_logging, init_run_logging, log_metrics, log_summary
from src.utils.reproducibility import seed_everything

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(Path(__file__).resolve().parent.parent / "configs", overrides=sys.argv[1:])
    seed_everything(cfg.project.seed)
    print_config(cfg)

    device = get_device()
    logger.info(f"Using device: {device}")

    # ── Load SASRec item embeddings ──────────────────
    emb_path = Path("data") / cfg.data.name / "processed" / "item_embeddings.pt"
    if not emb_path.exists():
        raise FileNotFoundError(
            f"Item embeddings not found at {emb_path}. "
            "Run scripts/02_train_sasrec.py first."
        )

    item_embeddings = torch.load(emb_path, map_location="cpu", weights_only=True)
    num_items, emb_dim = item_embeddings.shape
    logger.info(f"Loaded item embeddings: {num_items} items x {emb_dim}-dim")

    assert emb_dim == cfg.rqvae.input_dim, (
        f"Embedding dim {emb_dim} != config input_dim {cfg.rqvae.input_dim}"
    )

    # ── DataLoader (cycle through embeddings) ────────
    dataset = TensorDataset(item_embeddings)
    num_workers = 0 if platform.system() == "Windows" else 4
    loader = DataLoader(
        dataset,
        batch_size=cfg.rqvae.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        drop_last=False,
    )

    # ── Model ────────────────────────────────────────
    model = RQVAE(
        input_dim=cfg.rqvae.input_dim,
        encoder_dims=list(cfg.rqvae.encoder_dims),
        decoder_dims=list(cfg.rqvae.decoder_dims),
        num_codebooks=cfg.rqvae.num_codebooks,
        codebook_size=cfg.rqvae.codebook_size,
        latent_dim=cfg.rqvae.latent_dim,
        commitment_weight=cfg.rqvae.commitment_weight,
        kmeans_init=cfg.rqvae.kmeans_init,
    ).to(device)

    param_stats = count_parameters(model)
    logger.info(f"RQ-VAE parameters: {param_stats}")

    # ── Optimizer + AMP ──────────────────────────────
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.rqvae.lr,
        weight_decay=cfg.rqvae.weight_decay,
    )

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ── W&B ──────────────────────────────────────────
    init_run_logging(cfg)

    # ── Training loop (iteration-based) ──────────────
    total_iters = int(cfg.rqvae.iterations)
    log_every = int(cfg.rqvae.get("log_every", 1000))
    val_every = int(cfg.rqvae.get("val_every", 10000))
    min_steps = int(cfg.rqvae.get("min_steps", val_every))
    collapse_abort_patience = int(cfg.rqvae.get("collapse_abort_patience", 3))
    collapse_unique_floor = float(cfg.rqvae.validation.get("abort_uniqueness_below", 0.05))
    collapse_util_floor = float(cfg.rqvae.validation.get("abort_utilization_below", 0.05))
    best_uniqueness = 0.0
    best_utilization = 0.0
    collapse_checks = 0

    logger.info(f"Training for {total_iters} iterations (batch_size={cfg.rqvae.batch_size})")

    model.train()
    step = 0
    epoch = 0
    running_loss = 0.0
    running_recon = 0.0
    running_vq = 0.0
    running_commit = 0.0

    while step < total_iters:
        epoch += 1
        for (batch_emb,) in loader:
            if step >= total_iters:
                break

            batch_emb = batch_emb.to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(batch_emb)
                loss = out["loss"]

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            step += 1
            running_loss += loss.item()
            running_recon += out["recon_loss"].item()
            running_vq += out["vq_loss"].item()
            running_commit += out["commit_loss"].item()

            # ── Logging ──────────────────────────────
            if step % log_every == 0:
                avg_loss = running_loss / log_every
                avg_recon = running_recon / log_every
                avg_vq = running_vq / log_every
                avg_commit = running_commit / log_every

                logger.info(
                    f"Step {step}/{total_iters} (epoch {epoch}) | "
                    f"loss={avg_loss:.4f} recon={avg_recon:.4f} "
                    f"vq={avg_vq:.4f} commit={avg_commit:.4f}"
                )
                log_metrics({
                    "rqvae/loss": avg_loss,
                    "rqvae/recon_loss": avg_recon,
                    "rqvae/vq_loss": avg_vq,
                    "rqvae/commit_loss": avg_commit,
                    "rqvae/epoch": epoch,
                }, step=step)

                running_loss = 0.0
                running_recon = 0.0
                running_vq = 0.0
                running_commit = 0.0

            # ── Validation ───────────────────────────
            if step % val_every == 0 or step == total_iters:
                val_metrics = _validate(model, item_embeddings, cfg, device, use_amp)
                logger.info(
                    f"  VAL @ step {step}: "
                    f"recon={val_metrics['val_recon_loss']:.4f} "
                    f"uniqueness={val_metrics['sid_uniqueness']:.4f} "
                    f"avg_util={val_metrics['avg_utilization']:.4f}"
                )
                log_metrics({f"rqvae/{k}": v for k, v in val_metrics.items()}, step=step)
                best_uniqueness = max(best_uniqueness, float(val_metrics["sid_uniqueness"]))
                best_utilization = max(best_utilization, float(val_metrics["avg_utilization"]))
                if step >= min_steps:
                    collapsed = (
                        float(val_metrics["sid_uniqueness"]) < collapse_unique_floor
                        and float(val_metrics["avg_utilization"]) < collapse_util_floor
                    )
                    if collapsed:
                        collapse_checks += 1
                        logger.warning(
                            "RQ-VAE collapse check %d/%d: uniqueness=%.4f utilization=%.4f",
                            collapse_checks,
                            collapse_abort_patience,
                            val_metrics["sid_uniqueness"],
                            val_metrics["avg_utilization"],
                        )
                        if collapse_checks >= collapse_abort_patience:
                            raise RuntimeError(
                                "RQ-VAE codebook collapse detected. "
                                f"best_uniqueness={best_uniqueness:.4f} "
                                f"best_utilization={best_utilization:.4f}"
                            )
                    else:
                        collapse_checks = 0
                model.train()

    # ── Final validation + save ──────────────────────
    logger.info("Training complete. Running final encoding...")

    save_dir = Path("data") / cfg.data.name / "processed"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    torch.save(model.state_dict(), save_dir / "rqvae_model.pt")
    logger.info(f"Saved RQ-VAE model to {save_dir / 'rqvae_model.pt'}")

    # Build and save tokenizer
    tokenizer = SIDTokenizer.from_model(
        model, item_embeddings, codebook_size=cfg.rqvae.codebook_size
    )
    tokenizer.save(save_dir / "sid_tokenizer.pt")
    logger.info(f"Saved SID tokenizer to {save_dir / 'sid_tokenizer.pt'}")

    # Log final metrics
    metrics = tokenizer.compute_metrics()
    logger.info(f"Final SID metrics: {metrics}")
    log_summary({f"rqvae/{k}": v for k, v in metrics.items()})
    log_summary({f"rqvae/{k}": v for k, v in param_stats.items()})

    # Verify quality thresholds
    min_unique = cfg.rqvae.validation.min_sid_uniqueness
    min_util = cfg.rqvae.validation.min_codebook_utilization
    if metrics["uniqueness"] < min_unique:
        logger.warning(
            f"SID uniqueness {metrics['uniqueness']:.4f} < threshold {min_unique}. "
            "Consider more iterations or larger codebook."
        )
    if metrics["avg_utilization"] < min_util:
        logger.warning(
            f"Avg codebook utilization {metrics['avg_utilization']:.4f} < threshold {min_util}. "
            "Some codebook entries may be dead."
        )

    # Quick sanity: print a few example SIDs
    logger.info("Example SIDs:")
    for item_id in [1, 2, 3, num_items // 2, num_items]:
        logger.info(f"  item {item_id}: {tokenizer(item_id)}")

    finish_run_logging()
    logger.info("Done.")


def _validate(
    model: RQVAE,
    item_embeddings: torch.Tensor,
    cfg,
    device: str,
    use_amp: bool,
) -> dict[str, float]:
    """Run full-dataset validation: recon loss + SID metrics."""
    model.eval()

    # Reconstruction loss on full dataset
    total_recon = 0.0
    n_batches = 0
    batch_size = cfg.rqvae.batch_size

    with torch.no_grad():
        for start in range(0, len(item_embeddings), batch_size):
            batch = item_embeddings[start : start + batch_size].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(batch)
            total_recon += out["recon_loss"].item()
            n_batches += 1

    # SID metrics via tokenizer
    tokenizer = SIDTokenizer.from_model(
        model, item_embeddings, codebook_size=cfg.rqvae.codebook_size
    )
    sid_metrics = tokenizer.compute_metrics()

    return {
        "val_recon_loss": total_recon / n_batches,
        "sid_uniqueness": sid_metrics["uniqueness"],
        "sid_collisions": sid_metrics["collisions"],
        "avg_utilization": sid_metrics["avg_utilization"],
        **{k: v for k, v in sid_metrics.items() if k.startswith("utilization_")},
    }


if __name__ == "__main__":
    main()
