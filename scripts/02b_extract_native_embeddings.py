"""Re-extract native (64-d) item embeddings from existing SASRec checkpoints.

Used after switching `sasrec.export_dim` from 768 → 64 in configs/rqvae/default.yaml.
Avoids re-training SASRec just to get a smaller export.

Usage:
    python scripts/02b_extract_native_embeddings.py            # both datasets
    python scripts/02b_extract_native_embeddings.py beauty     # one dataset
"""

import sys
from pathlib import Path

import torch


def extract(dataset: str) -> None:
    ckpt_path = Path("data") / dataset / "processed" / "sasrec_model.pt"
    out_path = Path("data") / dataset / "processed" / "item_embeddings.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing {ckpt_path}")

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    emb = sd["item_embedding.weight"][1:].clone().detach()  # skip padding row 0
    torch.save(emb, out_path)
    norm = emb.norm(dim=1).mean().item()
    print(f"{dataset}: shape={tuple(emb.shape)} dtype={emb.dtype} mean_norm={norm:.3f} -> {out_path}")


def main() -> None:
    datasets = sys.argv[1:] or ["beauty", "sports"]
    for ds in datasets:
        extract(ds)


if __name__ == "__main__":
    main()
