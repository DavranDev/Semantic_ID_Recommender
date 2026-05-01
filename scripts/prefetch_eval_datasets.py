"""Prefetch offline evaluation datasets into the active Hugging Face cache.

Usage:
    python scripts/prefetch_eval_datasets.py
"""

from __future__ import annotations

import os
from pathlib import Path


MMLU_SUBJECTS = [
    "abstract_algebra",
    "anatomy",
    "college_chemistry",
    "marketing",
    "professional_law",
    "world_religions",
]


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    hf_home = Path(os.environ.get("HF_HOME", repo_root / "models"))
    hub_cache = Path(
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or (hf_home / "hub")
    )
    datasets_cache = Path(os.environ.get("HF_DATASETS_CACHE", hf_home / "datasets"))

    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["HF_DATASETS_OFFLINE"] = "0"

    # Import after flipping offline flags so datasets/huggingface_hub pick up
    # the online mode during module initialization.
    from datasets import load_dataset

    hub_cache.mkdir(parents=True, exist_ok=True)
    datasets_cache.mkdir(parents=True, exist_ok=True)

    print(f"HF_HOME={hf_home}", flush=True)
    print(f"HF_HUB_CACHE={hub_cache}", flush=True)
    print(f"HF_DATASETS_CACHE={datasets_cache}", flush=True)

    print("[download] wikitext / wikitext-103-raw-v1", flush=True)
    load_dataset(
        "wikitext",
        "wikitext-103-raw-v1",
        cache_dir=str(datasets_cache),
    )
    print("[done]     wikitext / wikitext-103-raw-v1", flush=True)

    for subject in MMLU_SUBJECTS:
        print(f"[download] cais/mmlu / {subject}", flush=True)
        load_dataset(
            "cais/mmlu",
            subject,
            cache_dir=str(datasets_cache),
        )
        print(f"[done]     {subject}", flush=True)

    print("\nEval datasets cached successfully.", flush=True)


if __name__ == "__main__":
    main()
