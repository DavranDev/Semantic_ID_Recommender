"""Amazon Reviews dataset: download, 5-core filter, leave-one-out split.

Supports two dataset versions:
  - Amazon Reviews 2014 (default): The standard benchmark used by TIGER,
    RQ-VAE-Recommender, and most sequential recommendation papers.
    Pre-filtered 5-core files give Beauty ~22K users / 12K items,
    Sports ~35K users / 18K items.
  - Amazon Reviews 2023: Newer release with reorganised categories.
"""

from __future__ import annotations

import gzip
import json
import logging
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class AmazonDatasetProcessor:
    """Downloads, filters, splits, and saves Amazon review data."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.category = cfg.data.category
        self.source = cfg.data.source
        self.min_interactions = cfg.data.min_interactions
        self.max_history_len = cfg.data.max_history_len
        self.name = cfg.data.name
        self.save_dir = Path("data") / self.name / "processed"
        self.version = str(cfg.data.get("version", "2014"))
        self._download_mode = "raw"

    # ── Public API ──────────────────────────────────────

    def process(self) -> dict[str, Any]:
        """Full pipeline: download → filter → remap → split → save → return stats."""
        logger.info(f"Processing {self.name} ({self.category}) from {self.source}")

        df = self._download()
        logger.info(f"Downloaded {len(df)} interactions")

        df = self._five_core_filter(df)
        logger.info(f"After 5-core filtering: {len(df)} interactions")

        df, user_map, item_map = self._remap_ids(df)
        num_users = len(user_map)
        num_items = len(item_map)
        logger.info(f"Remapped to {num_users} users, {num_items} items")

        train_df, val_df, test_df = self._leave_one_out_split(df)
        logger.info(
            f"Split: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test"
        )

        user_sequences = self._build_user_sequences(train_df)

        stats = self._compute_stats(
            train_df, val_df, test_df, num_users, num_items, user_sequences
        )

        self._save(train_df, val_df, test_df, user_sequences, user_map, item_map, stats)
        logger.info(f"Saved processed data to {self.save_dir}")

        return stats

    def load_processed(self) -> dict[str, Any]:
        """Load already-processed data from disk."""
        if not (self.save_dir / "stats.json").exists():
            raise FileNotFoundError(
                f"No processed data at {self.save_dir}. Run process() first."
            )

        with open(self.save_dir / "stats.json") as f:
            stats = json.load(f)

        user_sequences = torch.load(
            self.save_dir / "user_sequences.pt", weights_only=False
        )

        val_data = torch.load(self.save_dir / "val.pt", weights_only=False)
        val_items = dict(
            zip(val_data["user_ids"].tolist(), val_data["item_ids"].tolist())
        )

        test_data = torch.load(self.save_dir / "test.pt", weights_only=False)
        test_items = dict(
            zip(test_data["user_ids"].tolist(), test_data["item_ids"].tolist())
        )

        return {
            "user_sequences": user_sequences,
            "val_items": val_items,
            "test_items": test_items,
            "stats": stats,
        }

    # ── Internal steps ──────────────────────────────────

    def _download(self) -> pd.DataFrame:
        """Download reviews and return cleaned DataFrame."""
        if self.version == "2014":
            return self._download_2014()
        return self._download_2023()

    # ── Amazon Reviews 2014 (standard benchmark) ──────

    def _download_2014(self) -> pd.DataFrame:
        """Download pre-filtered 5-core reviews from the 2014 dataset.

        Source: https://jmcauley.ucsd.edu/data/amazon/links.html
        Files are gzipped JSON-per-line, already 5-core filtered.
        Fields: reviewerID, asin, overall, unixReviewTime
        """
        url = self.source  # e.g. http://snap.stanford.edu/data/amazon/...
        cache_dir = Path("data") / self.name / "raw"
        cache_dir.mkdir(parents=True, exist_ok=True)
        gz_path = cache_dir / f"{self.category}_5.json.gz"

        if not gz_path.exists():
            logger.info(f"Downloading Amazon 2014 reviews from {url}")
            urllib.request.urlretrieve(url, gz_path)
            logger.info(f"Saved to {gz_path} ({gz_path.stat().st_size / 1e6:.1f} MB)")
        else:
            logger.info(f"Using cached download at {gz_path}")

        records = []
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                records.append({
                    "user_id": rec["reviewerID"],
                    "item_id": rec["asin"],
                    "rating": float(rec["overall"]),
                    "timestamp": int(rec["unixReviewTime"]),
                })

        df = pd.DataFrame(records)
        self._download_mode = "2014_5core"
        logger.info(f"Loaded {len(df)} interactions from 2014 5-core file")

        df.sort_values(["user_id", "timestamp"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    # ── Amazon Reviews 2023 (fallback) ────────────────

    def _download_2023(self) -> pd.DataFrame:
        """Download raw review JSONL from HuggingFace 2023 dataset."""
        from huggingface_hub import hf_hub_download

        filename = f"raw/review_categories/{self.category}.jsonl"
        logger.info(f"Loading raw reviews from HuggingFace: {self.source} / {filename}")

        jsonl_path = hf_hub_download(
            repo_id=self.source,
            filename=filename,
            repo_type="dataset",
        )

        df = pd.read_json(jsonl_path, lines=True)
        df = df[["user_id", "parent_asin", "rating", "timestamp"]].copy()
        df.rename(columns={"parent_asin": "item_id"}, inplace=True)
        self._download_mode = "2023_raw"

        before = len(df)
        df.dropna(subset=["user_id", "item_id"], inplace=True)
        if len(df) < before:
            logger.info(f"Dropped {before - len(df)} rows with null user/item IDs")

        df.sort_values(["user_id", "timestamp"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    def _five_core_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """Iteratively remove users and items with < min_interactions until convergence."""
        if self._download_mode == "2014_5core":
            logger.info(
                "Skipping iterative 5-core filtering — 2014 dataset file "
                f"is already {self.min_interactions}-core filtered"
            )
            self._validate_min_interactions(df)
            return df.reset_index(drop=True)

        k = self.min_interactions
        iteration = 0
        max_iterations = 100

        while iteration < max_iterations:
            iteration += 1
            before = len(df)

            user_counts = df["user_id"].value_counts()
            valid_users = user_counts[user_counts >= k].index
            df = df[df["user_id"].isin(valid_users)]

            item_counts = df["item_id"].value_counts()
            valid_items = item_counts[item_counts >= k].index
            df = df[df["item_id"].isin(valid_items)]

            after = len(df)
            removed = before - after

            if removed == 0:
                break

            logger.debug(
                f"  Filter iteration {iteration}: {before} → {after} "
                f"(removed {removed})"
            )

        if iteration == max_iterations:
            logger.warning(f"5-core filtering did not converge in {max_iterations} iterations")

        logger.info(f"5-core filtering converged after {iteration} iterations")

        self._validate_min_interactions(df)

        df.reset_index(drop=True, inplace=True)
        return df

    def _validate_min_interactions(self, df: pd.DataFrame) -> None:
        """Validate the k-core property on both users and items."""
        k = self.min_interactions
        assert df["user_id"].value_counts().min() >= k, "User filtering failed"
        assert df["item_id"].value_counts().min() >= k, "Item filtering failed"

    def _remap_ids(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
        """Remap user_id and item_id to contiguous integers.

        Item IDs start at 1 (0 = padding for SASRec).
        User IDs start at 0.
        """
        # Users: 0-indexed
        unique_users = sorted(df["user_id"].unique())
        user_map = {uid: idx for idx, uid in enumerate(unique_users)}

        # Items: 1-indexed (0 reserved for padding)
        unique_items = sorted(df["item_id"].unique())
        item_map = {iid: idx + 1 for idx, iid in enumerate(unique_items)}

        df = df.copy()
        df["user_id"] = df["user_id"].map(user_map)
        df["item_id"] = df["item_id"].map(item_map)

        return df, user_map, item_map

    def _leave_one_out_split(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Per-user leave-one-out split sorted by timestamp.

        Last interaction = test, second-to-last = val, rest = train.
        Users with <3 interactions are dropped.
        """
        # Sort by user and timestamp
        df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

        # Drop users with fewer than 3 interactions
        user_counts = df["user_id"].value_counts()
        valid_users = user_counts[user_counts >= 3].index
        before = df["user_id"].nunique()
        df = df[df["user_id"].isin(valid_users)].reset_index(drop=True)
        after = df["user_id"].nunique()
        if before > after:
            logger.info(
                f"Dropped {before - after} users with <3 interactions for LOO split"
            )

        # Split: per-user, last = test, second-to-last = val
        train_rows = []
        val_rows = []
        test_rows = []

        for uid, group in df.groupby("user_id"):
            interactions = group.values.tolist()
            test_rows.append(interactions[-1])
            val_rows.append(interactions[-2])
            train_rows.extend(interactions[:-2])

        cols = df.columns.tolist()
        train_df = pd.DataFrame(train_rows, columns=cols)
        val_df = pd.DataFrame(val_rows, columns=cols)
        test_df = pd.DataFrame(test_rows, columns=cols)

        return train_df, val_df, test_df

    def _build_user_sequences(
        self, train_df: pd.DataFrame
    ) -> dict[int, list[int]]:
        """Build per-user item sequences from train split, sorted by timestamp.

        Stores ints (not floats coming out of pandas). Note: ``max_history_len``
        is intentionally NOT applied here — the strategy trainer at
        ``src/training/trainer.py`` applies it per-strategy via
        ``NextItemTrainDataset``, while SASRec wants the full sequence (capped
        only by its own ``max_seq_len``).
        """
        train_df = train_df.sort_values(["user_id", "timestamp"])
        sequences: dict[int, list[int]] = {}
        for uid, group in train_df.groupby("user_id"):
            sequences[int(uid)] = [int(x) for x in group["item_id"].tolist()]
        return sequences

    def _compute_stats(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        num_users: int,
        num_items: int,
        user_sequences: dict[int, list[int]],
    ) -> dict[str, Any]:
        """Compute dataset statistics."""
        seq_lengths = [len(s) for s in user_sequences.values()]
        return {
            "dataset": self.name,
            "category": self.category,
            "download_mode": self._download_mode,
            "num_users": num_users,
            "num_items": num_items,
            "num_train": len(train_df),
            "num_val": len(val_df),
            "num_test": len(test_df),
            "num_total": len(train_df) + len(val_df) + len(test_df),
            "avg_seq_len": float(np.mean(seq_lengths)),
            "median_seq_len": float(np.median(seq_lengths)),
            "min_seq_len": int(np.min(seq_lengths)),
            "max_seq_len": int(np.max(seq_lengths)),
            "sparsity": 1.0
            - (len(train_df) + len(val_df) + len(test_df))
            / (num_users * num_items),
        }

    def _save(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        user_sequences: dict[int, list[int]],
        user_map: dict[str, int],
        item_map: dict[str, int],
        stats: dict[str, Any],
    ) -> None:
        """Save all processed data to disk."""
        self.save_dir.mkdir(parents=True, exist_ok=True)

        def _df_to_tensors(df: pd.DataFrame) -> dict[str, torch.Tensor]:
            return {
                "user_ids": torch.LongTensor(df["user_id"].to_numpy(copy=True)),
                "item_ids": torch.LongTensor(df["item_id"].to_numpy(copy=True)),
                "ratings": torch.FloatTensor(df["rating"].to_numpy(copy=True)),
                "timestamps": torch.LongTensor(df["timestamp"].to_numpy(copy=True)),
            }

        torch.save(_df_to_tensors(train_df), self.save_dir / "train.pt")
        torch.save(_df_to_tensors(val_df), self.save_dir / "val.pt")
        torch.save(_df_to_tensors(test_df), self.save_dir / "test.pt")
        torch.save(user_sequences, self.save_dir / "user_sequences.pt")

        with open(self.save_dir / "mappings.json", "w") as f:
            json.dump({"user_map": user_map, "item_map": item_map}, f)

        with open(self.save_dir / "stats.json", "w") as f:
            json.dump(stats, f, indent=2)
