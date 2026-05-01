"""Aggregate structured experiment JSONs into tables, CSVs, and plots."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import get_results_dir

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    results_dir = get_results_dir()
    tables_dir = results_dir / "tables"
    plots_dir = results_dir / "plots"
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(
        path for path in results_dir.glob("*.json") if path.name != "pipeline_manifest.json"
    )
    if not json_files:
        logger.warning("No result JSONs found in %s", results_dir)
        return

    rows = []
    for path in json_files:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        rows.extend(flatten_result_payload(payload))

    summary = pd.DataFrame(rows)
    if summary.empty:
        logger.warning("Result JSONs were present but no dataset rows were found.")
        return
    summary = summary.replace([np.inf, -np.inf], np.nan)

    summary = summary.sort_values(["dataset", "strategy_name", "backbone"]).reset_index(drop=True)
    summary_csv = results_dir / "summary.csv"
    summary.to_csv(summary_csv, index=False)
    logger.info("Wrote %s", summary_csv)

    main_table = build_main_table(summary)
    main_table_path = tables_dir / "main_results.tex"
    main_table.to_latex(main_table_path, index=False, float_format="%.4f")
    logger.info("Wrote %s", main_table_path)

    plot_heatmap(summary, plots_dir / "heatmap.pdf")
    plot_pareto(summary, plots_dir / "pareto.pdf")
    plot_radar(summary, plots_dir / "radar.pdf")
    plot_svd_overview(summary, plots_dir / "svd.pdf")

    printable = main_table.fillna("-")
    print(printable.to_string(index=False))


def flatten_result_payload(payload: dict) -> list[dict]:
    rows: list[dict] = []
    language_retention = payload.get("language_retention", {})

    for dataset_name, dataset_info in payload.get("datasets", {}).items():
        row = {
            "experiment_name": payload.get("experiment_name"),
            "strategy": payload.get("strategy"),
            "strategy_name": payload.get("strategy_name"),
            "backbone": payload.get("backbone"),
            "backbone_model_id": payload.get("backbone_model_id"),
            "lora_rank": payload.get("lora_rank"),
            "dataset": dataset_name,
            "status": dataset_info.get("status"),
            "ndcg_5": dataset_info.get("ndcg_5"),
            "ndcg_10": dataset_info.get("ndcg_10"),
            "hr_5": dataset_info.get("hr_5"),
            "hr_10": dataset_info.get("hr_10"),
            "train_time_sec": dataset_info.get("train_time_sec"),
            "peak_vram_gb": dataset_info.get("peak_vram_gb"),
            "trainable_params": dataset_info.get("trainable_params"),
            "total_params": dataset_info.get("total_params"),
            "best_checkpoint": dataset_info.get("best_checkpoint"),
        }

        lang = language_retention.get(dataset_name, {})
        row.update(
            {
                "perplexity": lang.get("perplexity"),
                "base_perplexity": lang.get("base_perplexity"),
                "perplexity_delta_pct": lang.get("perplexity_delta_pct"),
                "mmlu_accuracy": lang.get("mmlu_accuracy"),
                "base_mmlu_accuracy": lang.get("base_mmlu_accuracy"),
                "mmlu_delta_pct": lang.get("mmlu_delta_pct"),
                "effective_rank": lang.get("effective_rank"),
                "num_analyzed_matrices": lang.get("num_analyzed_matrices"),
                "weight_analysis_path": lang.get("weight_analysis_path"),
                "svd_plot_path": lang.get("svd_plot_path"),
            }
        )
        rows.append(row)

    return rows


def build_main_table(summary: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "dataset",
        "strategy_name",
        "backbone",
        "lora_rank",
        "status",
        "ndcg_5",
        "ndcg_10",
        "hr_5",
        "hr_10",
        "train_time_sec",
        "peak_vram_gb",
        "trainable_params",
        "perplexity",
        "mmlu_accuracy",
    ]
    available = [column for column in columns if column in summary.columns]
    return summary[available]


def plot_heatmap(summary: pd.DataFrame, path: Path) -> None:
    df = summary.dropna(subset=["ndcg_10"])
    if df.empty:
        logger.info("Skipping heatmap: no nDCG@10 values yet.")
        return

    pivot = df.pivot_table(
        index="strategy_name",
        columns="dataset",
        values="ndcg_10",
        aggfunc="mean",
    )
    if pivot.empty:
        return

    plt.figure(figsize=(8, max(4, len(pivot) * 0.5)))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlGnBu")
    plt.title("nDCG@10 by Strategy and Dataset")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    logger.info("Wrote %s", path)


def plot_pareto(summary: pd.DataFrame, path: Path) -> None:
    df = summary.dropna(subset=["ndcg_10", "perplexity_delta_pct"])
    if df.empty:
        logger.info("Skipping Pareto plot: language retention metrics are not available yet.")
        return

    pareto_df = df.copy()
    pareto_df["language_retention"] = 1.0 - (pareto_df["perplexity_delta_pct"] / 100.0)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=pareto_df,
        x="language_retention",
        y="ndcg_10",
        hue="strategy_name",
        style="dataset",
        s=120,
    )
    for _, row in pareto_df.iterrows():
        plt.text(row["language_retention"], row["ndcg_10"], row["strategy_name"], fontsize=8)
    plt.xlabel("Language Retention")
    plt.ylabel("nDCG@10")
    plt.title("Pareto Frontier Candidates")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    logger.info("Wrote %s", path)


def plot_radar(summary: pd.DataFrame, path: Path) -> None:
    required = ["ndcg_10", "hr_10", "perplexity_delta_pct", "mmlu_delta_pct", "train_time_sec"]
    df = summary.dropna(subset=required)
    if df.empty:
        logger.info("Skipping radar plot: not enough language metrics yet.")
        return

    grouped = df.groupby("strategy_name", as_index=False).mean(numeric_only=True)
    grouped["language_retention"] = 1.0 - (grouped["perplexity_delta_pct"] / 100.0)
    grouped["mmlu_retention"] = 1.0 + (grouped["mmlu_delta_pct"] / 100.0)
    grouped["speed"] = 1.0 / grouped["train_time_sec"].clip(lower=1e-6)

    axes = [
        ("ndcg_10", "nDCG@10"),
        ("hr_10", "HR@10"),
        ("language_retention", "PPL Retention"),
        ("mmlu_retention", "MMLU Retention"),
        ("speed", "Speed"),
    ]

    normalized = grouped.copy()
    for column, _ in axes:
        col = normalized[column]
        if float(col.max()) == float(col.min()):
            normalized[column] = 1.0
        else:
            normalized[column] = (col - col.min()) / (col.max() - col.min())

    angles = np.linspace(0, 2 * np.pi, len(axes), endpoint=False).tolist()
    angles += angles[:1]

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)
    for _, row in normalized.iterrows():
        values = [float(row[column]) for column, _ in axes]
        values += values[:1]
        ax.plot(angles, values, label=row["strategy_name"])
        ax.fill(angles, values, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([label for _, label in axes])
    ax.set_yticklabels([])
    ax.set_title("Strategy Radar Overview")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    logger.info("Wrote %s", path)


def plot_svd_overview(summary: pd.DataFrame, path: Path) -> None:
    rows = summary.dropna(subset=["weight_analysis_path"])
    if rows.empty:
        logger.info("Skipping SVD overview: no weight-analysis outputs yet.")
        return

    plt.figure(figsize=(9, 6))
    plotted = 0
    for _, row in rows.iterrows():
        analysis_path = Path(str(row["weight_analysis_path"]))
        if not analysis_path.exists():
            continue
        with open(analysis_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        values = payload.get("top_singular_values", [])[:64]
        if not values:
            continue
        xs = list(range(1, len(values) + 1))
        label = f"{row['strategy_name']}:{row['dataset']}"
        plt.plot(xs, values, label=label)
        plotted += 1

    if plotted == 0:
        plt.close()
        logger.info("Skipping SVD overview: no readable weight-analysis payloads yet.")
        return

    if any(value > 0 for value in values):
        plt.yscale("log")
    plt.xlabel("Singular Value Rank")
    plt.ylabel("Magnitude")
    plt.title("Weight Delta SVD Decay")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    logger.info("Wrote %s", path)


if __name__ == "__main__":
    main()
