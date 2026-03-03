from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def save_basic_outputs(df: pd.DataFrame, priority_df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_dir / "reviews_labeled.csv", index=False, encoding="utf-8-sig")
    priority_df.to_csv(out_dir / "priority_scores.csv", index=False, encoding="utf-8-sig")

    # Plot: rating distribution
    plt.figure()
    df["rating"].value_counts().sort_index().plot(kind="bar")
    plt.title("Rating Distribution (2025 Reviews)")
    plt.xlabel("Star Rating")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "rating_distribution.png", dpi=200)
    plt.close()

    # Plot: painpoint buckets
    plt.figure()
    df["painpoint_bucket"].value_counts().plot(kind="bar")
    plt.title("Adoption vs Retention vs Other")
    plt.xlabel("Bucket")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "painpoint_bucket_counts.png", dpi=200)
    plt.close()
