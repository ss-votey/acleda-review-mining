from __future__ import annotations

from pathlib import Path
import pandas as pd


def export_pain_points(df: pd.DataFrame, out_dir: Path, sample_n: int = 50) -> None:
    """
    Writes pain-point outputs into outputs/pain_points/

    Creates:
      - painpoint_bucket_counts.csv
      - adoption_reviews.csv / retention_reviews.csv / mixed_reviews.csv / other_reviews.csv
      - negative_examples_by_bucket.csv (sample)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    if df.empty:
        # create empty marker files (optional)
        pd.DataFrame().to_csv(out_dir / "painpoint_bucket_counts.csv", index=False)
        return

    # 1) Bucket counts
    bucket_counts = (
        df["painpoint_bucket"]
        .value_counts(dropna=False)
        .rename_axis("painpoint_bucket")
        .reset_index(name="count")
    )
    bucket_counts.to_csv(out_dir / "painpoint_bucket_counts.csv", index=False, encoding="utf-8-sig")

    # 2) Split into bucket files
    for bucket in ["adoption", "retention", "mixed", "other"]:
        sub = df[df["painpoint_bucket"] == bucket].copy()
        sub.to_csv(out_dir / f"{bucket}_reviews.csv", index=False, encoding="utf-8-sig")

    # 3) Negative samples (useful for thesis qualitative examples)
    neg = df[df["rating"] <= 2].copy()
    if not neg.empty:
        neg = neg.sort_values(["painpoint_bucket", "rating", "date"])
        # sample up to N per bucket (stable)
        samples = (
            neg.groupby("painpoint_bucket", group_keys=False)
               .head(sample_n)
               .loc[:, ["platform", "date", "rating", "lang", "painpoint_bucket", "review_text", "app_version"]]
        )
        samples.to_csv(out_dir / "negative_examples_by_bucket.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=["platform","date","rating","lang","painpoint_bucket","review_text","app_version"])\
          .to_csv(out_dir / "negative_examples_by_bucket.csv", index=False, encoding="utf-8-sig")
