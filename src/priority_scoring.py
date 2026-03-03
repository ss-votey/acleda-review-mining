from __future__ import annotations
import pandas as pd
import numpy as np


def normalize_series(s: pd.Series) -> pd.Series:
    if s.empty:
        return s
    min_v, max_v = float(s.min()), float(s.max())
    if max_v == min_v:
        return pd.Series([1.0] * len(s), index=s.index)
    return (s - min_v) / (max_v - min_v)


def compute_priority_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    A transparent baseline:
    Priority = normalized_frequency * normalized_negative_intensity

    - frequency: count of painpoint_bucket occurrences (adoption/retention)
    - negative_intensity: avg( 1 if rating<=2 else 0 ) OR mean negative polarity
    """
    if df.empty:
        return pd.DataFrame()

    pain_df = df[df["painpoint_bucket"].isin(["adoption", "retention", "mixed"])].copy()

    pain_df["is_negative"] = (pain_df["rating"] <= 2).astype(int)

    agg = (
        pain_df.groupby("painpoint_bucket")
        .agg(
            frequency=("review_id", "count"),
            negative_rate=("is_negative", "mean"),
            avg_rating=("rating", "mean"),
        )
        .reset_index()
    )

    agg["freq_norm"] = normalize_series(agg["frequency"])
    agg["neg_norm"] = normalize_series(agg["negative_rate"])

    agg["priority_score"] = agg["freq_norm"] * agg["neg_norm"]
    agg = agg.sort_values("priority_score", ascending=False)

    return agg
