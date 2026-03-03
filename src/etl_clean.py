from __future__ import annotations
import re
import pandas as pd


NOISE_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def normalize_text(s: str) -> str:
    s = s or ""
    s = s.replace("\u200b", " ")  # zero-width space
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleaning aligned with thesis:
    - remove duplicates by review_id
    - remove empty/noise-only
    - normalize whitespace
    """
    if df.empty:
        return df

    df = df.copy()
    df["review_text"] = df["review_text"].astype(str).map(normalize_text)

    # drop empty or noise-only
    df = df[df["review_text"].str.len() > 0]
    df = df[~df["review_text"].str.match(NOISE_ONLY_RE)]

    # enforce types
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating"])
    df["rating"] = df["rating"].astype(int)

    # parse date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # final dedup
    df = df.drop_duplicates(subset=["platform", "review_id"])

    return df.reset_index(drop=True)
