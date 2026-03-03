from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer


def rating_polarity(rating: int) -> str:
    """
    Convert star rating into a simple polarity label.
    1-2 -> negative
    3   -> neutral
    4-5 -> positive
    """
    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    return "positive"


@dataclass
class SentimentEngine:
    """
    Wraps NLTK VADER sentiment analyzer.
    We auto-download VADER lexicon if missing (Fix option 2).
    """
    sia: SentimentIntensityAnalyzer

    @classmethod
    def create(cls) -> "SentimentEngine":
        # Ensure VADER lexicon exists; download if missing
        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            nltk.download("vader_lexicon")

        return cls(sia=SentimentIntensityAnalyzer())

    def vader_compound(self, text: str) -> float:
        """
        Returns VADER compound score in [-1, 1].
        """
        if not text:
            return 0.0
        return float(self.sia.polarity_scores(text)["compound"])


def add_sentiment_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds:
      - rating_polarity: negative/neutral/positive based on stars
      - vader_compound: VADER compound score for English reviews only (lang == "en")
    """
    if df.empty:
        return df

    df = df.copy()

    # star-based polarity (primary dissatisfaction measure)
    df["rating_polarity"] = df["rating"].map(rating_polarity)

    # VADER for English reviews only
    engine = SentimentEngine.create()

    def _vader_or_none(row) -> Optional[float]:
        lang = row.get("lang")
        text = row.get("review_text") or ""
        if lang == "en":
            return engine.vader_compound(text)
        return None

    df["vader_compound"] = df.apply(_vader_or_none, axis=1)
    return df
