from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple
import pandas as pd


# --- Keyword codebook (edit freely for your thesis appendix) ---
ADOPTION_PATTERNS = [
    r"\b(register|registration|sign up|signup|create account|activate)\b",
    r"\b(can't login|cannot login|login fail|log in fail|unable to login)\b",
    r"\b(otp|verification code|sms code|verify)\b",
    r"\b(first time|new user|new account)\b",
    r"\b(can't open|cannot open|won't open|install)\b",
]

RETENTION_PATTERNS = [
    r"\b(after update|since update|new update)\b",
    r"\b(crash|crashes|crashing|bug|glitch)\b",
    r"\b(slow|lag|loading|hang|freeze)\b",
    r"\b(failed transfer|transfer fail|transaction failed|can't transfer)\b",
    r"\b(customer support|support bad|no response|unhelpful)\b",
    r"\b(security|unsafe|hacked|fraud)\b",
]

# Optional Khmer patterns (basic examples — extend with real Khmer keywords)
KHMER_ADOPTION_PATTERNS = [
    r"OTP",
    r"ចូល",        # login-like indicator (generic)
    r"ចុះឈ្មោះ",    # register
]

KHMER_RETENTION_PATTERNS = [
    r"អាប់ដេត",     # update
    r"យឺត",         # slow
    r"បរាជ័យ",       # fail
]


def _match_any(patterns: List[str], text: str) -> bool:
    text = text or ""
    for p in patterns:
        if re.search(p, text, flags=re.IGNORECASE):
            return True
    return False


def classify_adoption_retention(text: str, lang: str) -> Tuple[int, int]:
    """
    Returns:
      APP (adoption pain point) 0/1
      RPP (retention pain point) 0/1
    """
    if lang == "km":
        app = 1 if _match_any(KHMER_ADOPTION_PATTERNS, text) else 0
        rpp = 1 if _match_any(KHMER_RETENTION_PATTERNS, text) else 0
    else:
        app = 1 if _match_any(ADOPTION_PATTERNS, text) else 0
        rpp = 1 if _match_any(RETENTION_PATTERNS, text) else 0

    return app, rpp


def apply_painpoint_labels(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy()
    labels = df.apply(
        lambda r: classify_adoption_retention(r["review_text"], r["lang"]),
        axis=1,
        result_type="expand",
    )
    labels.columns = ["APP", "RPP"]

    df = pd.concat([df, labels], axis=1)

    # if neither matched, label as "other"
    def bucket(row) -> str:
        if row["APP"] == 1 and row["RPP"] == 1:
            return "mixed"
        if row["APP"] == 1:
            return "adoption"
        if row["RPP"] == 1:
            return "retention"
        return "other"

    df["painpoint_bucket"] = df.apply(bucket, axis=1)
    return df
