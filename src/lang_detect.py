from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 42


def contains_khmer(text: str) -> bool:
    """
    Khmer Unicode block: 0x1780..0x17FF
    """
    for ch in text:
        o = ord(ch)
        if 0x1780 <= o <= 0x17FF:
            return True
    return False


def safe_langdetect(text: str) -> Optional[str]:
    try:
        return detect(text)
    except Exception:
        return None


def detect_language(text: str) -> str:
    """
    Priority:
    1) Khmer Unicode -> "km"
    2) langdetect -> e.g., "en"
    3) fallback -> "unknown"
    """
    if not text:
        return "unknown"
    if contains_khmer(text):
        return "km"
    lang = safe_langdetect(text)
    return lang or "unknown"
