"""Shared multilingual text preprocessing and script detection utilities.

Used identically by the data preparation notebook, model training pipeline,
and FastAPI inference service to guarantee train/serving consistency.
"""

from __future__ import annotations

import html
import re
from typing import Optional

EMOJI_RANGE = "\U0001F300-\U0001FAFF\u2600-\u27BF"

# Deterministic Booking.com rating prefixes in HARD (data leakage if kept)
HARD_AUTO_LABELS = frozenset({
    "مخيب للأمل",
    "ضعيف",
    "ضعيف جداً",
    "جيد",
    "جيد جداً",
    "رائع",
    "ممتاز",
    "استثنائي",
})

_RE_HTML = re.compile(r"<[^>]+>")
_RE_URLS_MENTIONS = re.compile(r"https?://\S+|www\.\S+|@\w+")
_RE_TASHKEEL_TATWEEL = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_RE_ALEF = re.compile(r"[أإآٱ]")
_RE_REPEAT = re.compile(r"(\D)\1{2,}")
_RE_LONE_DIGITS = re.compile(r"\b\d+\b")
_RE_EMOJI_MODIFIERS = re.compile(r"[\uFE0F\u200D\U0001F3FB-\U0001F3FF]")
_RE_TOKENIZE_PUNCT = re.compile(f"([{EMOJI_RANGE}!?])")
_RE_KEEP_CHARS = re.compile(f"[^\\w\\s!?{EMOJI_RANGE}]|_")
_RE_ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")
_RE_LATIN_LETTERS = re.compile(r"[a-zA-ZÀ-ÿ]")


def strip_hard_auto_label(text: str) -> tuple[str, bool]:
    """Remove Booking.com rating prefix from HARD reviews to prevent label leakage."""
    s = str(text)
    first = s.split(".", 1)[0].strip()
    if first in HARD_AUTO_LABELS:
        rest = s.split(".", 1)[1].strip() if "." in s else ""
        return rest, True
    return s, False


def clean_text(text: Optional[str]) -> str:
    """Normalize Arabic, Darija/Arabizi, French, and English review text.

    Preserves negations ('not', 'pas', 'ماشي', etc.), emojis, '!' and '?',
    and Arabizi internal digits (e.g. '3jbni', '9bih').
    """
    if text is None:
        return ""
    s = html.unescape(str(text)).lower()
    s = _RE_HTML.sub(" ", s)
    s = _RE_URLS_MENTIONS.sub(" ", s)
    s = _RE_TASHKEEL_TATWEEL.sub("", s)
    s = _RE_ALEF.sub("ا", s).replace("ى", "ي").replace("ة", "ه")
    s = (
        s.replace("’", "'")
        .replace("؟", "?")
        .replace("won't", "will not")
        .replace("can't", "can not")
        .replace("n't", " not")
    )
    s = _RE_REPEAT.sub(r"\1\1", s)
    s = _RE_LONE_DIGITS.sub(" ", s)
    s = _RE_EMOJI_MODIFIERS.sub("", s)
    s = _RE_TOKENIZE_PUNCT.sub(r" \1 ", s)
    s = _RE_KEEP_CHARS.sub(" ", s)
    return " ".join(s.split())


def detect_script(text: Optional[str]) -> str:
    """Detect whether text primarily uses Arabic script, Latin script, or other."""
    s = str(text or "")
    arabic = len(_RE_ARABIC_LETTERS.findall(s))
    latin = len(_RE_LATIN_LETTERS.findall(s))
    if arabic == 0 and latin == 0:
        return "other"
    return "arabic" if arabic >= latin else "latin"


def format_glassdoor_review(
    headline: Optional[str], pros: Optional[str], cons: Optional[str]
) -> str:
    """Combine Glassdoor headline, pros, and cons into a single review text."""
    parts = []
    for part in (headline, pros, cons):
        if part is None:
            continue
        cleaned = str(part).strip()
        if cleaned and cleaned.lower() != "nan":
            parts.append(cleaned)
    return ". ".join(parts)
