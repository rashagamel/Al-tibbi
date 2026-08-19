"""
Arabic text normalization for the medical question classifier.

Implements two levels, per the project brief:
  - light_clean():   Version A — minimal, safe cleanup only
  - normalize_arabic(): Version B — stronger Arabic-specific normalization

Both are exposed separately so 04_baseline_models / 05_transformer_training
notebooks can empirically compare A vs B rather than assuming B is better.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic diacritics (tashkeel) range
_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
_TATWEEL = re.compile(r"\u0640")
_URL_RE = re.compile(r"http\S+|www\.\S+")
_MULTI_WS = re.compile(r"\s+")
_REPEATED_CHAR = re.compile(r"(.)\1{2,}")  # 3+ repeats -> collapse to 1


def light_clean(text: str) -> str:
    """Version A: minimal cleanup that shouldn't remove real signal.
    Unicode NFC normalize, strip URLs, collapse whitespace, strip leading/
    trailing punctuation noise. Keeps diacritics, keeps stopwords."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _URL_RE.sub(" ", text)
    text = _MULTI_WS.sub(" ", text).strip()
    return text


def normalize_arabic(text: str) -> str:
    """Version B: stronger Arabic normalization.
    - removes tashkeel (diacritics)
    - removes tatweel (kashida elongation)
    - normalizes alef variants (أ إ آ -> ا)
    - normalizes ة -> ه is intentionally NOT applied (changes meaning too
      often in medical terms) — only normalize ى -> ي and hamza forms.
    - collapses runs of 3+ repeated characters (e.g. "جدااااا" -> "جدا")
    - strips URLs, collapses whitespace

    Caution: this is intentionally NOT doing stemming or stopword removal.
    For Transformer models, subword tokenizers already handle morphological
    variation, and aggressive stemming/stopword removal can strip
    grammatical cues (negation, question words) the model relies on. Only
    apply stemming/stopwords for the classical TF-IDF baselines if an
    experiment shows it helps — do not assume it does.
    """
    if not text:
        return ""
    text = light_clean(text)
    text = _ARABIC_DIACRITICS.sub("", text)
    text = _TATWEEL.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ئ", "ي", text)
    text = _REPEATED_CHAR.sub(r"\1", text)
    text = _MULTI_WS.sub(" ", text).strip()
    return text


def question_length_stats(text: str) -> dict:
    """Character and word length — used for EDA and quality filtering."""
    words = text.split()
    return {"char_len": len(text), "word_len": len(words)}
