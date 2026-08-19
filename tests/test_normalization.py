"""Tests for preprocessing/normalization.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.normalization import light_clean, normalize_arabic, question_length_stats


def test_light_clean_strips_urls():
    text = "ما سبب الصداع؟ راجع https://example.com للمزيد"
    result = light_clean(text)
    assert "http" not in result


def test_light_clean_collapses_whitespace():
    text = "ما   سبب    الصداع؟"
    result = light_clean(text)
    assert "  " not in result


def test_light_clean_empty_string():
    assert light_clean("") == ""
    assert light_clean(None) == ""


def test_normalize_arabic_removes_diacritics():
    text = "مَا سَبَبُ الصُّدَاعِ"
    result = normalize_arabic(text)
    # no diacritic marks should remain
    assert "\u064E" not in result and "\u064F" not in result


def test_normalize_arabic_normalizes_alef_variants():
    assert normalize_arabic("أسباب") == normalize_arabic("اسباب")
    assert normalize_arabic("إسهال") == normalize_arabic("اسهال")


def test_normalize_arabic_removes_tatweel():
    text = "طـــويل"
    result = normalize_arabic(text)
    assert "\u0640" not in result


def test_normalize_arabic_collapses_repeated_chars():
    text = "جدااااا"
    result = normalize_arabic(text)
    assert "اااا" not in result


def test_question_length_stats():
    stats = question_length_stats("ما سبب الصداع")
    assert stats["word_len"] == 3
    assert stats["char_len"] == len("ما سبب الصداع")
