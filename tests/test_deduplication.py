"""Tests for preprocessing/deduplication.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.deduplication import exact_duplicates, near_duplicates


def test_exact_duplicates_removes_identical():
    records = [
        {"question": "ما سبب الصداع؟"},
        {"question": "ما سبب الصداع؟"},
        {"question": "ما سبب الحمى؟"},
    ]
    result = exact_duplicates(records)
    assert len(result) == 2


def test_exact_duplicates_ignores_diacritic_differences():
    records = [
        {"question": "مَا سَبَبُ الصُّدَاعِ"},
        {"question": "ما سبب الصداع"},
    ]
    result = exact_duplicates(records)
    # normalized forms are identical, so this should collapse to 1
    assert len(result) == 1


def test_exact_duplicates_empty_input():
    assert exact_duplicates([]) == []


def test_near_duplicates_catches_paraphrases():
    records = [
        {"question": "ما أسباب تساقط الشعر عند النساء"},
        {"question": "ما هي أسباب تساقط الشعر عند النساء"},
        {"question": "ما علاج ألم الظهر"},
    ]
    result = near_duplicates(records, threshold=0.85)
    assert len(result) == 2  # the two hair-loss paraphrases collapse to one


def test_near_duplicates_keeps_distinct_questions():
    records = [
        {"question": "ما سبب الصداع"},
        {"question": "ما علاج الكحة"},
        {"question": "كيف أخفض الحرارة"},
    ]
    result = near_duplicates(records)
    assert len(result) == 3
