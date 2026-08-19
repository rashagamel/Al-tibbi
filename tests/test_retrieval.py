"""Tests for src/retrieval.py (TfidfRetrieval only — SentenceTransformerRetrieval
requires huggingface.co access and is not testable in this environment)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval import TfidfRetrieval


SAMPLE_QUESTIONS = [
    "ما أسباب تساقط الشعر عند النساء؟",
    "ما علاج حب الشباب؟",
    "ما أعراض ارتفاع ضغط الدم؟",
]
SAMPLE_META = [
    {"category": "Dermatology"},
    {"category": "Dermatology"},
    {"category": "Cardiology"},
]


def test_retrieval_returns_results_for_similar_query():
    retriever = TfidfRetrieval(SAMPLE_QUESTIONS, SAMPLE_META)
    results = retriever.query("لماذا يتساقط الشعر؟", k=2)
    assert len(results) >= 1
    assert results[0]["category"] == "Dermatology"


def test_retrieval_respects_k():
    retriever = TfidfRetrieval(SAMPLE_QUESTIONS, SAMPLE_META)
    results = retriever.query("ما أسباب تساقط الشعر؟", k=1)
    assert len(results) <= 1


def test_retrieval_scores_are_descending():
    retriever = TfidfRetrieval(SAMPLE_QUESTIONS, SAMPLE_META)
    results = retriever.query("ما أسباب تساقط الشعر عند النساء", k=3)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_retrieval_mismatched_lengths_raises():
    try:
        TfidfRetrieval(["q1", "q2"], [{"category": "A"}])
        assert False, "expected AssertionError for mismatched lengths"
    except AssertionError:
        pass
