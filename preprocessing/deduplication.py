"""
Deduplication for scraped question records.

Two levels:
  - exact_duplicates(): identical normalized text
  - near_duplicates(): high textual overlap via difflib similarity ratio
    (cheap, no heavy embedding dependency — good enough for a pre-filter;
    an embedding-based near-dup pass can be added later using the same
    sentence-embedding model as the retrieval component).
"""

from __future__ import annotations

from difflib import SequenceMatcher

from preprocessing.normalization import normalize_arabic


def exact_duplicates(records: list[dict], text_field: str = "question") -> list[dict]:
    """Return records with exact-duplicate normalized text removed
    (first occurrence kept)."""
    seen: set[str] = set()
    out: list[dict] = []
    for r in records:
        norm = normalize_arabic(r[text_field])
        if norm in seen:
            continue
        seen.add(norm)
        out.append(r)
    return out


def near_duplicates(
    records: list[dict], text_field: str = "question", threshold: float = 0.92
) -> list[dict]:
    """O(n^2) near-duplicate filter using SequenceMatcher ratio. Fine for
    a few thousand records; for 10k+ records replace with an embedding +
    approximate-nearest-neighbor pass (FAISS) for the same reason we use
    FAISS for retrieval — flagging this explicitly rather than silently
    scaling badly."""
    kept: list[dict] = []
    kept_norms: list[str] = []
    for r in records:
        norm = normalize_arabic(r[text_field])
        is_dup = any(SequenceMatcher(None, norm, k).ratio() >= threshold for k in kept_norms)
        if not is_dup:
            kept.append(r)
            kept_norms.append(norm)
    return kept
