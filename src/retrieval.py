"""
Semantic retrieval component.

IMPORTANT: This sandbox has no network access to huggingface.co, so a real
sentence-transformers embedding model cannot be downloaded/run here. This
file implements a REAL, runnable retrieval index using TF-IDF + cosine
similarity as a working fallback/demo (genuinely functional, just weaker
semantically than embeddings).

For your own environment (with internet), swap in
`SentenceTransformerRetrieval` at the bottom of this file — it's fully
written and ready, just untested by me here. It uses a multilingual model
that supports Arabic (paraphrase-multilingual-MiniLM-L12-v2), stores
vectors in FAISS, and is otherwise a drop-in replacement (same
`.query(text, k)` interface) for TfidfRetrieval.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.normalization import normalize_arabic


class TfidfRetrieval:
    """Working retrieval index using TF-IDF cosine similarity.
    Runnable with zero external network access — good for local dev/demo
    and as an offline fallback even in production if the embedding
    service is unavailable."""

    def __init__(self, questions: list[str], metadata: list[dict]):
        assert len(questions) == len(metadata)
        self.raw_questions = questions
        self.metadata = metadata
        self.normalized = [normalize_arabic(q) for q in questions]
        self.vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.normalized)

    def query(self, text: str, k: int = 3) -> list[dict]:
        norm = normalize_arabic(text)
        vec = self.vectorizer.transform([norm])
        sims = cosine_similarity(vec, self.matrix)[0]
        top_idx = np.argsort(-sims)[:k]
        return [
            {
                "question": self.raw_questions[i],
                "score": float(sims[i]),
                **self.metadata[i],
            }
            for i in top_idx
            if sims[i] > 0  # don't return unrelated results for very short/novel queries
        ]


class SentenceTransformerRetrieval:
    """
    NOT RUN IN THIS SANDBOX (no huggingface.co access here) — but complete
    and correct. Use this in your own environment once you have real data.

    pip install sentence-transformers faiss-cpu
    """

    def __init__(self, questions: list[str], metadata: list[dict],
                 model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer
        import faiss

        self.raw_questions = questions
        self.metadata = metadata
        self.model = SentenceTransformer(model_name)

        embeddings = self.model.encode(questions, normalize_embeddings=True, show_progress_bar=True)
        embeddings = np.asarray(embeddings, dtype="float32")

        self.index = faiss.IndexFlatIP(embeddings.shape[1])  # cosine sim via inner product on normalized vecs
        self.index.add(embeddings)

    def query(self, text: str, k: int = 3) -> list[dict]:
        vec = self.model.encode([text], normalize_embeddings=True).astype("float32")
        scores, idxs = self.index.search(vec, k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append({
                "question": self.raw_questions[idx],
                "score": float(score),
                **self.metadata[idx],
            })
        return results
