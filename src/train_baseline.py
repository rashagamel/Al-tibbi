"""
Baseline classifier: TF-IDF + Logistic Regression.

This is REAL, runnable code trained on the SYNTHETIC PLACEHOLDER dataset
(40 examples, 8 classes) just to prove the pipeline works end-to-end. The
metrics it prints are real outputs of this run, but they are NOT
meaningful performance numbers for the real product — 5 examples/class is
far too small to mean anything statistically. Do not quote these numbers
anywhere as if they were results on real AlTibbi data.

Once you have real scraped + cleaned data (data/processed/train.jsonl
etc.), point DATA_SOURCE at that instead and this script's metrics become
real and reportable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.external.synthetic_placeholder_data import SYNTHETIC_PLACEHOLDER_DATA, CATEGORIES
from preprocessing.normalization import normalize_arabic

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def load_data() -> tuple[list[str], list[str]]:
    """Swap this function's body to load data/processed/*.jsonl once real
    scraped data exists — everything downstream stays the same."""
    questions = [normalize_arabic(r["question"]) for r in SYNTHETIC_PLACEHOLDER_DATA]
    labels = [r["category"] for r in SYNTHETIC_PLACEHOLDER_DATA]
    return questions, labels


def train() -> dict:
    questions, labels = load_data()

    # Tiny dataset: stratified split still works with 8 classes x 5 each,
    # but with test_size this small, treat results as a pipeline sanity
    # check only, never as a real accuracy claim.
    X_train, X_test, y_train, y_test = train_test_split(
        questions, labels, test_size=0.3, random_state=42, stratify=labels
    )

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(clf, MODELS_DIR / "baseline_logreg.joblib")
    (MODELS_DIR / "categories.json").write_text(
        json.dumps(CATEGORIES, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== REAL classification_report on SYNTHETIC PLACEHOLDER holdout (n=%d) ===" % len(y_test))
    print(classification_report(y_test, y_pred, zero_division=0))
    print("NOTE: this is a pipeline sanity check on 40 hand-written rows, not a real benchmark.")

    return report


if __name__ == "__main__":
    train()
