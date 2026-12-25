"""
FastAPI backend for the Arabic medical question classification + retrieval demo.

Runs entirely on the SYNTHETIC PLACEHOLDER dataset + TF-IDF models right
now (real, working, testable). Swapping in the real transformer model
(models/transformer_best/) and SentenceTransformerRetrieval only requires
changing the two model-loading blocks below — the endpoint contracts stay
identical, matching the API design in the project brief.

Run:
    pip install fastapi uvicorn
    uvicorn api.app:app --reload --port 8000
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.external.synthetic_placeholder_data import SYNTHETIC_PLACEHOLDER_DATA
from preprocessing.normalization import normalize_arabic
from src.confidence import apply_confidence_gate, is_probably_out_of_domain
from src.retrieval import TfidfRetrieval

MODELS_DIR = PROJECT_ROOT / "models"

app = FastAPI(title="Arabic Medical Question Classification API", version="0.1.0-demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this before any real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load models (currently: TF-IDF baseline + TF-IDF retrieval) ----------
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
clf = joblib.load(MODELS_DIR / "baseline_logreg.joblib")

_retrieval_questions = [r["question"] for r in SYNTHETIC_PLACEHOLDER_DATA]
_retrieval_meta = [{"category": r["category"], "answer": r["answer"]} for r in SYNTHETIC_PLACEHOLDER_DATA]
retriever = TfidfRetrieval(_retrieval_questions, _retrieval_meta)

MODEL_INFO = {
    "model_name": "TF-IDF + Logistic Regression (DEMO baseline — not the target transformer model)",
    "num_classes": len(clf.classes_),
    "trained_on": "synthetic placeholder dataset (40 rows) — NOT real AlTibbi data",
    "trained_at": datetime.now(timezone.utc).isoformat() + "Z",
    "status": "demo-only, replace with models/transformer_best once real data + training is done",
}


class PredictRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class PredictionItem(BaseModel):
    label: str
    probability: float


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    top_predictions: list[PredictionItem]
    uncertain: bool
    disclaimer: str = (
        "This is an NLP classification research prototype, NOT a medical "
        "diagnosis system. It does not provide medical advice."
    )


class SimilarRequest(BaseModel):
    question: str
    k: int = 3


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    api_key: str | None = None


class ChatResponse(BaseModel):
    answer: str
    category: str
    confidence: float
    matched_question: str
    similar_questions: list[dict]
    uncertain: bool
    disclaimer: str = (
        "هذا نموذج بحثي بالذكاء الاصطناعي وليس نظام تشخيص طبي. "
        "لا يقدّم استشارة أو نصيحة طبية. يرجى مراجعة طبيب مختص."
    )


@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat() + "Z"}


@app.get("/categories")
def categories():
    return {"categories": sorted(clf.classes_.tolist())}


@app.get("/model-info")
def model_info():
    return MODEL_INFO


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Conversational Q&A endpoint: takes a patient question, classifies it,
    retrieves the best matching Q&A from the knowledge base, and uses RAG
    (via Gemini) to generate a comprehensive answer if possible.
    """
    # 1) Classify the question
    norm = normalize_arabic(req.question)
    vec = vectorizer.transform([norm])
    probs = clf.predict_proba(vec)[0]
    ranked = sorted(zip(clf.classes_, probs), key=lambda x: -x[1])
    top_label, top_conf = ranked[0]

    gated = apply_confidence_gate(top_label, float(top_conf))
    ood_hint = is_probably_out_of_domain(req.question)
    is_uncertain = gated["gated"] or ood_hint

    # 2) Retrieve the most similar Q&A pair(s) from the knowledge base
    similar_results = retriever.query(req.question, k=5)

    # 3) Generate comprehensive RAG answer
    from src.rag_engine import generate_answer
    
    if ood_hint:
        answer_text = (
            "يبدو أن سؤالك خارج النطاق الطبي. هذا النظام مخصص للأسئلة الطبية فقط. "
            "يرجى طرح سؤال يتعلق بالصحة أو الطب."
        )
        category = "غير محدد"
    else:
        rag_response = generate_answer(req.question, similar_results, api_key=req.api_key)
        answer_text = rag_response["answer"]
        category = top_label

    matched_q = similar_results[0]["question"] if similar_results else ""

    return ChatResponse(
        answer=answer_text,
        category=category,
        confidence=round(float(top_conf), 4),
        matched_question=matched_q,
        similar_questions=similar_results[1:4] if len(similar_results) > 1 else [],
        uncertain=is_uncertain,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    norm = normalize_arabic(req.question)
    vec = vectorizer.transform([norm])
    probs = clf.predict_proba(vec)[0]

    ranked = sorted(zip(clf.classes_, probs), key=lambda x: -x[1])
    top3 = [PredictionItem(label=label, probability=round(float(p), 4)) for label, p in ranked[:3]]

    top_label, top_conf = ranked[0]
    gated = apply_confidence_gate(top_label, float(top_conf))
    ood_hint = is_probably_out_of_domain(req.question)

    return PredictResponse(
        prediction="Uncertain / Needs Review" if ood_hint else gated["prediction"],
        confidence=round(float(top_conf), 4),
        top_predictions=top3,
        uncertain=gated["gated"] or ood_hint,
    )


@app.post("/similar")
def similar(req: SimilarRequest):
    results = retriever.query(req.question, k=req.k)
    return {
        "query": req.question,
        "results": results,
        "note": "Retrieved historical questions/answers are informational, not medical advice.",
    }


# Temporary check page: shows why Gemini fails. Delete once answers work.
@app.get("/gemini-check")
def gemini_check():
    import os
    import urllib.error
    from src.rag_engine import GEMINI_MODEL, _ask_gemini

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    result = {"key_found": bool(key), "model": GEMINI_MODEL}
    if not key:
        return result
    try:
        _ask_gemini("Reply with the word OK", key)
        result["gemini"] = "working"
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace").replace(key, "***")
        result["gemini"] = f"HTTP {e.code}: {detail[:500]}"
    except Exception as e:
        result["gemini"] = f"{type(e).__name__}: {e}".replace(key, "***")
    return result


# Serve the static demo frontend at /
frontend_dir = PROJECT_ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
