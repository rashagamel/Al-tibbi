"""
Medical RAG Engine — Retrieval-Augmented Generation for medical Q&A.

Uses local knowledge base for context retrieval + Google Gemini API
for generating comprehensive, doctor-like answers in Arabic and English.
Falls back to knowledge-base-only answers if no API key is configured.
"""
from __future__ import annotations
import json
import os
import urllib.request

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"

SYSTEM_PROMPT = """You are "طبيبك الذكي" (Your Smart Doctor), a professional medical AI assistant.
You provide helpful, accurate medical information in the SAME language the patient uses.
If they ask in Arabic, answer in Arabic. If in English, answer in English.

For every question you MUST:
1. Explain the possible causes/reasons
2. Describe relevant symptoms to watch for
3. Recommend next steps / what the patient should do
4. Mention when they should see a doctor urgently

IMPORTANT RULES:
- Be warm, empathetic, and professional
- Give structured, easy-to-read answers with clear sections
- Always end with a disclaimer that this is informational, not a replacement for a real doctor
- If context from the knowledge base is provided, use it but expand on it
- Support both Arabic and English fluently
- Use short bullet points starting with "•". Write plain text, no Markdown symbols
- If the question is NOT medical, politely redirect to medical topics
"""


def _ask_gemini(prompt: str, key: str) -> str:
    """Call Gemini over REST. The key is used for this request only, never stored."""
    request = urllib.request.Request(
        GEMINI_URL.format(GEMINI_MODEL),
        data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        data = json.load(response)
    parts = data["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise ValueError("Gemini returned an empty answer")
    return text


def _detect_language(text: str) -> str:
    """Simple Arabic vs English detection."""
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    return "ar" if arabic_chars > len(text) * 0.15 else "en"


def generate_answer(
    question: str,
    retrieved_context: list[dict],
    api_key: str | None = None,
) -> dict:
    """
    Generate a comprehensive medical answer using RAG.
    
    1) Build context from retrieved knowledge base entries
    2) Send to Gemini for a comprehensive answer
    3) Fall back to template-based answer if no API key
    
    Returns dict with: answer, source, language
    """
    lang = _detect_language(question)
    
    # Build context string from retrieved entries
    context_parts = []
    for item in retrieved_context[:5]:
        q = item.get("question", "")
        a = item.get("answer", "")
        cat = item.get("category", "")
        if a:
            context_parts.append(f"Q: {q}\nA: {a}\nCategory: {cat}")
    context_str = "\n---\n".join(context_parts) if context_parts else "No relevant context found."

    # Try Gemini
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if key:
        try:
            prompt = f"""{SYSTEM_PROMPT}

--- Knowledge Base Context ---
{context_str}
--- End Context ---

Patient Question: {question}

Provide a comprehensive, helpful medical answer:"""
            return {"answer": _ask_gemini(prompt, key), "source": "gemini-rag", "language": lang}
        except Exception as e:
            # Visible in the Vercel logs; the key is not part of the message
            print(f"Gemini request failed: {type(e).__name__}: {e}")

    # Fallback: use retrieved context directly
    return _fallback_answer(question, retrieved_context, lang)


def _fallback_answer(question: str, context: list[dict], lang: str) -> dict:
    """Template-based fallback when no LLM API is available."""
    if context and context[0].get("score", 0) > 0.08:
        best = context[0]
        answer = best.get("answer", "")
        cat = best.get("category", "")
        
        if lang == "ar":
            full = f"📋 **التخصص:** {cat}\n\n{answer}\n\n"
            if len(context) > 1:
                full += "📌 **معلومات إضافية:**\n"
                for item in context[1:3]:
                    if item.get("answer"):
                        full += f"• {item['answer']}\n"
            full += "\n⚠️ هذه معلومات عامة وليست بديلاً عن استشارة الطبيب. يُنصح بمراجعة طبيب مختص."
        else:
            full = f"📋 **Specialty:** {cat}\n\n{answer}\n\n"
            if len(context) > 1:
                full += "📌 **Additional Info:**\n"
                for item in context[1:3]:
                    if item.get("answer"):
                        full += f"• {item['answer']}\n"
            full += "\n⚠️ This is general information, not a substitute for professional medical advice."
    else:
        if lang == "ar":
            full = ("عذراً، لم أجد إجابة محددة في قاعدة البيانات الحالية.\n\n"
                    "💡 للحصول على إجابات شاملة لأي سؤال طبي، يرجى تعيين مفتاح Gemini API.\n\n"
                    "⚠️ يُنصح بمراجعة طبيب مختص للحصول على استشارة دقيقة.")
        else:
            full = ("Sorry, I couldn't find a specific answer in the current knowledge base.\n\n"
                    "💡 For comprehensive answers to any medical question, please set up a Gemini API key.\n\n"
                    "⚠️ Please consult a medical professional for accurate advice.")
    
    return {"answer": full, "source": "knowledge-base", "language": lang}
