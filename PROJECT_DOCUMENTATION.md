# طبيبك الذكي (Smart Doctor) - Medical AI Assistant

## 📌 Project Overview
**"طبيبك الذكي"** (Your Smart Doctor) is an intelligent, bilingual (Arabic/English) conversational medical assistant. It acts as a "mini-doctor," designed to answer patients' medical questions comprehensively. Instead of just categorizing a question, the system provides users with potential causes, symptoms to watch out for, and actionable next steps. 

The project leverages a **Retrieval-Augmented Generation (RAG)** architecture, combining a curated medical knowledge base with the powerful reasoning capabilities of the Google Gemini AI model.

---

## ✨ Core Features
1. **Conversational Medical Q&A:** Patients can ask any health-related question in free text (e.g., "What causes hair loss?" or "أعاني من ألم في المعدة بعد الأكل").
2. **Comprehensive Answers (RAG):** Answers go beyond simple definitions, providing:
   - 💡 **Causes & Reasons** behind the symptoms.
   - 🩺 **Accompanying Symptoms** to monitor.
   - 💊 **Actionable Recommendations** and when to visit a doctor urgently.
3. **Bilingual Support:** Automatically detects the language (Arabic or English) and responds in the same language with natural, fluent medical terminology.
4. **Voice Input & Output:** 
   - 🎤 **Speech-to-Text:** Users can speak their questions using their device's microphone.
   - 🔊 **Text-to-Speech:** The assistant can read the medical answers aloud to the user for accessibility.
5. **Medical Knowledge Grounding:** Uses a local vector-based retrieval system (TF-IDF / Sentence Transformers) to fetch verified context from a medical database before generating the final answer, reducing AI hallucinations.
6. **Safety & Disclaimers:** Built-in safeguards gracefully reject non-medical queries and append medical disclaimers to ensure users understand the AI is not a substitute for a real doctor.

---

## 🏗️ System Architecture

The system is built on a **Modular RAG (Retrieval-Augmented Generation) Pipeline**:

1. **User Interface (Frontend)**
   - A modern, responsive web application built with HTML/CSS/JS.
   - Includes microphone integration (Web Speech API) and Text-to-Speech.
   - Supports dynamic configuration of API keys.

2. **Classification & Retrieval (Backend - FastAPI)**
   - **Text Normalization:** Cleans and normalizes Arabic/English text.
   - **Intent & Domain Checking:** Ensures the question is actually medical.
   - **Semantic Search:** Uses a vectorizer to search the `knowledge_base` and retrieve the top 5 most similar historical questions/answers.

3. **Generation Engine (Gemini LLM)**
   - The backend constructs a prompt containing the user's question and the retrieved medical context.
   - The prompt explicitly instructs the LLM to format the response like a doctor (Causes, Symptoms, Actions).
   - Generates a highly accurate, empathetic, and structured response.

---

## 🛠️ Technology Stack
- **Backend Framework:** FastAPI (Python)
- **Machine Learning & NLP:** Scikit-learn (TF-IDF, Logistic Regression)
- **Generative AI:** Google Gemini (via `google-generativeai` SDK)
- **Frontend:** Vanilla HTML5, CSS3 (Modern Glassmorphism/Dark UI), JavaScript
- **Voice APIs:** Browser Native Web Speech API (SpeechRecognition & SpeechSynthesis)
- **Server/Deployment:** Uvicorn

---

## 🚀 How It Works (Step-by-Step)
1. **Input:** The user types or speaks a question.
2. **Retrieval:** The system compares the question against a local dataset of medical Q&As (e.g., AlTibbi data) and retrieves relevant context.
3. **Generation:** The context and the user's question are sent to the Gemini AI model with a strict "Medical Doctor" persona prompt.
4. **Output:** The LLM streams back a structured, bilingual response which is displayed beautifully on the UI. The user can optionally click the speaker icon to listen to it.

---

## 🔮 Future Enhancements
- **Transformer Embeddings:** Upgrading the retrieval engine from TF-IDF to HuggingFace Sentence Transformers (e.g., `paraphrase-multilingual-MiniLM-L12-v2`) for deep semantic understanding.
- **User Accounts & History:** Allowing patients to save their medical profiles (age, gender, chronic conditions) so the AI can provide personalized context-aware answers.
- **Doctor Handoff:** Adding a feature to seamlessly route the conversation and summary to a real human doctor if the AI detects a critical emergency.
