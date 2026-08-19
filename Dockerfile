FROM python:3.11-slim

WORKDIR /app

# Only install what the DEMO (TF-IDF + API + frontend) needs by default,
# to keep the image small and buildable without a GPU. Add the transformer
# extras (transformers, torch, sentence-transformers, faiss-cpu) to this
# install step once you're baking a real trained model into the image.
COPY requirements.txt .
RUN pip install --no-cache-dir \
    requests==2.32.3 beautifulsoup4==4.12.3 lxml==5.3.0 \
    scikit-learn==1.5.2 joblib==1.4.2 numpy==1.26.4 \
    fastapi==0.115.0 "uvicorn[standard]==0.30.6" pydantic==2.9.2

COPY . .

# Train the demo baseline at build time so models/ is populated.
# Replace with `COPY models/ models/` (real trained artifacts) once you
# have a real transformer model checked into the build context instead.
RUN python src/train_baseline.py

EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
