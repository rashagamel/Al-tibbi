# Arabic Medical Question Classification (AlTibbi) — Project Status

## What's real vs. placeholder right now

| Component | Status |
|---|---|
| Website investigation (robots.txt, URL structure, categories) | **Real** — verified against live altibbi.com |
| Scraper (`scraping/`) | **Real code, not yet run** — needs to run on your machine (sandbox can't reach altibbi.com) |
| Category volume discovery script | **Real code, not yet run** — run this to pick your final category set |
| Arabic normalization (`preprocessing/`) | **Real, general-purpose** — not data-dependent |
| Deduplication (`preprocessing/deduplication.py`) | **Real, general-purpose** |
| TF-IDF + Logistic Regression baseline | **Real, actually trained and evaluated** — but only on 40 synthetic rows, so its 33% accuracy is a pipeline sanity check, not a benchmark |
| TF-IDF retrieval | **Real, actually tested via API** |
| FastAPI backend (`api/app.py`) | **Real, actually running, all endpoints tested with curl** |
| Frontend demo (`frontend/index.html`) | **Real, RTL, wired to the live API** |
| Transformer fine-tuning script (`src/train_transformer.py`) | **Written, NOT executed** — needs huggingface.co access + real data, neither available in this sandbox |
| Sentence-transformers + FAISS retrieval | **Written, NOT executed** — same reason |
| Docker packaging | **Real, Dockerfile builds the working demo (TF-IDF path)** |

## The synthetic placeholder dataset

`data/external/synthetic_placeholder_data.py` contains 40 hand-written Arabic
question/answer pairs across 8 categories. This exists **only** to let the
full pipeline (cleaning → baseline → retrieval → API → frontend) run and be
demoed today. **It is not real AlTibbi data and must not be used for any
real metric, claim, or shipped product.**

## What you need to do to make this real

1. Run `scraping/scraper.py --probe-only` on your machine, fix any selector
   mismatches in `parser.py` based on the dumped HTML.
2. Run `scraping/discover_category_counts.py` to see real per-category
   volumes, and pick your final 10-20 categories based on that (not on the
   candidate list in `config.py`, which is unverified).
3. Run the full scraper, then build out the `preprocessing` → `data/processed/{train,val,test}.jsonl`
   pipeline (dedup, normalization, stratified split) — the dedup/normalization
   modules are ready, the orchestration script that ties them together for a
   full corpus still needs to be written once real data volume is known.
4. Run `src/train_baseline.py` again pointed at real data — its numbers
   become real and reportable.
5. Run `src/train_transformer.py` in an environment with GPU + internet
   access — this is untested code, budget time to debug it against real
   data shapes.
6. Swap `TfidfRetrieval` for `SentenceTransformerRetrieval` in `api/app.py`
   once you have a real embedding model.
7. Re-derive the confidence threshold in `src/confidence.py` from real
   validation data instead of the current placeholder 0.35.

## Running the demo today

```bash
pip install -r requirements.txt
python src/train_baseline.py          # trains + saves the TF-IDF demo model
uvicorn api.app:app --reload --port 8000
# open http://127.0.0.1:8000 in your browser
```

Or via Docker:
```bash
docker compose up --build
```

## API endpoints (all tested)

- `GET /health`
- `GET /categories`
- `GET /model-info`
- `POST /predict {"question": "..."}`
- `POST /similar {"question": "...", "k": 3}`
  
