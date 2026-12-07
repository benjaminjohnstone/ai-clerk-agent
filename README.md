# ai-clerk-agent

Question answering over local council documents (minutes, agendas, policies, budgets), with every answer tied back to the exact section it came from.

This repository is the retrieval and LLM core of a production system that answers questions from UK parish and town council PDFs. The scraping, auth and web layers have been left out. What is here is the part that turns a pile of PDFs into grounded, cited answers, plus a small fictional dataset so you can run it end to end.

## How it works

```
PDF / DOCX / XLSX
   │  extract text (PyMuPDF, OCR fallback via Tesseract)
   ▼
documents ── categorise (rule-based, 12 document types)
   │
   ▼
sections ── chunk by structure: minute items (TC131, Item 7, Min 23/24…),
   │        headings for reports and policies, sliding window otherwise
   │
   ├── embeddings_index   Gemini embeddings, 768-d, pgvector HNSW
   ├── section_text_tsv   Postgres full-text search, GIN index
   └── intelligence       Gemini-extracted decisions, actions, entities,
                          amounts and dates, stored as rows
   ▼
question
   │  query router (Gemini, JSON schema): lookup / aggregate / reasoning / hybrid
   │
   ├── structured search  SQL over the intelligence tables ("how many grants…")
   └── hybrid search      vector + full-text → reciprocal rank fusion (k=60)
                          → cross-encoder rerank → per-document cap
                          → neighbouring-section expansion
   ▼
answer generation (Gemini, JSON schema) → answer + numbered citations, or a refusal
```

The chunker does a lot of the work. Council minutes are numbered by item, so splitting on those references keeps each decision in one chunk and lets a citation say "item TC134" rather than "page 3". Reports and policies are split on their headings, and everything else falls back to a paragraph-aware sliding window.

Retrieval runs both searches because each misses things the other catches. Vector search finds paraphrases, and full-text search finds exact names, codes and amounts. The two ranked lists are merged with reciprocal rank fusion, so their very different score scales never need to be compared. A cross-encoder (`ms-marco-MiniLM-L-6-v2`, runs on CPU) then reorders the top candidates. A cap of three hits per document stops one long set of minutes from filling the whole context.

Some questions are really database queries, such as "how many grants has the council made this year?". The router spots these and answers them from the extracted intelligence tables with plain SQL, instead of hoping the right chunks get retrieved.

## Keeping answers grounded

- The model only sees the retrieved sections, numbered, and must cite them as `[N]`.
- If no section passes the rerank relevance threshold, the system refuses before calling the LLM.
- The answer schema includes a `refused` flag and a self-reported confidence. Below 0.4 the answer is turned into a refusal.
- Citations are resolved back to real section rows (document, date, item reference, snippet). The model never writes them freehand.
- `python main.py eval` runs a question set with expected keywords, expected section references and expected refusals, so retrieval or prompt changes can be checked against a baseline.

## Running it

You need Python 3.10+, Docker and a Gemini API key.

```bash
docker compose up -d                 # Postgres 16 + pgvector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # add GEMINI_API_KEY

python scripts/make_sample_docs.py   # writes 4 fictional PDFs to data/pdfs/
python main.py init-db
python main.py ingest --folder data/pdfs --council-code DEMO --council-name "Millbrook Town Council"
python main.py categorise
python main.py chunk
python main.py embed
python main.py extract-section-intelligence --council DEMO   # optional: enables structured queries

python main.py query --question "What grant did the council approve for Citizens Advice?"
python main.py search --query "Market House roof repairs"
python main.py eval
```

The sample council, people and figures are made up.

## Tests

```bash
pytest
```

The unit tests mock Gemini and the database, so they run offline. They cover chunk boundary detection, categorisation, embedding input construction, rank fusion and diversity, the router's plan validation, prompt construction, refusal paths and the eval harness.

## Layout

```
processor/   text extraction, cleaning, categorisation, chunking, Gemini intelligence extraction
retrieval/   embeddings, vector + keyword search, hybrid fusion, reranker, router,
             structured search, answer generation, eval
database/    SQLAlchemy models (pgvector column, intelligence tables) and schema setup
scripts/     sample data generator
tests/       unit tests and the eval question set
```

## Stack

Python, PostgreSQL 16 with pgvector, SQLAlchemy, Google Gemini (generation and embeddings), sentence-transformers (cross-encoder reranking), PyMuPDF and Tesseract, pytest.
