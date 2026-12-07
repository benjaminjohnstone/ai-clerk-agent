# ai-clerk-agent

Grounded question answering over local council documents, with every answer cited back to the section it came from.

Council minutes, agendas, policies and budgets are long, inconsistently formatted PDFs, and the answer to a simple question ("what grant did the council approve?") is usually buried in one numbered item. This project turns a folder of those documents into a searchable index and answers questions from it, citing the exact document and item. When the sources don't support an answer, it refuses instead of guessing.

## Key features

- **Text extraction** from PDF, DOCX and XLSX, with OCR fallback (Tesseract) for scanned pages
- **Rule-based categorisation** into 12 document types (minutes, agendas, policies, budgets and precepts, and so on)
- **Structure-aware chunking**: minutes split on item references (`TC131`, `Item 7`, `Min 23/24`, …), reports and policies split on headings, a paragraph-aware sliding window for everything else
- **Hybrid retrieval**: pgvector cosine search (HNSW) plus Postgres full-text search, merged with reciprocal rank fusion
- **Cross-encoder reranking** (`ms-marco-MiniLM-L-6-v2`, runs on CPU), a per-document hit cap for diversity, and neighbouring-section expansion for context
- **Query router**: Gemini classifies each question as lookup, aggregate, reasoning or hybrid. Lookups and aggregates run as SQL over extracted intelligence tables.
- **Intelligence extraction**: Gemini pulls decisions, actions, entities, amounts and dates out of each section into structured tables
- **Grounded answers**: numbered source citations, refusal when no source passes the relevance threshold, and refusal when the model reports low confidence
- **Eval harness**: a question set with expected keywords, section references and refusals, to catch regressions

## Tech stack

Python 3.10+, PostgreSQL 16 with pgvector, SQLAlchemy, Google Gemini (generation and embeddings), sentence-transformers, PyMuPDF, Tesseract, pytest, Docker Compose.

## Setup

**Requirements:** Python 3.10+, Docker, a Google Gemini API key. Tesseract is only needed for scanned PDFs.

```bash
git clone https://github.com/benjaminjohnstone/ai-clerk-agent.git
cd ai-clerk-agent

docker compose up -d                  # Postgres 16 + pgvector on localhost:5432

python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                  # then fill in the values
```

Environment variables (see [`.env.example`](.env.example)):

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Postgres connection string. The example value matches `docker-compose.yml`. |
| `GEMINI_API_KEY` | Your Gemini API key (required for embeddings, routing and answers) |
| `GEMINI_LLM_MODEL` | Generation model |
| `GEMINI_EMBEDDING_MODEL` | Embedding model (vectors are stored at 768 dimensions) |
| `OCR_TEXT_THRESHOLD` | Average characters per page below which OCR is used |
| `LOG_LEVEL` | Logging level |

## Usage

The repo includes a script that generates four fictional council documents (minutes, an agenda, a policy and a budget). All names and figures in them are made up.

```bash
python scripts/make_sample_docs.py
python main.py init-db
python main.py ingest --folder data/pdfs --council-code DEMO --council-name "Millbrook Town Council"
python main.py categorise
python main.py chunk
python main.py embed
python main.py extract-section-intelligence --council DEMO   # optional: enables structured queries

python main.py query --question "What grant did the council approve for Citizens Advice?"
```

Example output (wording, confidence and counts vary between runs):

```
ANSWER (confidence=0.95):
  The council awarded a grant of £150 to Millbrook Citizens Advice [1].

CITATIONS:
  [1] Millbrook Town Council — Full Council Minutes 16 March 2026 (item TC134)
      "TC134 Grant applications The council considered an application from Millbrook Citizens Advice for help with running costs..."

(12 sections retrieved)
```

Other commands: `search` (ranked sections with fusion and rerank scores, no answer generation), `extract-intelligence` (document-level summaries) and `eval` (runs `tests/eval_questions.json`). Run `python main.py --help` for all options.

## Project structure

```
main.py                 CLI entry point
config.py               Settings loaded from .env
database/               SQLAlchemy models (incl. pgvector column) and schema/index setup
processor/              Extraction, cleaning, categorisation, chunking, Gemini intelligence extraction
retrieval/              Embeddings, vector + keyword search, hybrid fusion, reranker,
                        query router, structured search, answer generation, eval
scripts/                Sample document generator
tests/                  Unit tests and the eval question set
docker-compose.yml      Local Postgres + pgvector
```

## Running tests

```bash
pytest
```

The unit tests mock Gemini and the database, so they run offline. One integration test uses the local database and is skipped when the database isn't reachable.

## License

MIT. See [LICENSE](LICENSE).
