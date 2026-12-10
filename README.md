# InfraDocs — Enterprise RAG Knowledge Assistant

InfraDocs is a runnable, citation-first Retrieval-Augmented Generation (RAG) portfolio project for infrastructure documentation. It ingests Markdown/text runbooks, chunks them with overlap, retrieves passages using local TF-IDF and cosine similarity, and returns evidence with source citations. Optional OpenAI-compatible generation summarizes only retrieved evidence.

> **Portfolio demo:** included documents are synthetic. This project is not connected to an employer, customer environment, or production system. Never add confidential, personal, customer, or proprietary data to this public repository.

## Features
- Markdown/text ingestion and overlapping chunking with source metadata.
- Local TF-IDF retrieval and cosine-similarity ranking.
- Evidence-first answers, source citations, and low-confidence abstention.
- Optional LLM generation constrained to retrieved context.
- FastAPI endpoint, CLI, sample corpus, and unit tests.

## Quick start
Python 3.10+ recommended.

```bash
git clone https://github.com/OnlineAnuragMishra/InfraDocs.git
cd InfraDocs
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python -m infradocs.cli --question "What should be checked before expanding a storage pool?"
```

Run the API with `uvicorn infradocs.api:app --reload`, then open http://127.0.0.1:8000/docs. Use `POST /ask` with `{"question":"What should be reviewed before a network change?","top_k":4}`. Health check: `GET /health`.

## Add documents
Place authorized `.md` or `.txt` files under `data/knowledge_base/`. The corpus is loaded from this directory. Keep secrets and proprietary material out of this public demo.

## Optional LLM mode
Copy `.env.example` to `.env`, add `LLM_API_KEY`, and run:
```bash
python -m infradocs.cli --question "Summarize backup readiness checks" --llm
```
The retrieved excerpts are sent to the configured provider. Review its data-handling terms before using non-public material. If generation fails, the app falls back to retrieved evidence.

## Configuration
| Variable | Default | Purpose |
|---|---:|---|
| KNOWLEDGE_BASE_DIR | data/knowledge_base | Corpus directory |
| TOP_K | 4 | CLI retrieval count |
| MIN_RELEVANCE | 0.08 | Minimum cosine score |
| CHUNK_SIZE | 180 | Approximate words per chunk |
| CHUNK_OVERLAP | 30 | Overlapping words |
| LLM_API_KEY | unset | Optional provider key |
| LLM_MODEL | gpt-4o-mini | Optional chat model |
| LLM_BASE_URL | OpenAI default | Compatible API base URL |

## Architecture
1. Load local Markdown/text files.
2. Split into overlapping chunks and retain source names.
3. Fit a TF-IDF vectorizer on the corpus.
4. Rank chunks by cosine similarity to the question.
5. Abstain when evidence is missing or below threshold.
6. Return cited excerpts, or optionally summarize only those excerpts with an LLM.

## Tests
Run `python -m unittest discover -s tests -v`.

## Limitations and responsible use
TF-IDF is a lightweight lexical baseline, not semantic embeddings; paraphrases may be missed. The index is rebuilt when loaded, so this starter targets a small demo corpus, not production scale. Retrieved content may be incomplete or stale. Verify against authoritative documentation and approved procedures. Generated output is not an approved change plan; require human review before operational action.

## Roadmap
Semantic embeddings and persistent vector storage; hybrid retrieval and reranking; retrieval evaluation; document-level access controls; UI for uploads and source inspection.
