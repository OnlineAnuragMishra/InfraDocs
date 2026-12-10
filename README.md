# InfraDocs — Enterprise RAG Knowledge Assistant

InfraDocs is a portfolio RAG application for infrastructure documentation. It ingests Markdown/text runbooks, chunks them with overlap, embeds chunks with Sentence Transformers, stores vectors in ChromaDB, retrieves relevant passages, and returns cited evidence. Optional OpenAI-compatible generation summarizes only retrieved evidence.

> Demo only: included documents are synthetic. Do not add employer, customer, personal, or proprietary information.

## Features
- Markdown/text ingestion and overlapping chunks with source metadata.
- Semantic embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Persistent ChromaDB vector storage and cosine-distance retrieval.
- TF-IDF lexical fallback if semantic dependencies/model initialization are unavailable.
- Citation-first answers, configurable abstention, optional grounded LLM synthesis.
- FastAPI endpoint, CLI, sample runbooks, unit tests, and GitHub Actions.

## Quick start
Python 3.10+:
```bash
git clone https://github.com/OnlineAnuragMishra/InfraDocs.git
cd InfraDocs
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m infradocs.cli --question "What should be checked before expanding a storage pool?"
uvicorn infradocs.api:app --reload
```
Open `http://127.0.0.1:8000/docs` and call `POST /ask`.

## Optional LLM
Set `LLM_API_KEY` in your local `.env` file. Optional settings: `LLM_MODEL`, `LLM_BASE_URL`. Never commit API keys. The LLM receives retrieved excerpts only; verify provider data-handling terms before using non-public material.

## Configuration
`KNOWLEDGE_BASE_DIR`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MIN_RELEVANCE`, `RETRIEVAL_MODE=semantic|tfidf`, `CHROMA_COLLECTION`, `CHROMA_PERSIST_DIR`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`.

## Tests
`python -m unittest discover -s tests -v`

## Architecture
1. Load and chunk local documents.
2. Embed chunks with Sentence Transformers.
3. Persist vectors and metadata in ChromaDB.
4. Retrieve top matches using cosine distance; use TF-IDF fallback if needed.
5. Abstain below the configured relevance threshold.
6. Return source citations; optionally synthesize a response using only retrieved evidence.

## Limitations and responsible use
The included corpus is synthetic and small. Embedding model quality and retrieval thresholds need evaluation on a representative, authorized dataset. Retrieved documents can be stale or incomplete. LLM output is not an approved change plan. Require human review before operational action.

## Roadmap
Retrieval evaluation, reranking, access controls, upload UI, and document-level permissions.
