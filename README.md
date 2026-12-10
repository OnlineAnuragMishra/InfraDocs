# InfraDocs — Enterprise RAG Knowledge Assistant

InfraDocs is a small, runnable Retrieval-Augmented Generation (RAG) starter for infrastructure documentation. It ingests Markdown and text runbooks, splits them into searchable chunks, retrieves relevant passages with TF-IDF vectorization and cosine similarity, and produces an answer grounded in those passages with source citations.

> **Scope:** This is a portfolio/demo project using synthetic infrastructure documentation. It is not connected to any employer, customer environment, or production system.

## Features
- Ingest local `.md` and `.txt` documents.
- Configurable overlapping text chunking.
- TF-IDF vector retrieval with cosine similarity (local; no external embedding service required).
- Grounded extractive answers by default; optional OpenAI-compatible LLM answer generation.
- Source citations with file name and chunk number.
- Abstains when retrieval confidence is below a configurable threshold.
- FastAPI endpoint and a simple command-line interface.
- Unit tests for chunking, retrieval, and grounded answers.

## Quick start

Python 3.10+ is recommended.

```bash
git clone https://github.com/OnlineAnuragMishra/InfraDocs.git
cd InfraDocs
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Ask the sample knowledge base:

```bash
python -m infradocs.cli --question "What should be checked before expanding a storage pool?"
```

Run the API:

```bash
uvicorn infradocs.api:app --reload
```

Then open `http://127.0.0.1:8000/docs` and use `POST /ask`.

## Add your own documents
Place Markdown or plain-text runbooks in `data/knowledge_base/`, then ask a question. InfraDocs loads documents from that directory on each app start. Keep confidential, customer, personal, and proprietary information out of this public demo.

## Optional LLM mode
Without credentials, InfraDocs returns a concise answer assembled from retrieved evidence. To use an OpenAI-compatible chat endpoint, set:

```bash
# .env (do not commit secrets)
LLM_API_KEY=your_key
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
```

The LLM is instructed to answer only from retrieved context. Citations are appended by the application from the retrieved source chunks. Never treat generated recommendations as validated change instructions.

## Configuration
- `KNOWLEDGE_BASE_DIR`: document directory (default: `data/knowledge_base`)
- `TOP_K`: number of chunks to retrieve (default: 4)
- `MIN_RELEVANCE`: minimum cosine similarity required (default: 0.08)
- `CHUNK_SIZE`: approximate chunk size in words (default: 180)
- `CHUNK_OVERLAP`: overlapping words (default: 30)
- `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`: optional LLM settings

## Architecture

1. **Load** Markdown/text files from the knowledge-base directory.
2. **Chunk** content with overlap while retaining source metadata.
3. **Index** chunks with a scikit-learn TF-IDF vectorizer.
4. **Retrieve** top matching chunks using cosine similarity.
5. **Generate** an evidence-grounded answer (extractive by default, optional LLM).
6. **Cite** each source as `[filename.md · chunk N]`.

## Example API request

```json
{
  "question": "What should be reviewed before a firmware update?",
  "top_k": 4
}
```

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Limitations and responsible use
- TF-IDF is a lightweight local retrieval baseline, not a semantic embedding model. Synonyms and paraphrases may be missed.
- The sample content is synthetic and intentionally generic.
- A retrieved passage can be incomplete or outdated; verify against authoritative vendor documentation and approved procedures.
- Do not execute operational changes based solely on generated output.
- The optional LLM mode sends retrieved text to the configured API provider. Review that provider's data handling terms before using non-public documents.

## Roadmap
- Add semantic embeddings and a persistent vector store.
- Add document-level access controls and ingestion metadata.
- Add evaluation datasets for retrieval recall and groundedness.
- Add hybrid retrieval and reranking.
