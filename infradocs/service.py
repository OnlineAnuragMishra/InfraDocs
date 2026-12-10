import os
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from .core import KnowledgeBase, grounded_answer, load_documents

load_dotenv()


@lru_cache(maxsize=4)
def _cached_api_knowledge_base(directory: str, chunk_size: int, overlap: int,
                              retrieval_mode: str, collection_name: str,
                              persist_dir: str) -> KnowledgeBase:
    """Cache indexes by their effective configuration, not just by process."""
    previous_mode = os.environ.get("RETRIEVAL_MODE")
    previous_collection = os.environ.get("CHROMA_COLLECTION")
    previous_persist = os.environ.get("CHROMA_PERSIST_DIR")
    try:
        os.environ["RETRIEVAL_MODE"] = retrieval_mode
        os.environ["CHROMA_COLLECTION"] = collection_name
        os.environ["CHROMA_PERSIST_DIR"] = persist_dir
        return KnowledgeBase(
            load_documents(Path(directory)),
            chunk_size=chunk_size,
            overlap=overlap,
        )
    finally:
        for key, value in (
            ("RETRIEVAL_MODE", previous_mode),
            ("CHROMA_COLLECTION", previous_collection),
            ("CHROMA_PERSIST_DIR", previous_persist),
        ):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def build_knowledge_base() -> KnowledgeBase:
    """Build a fresh index from the current environment and knowledge-base files."""
    directory = str(Path(os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base")).resolve())
    return KnowledgeBase(
        load_documents(directory),
        chunk_size=int(os.getenv("CHUNK_SIZE", "180")),
        overlap=int(os.getenv("CHUNK_OVERLAP", "30")),
    )


def get_api_knowledge_base() -> KnowledgeBase:
    """Return a cached API index for the current data directory and retrieval settings."""
    directory = str(Path(os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base")).resolve())
    return _cached_api_knowledge_base(
        directory,
        int(os.getenv("CHUNK_SIZE", "180")),
        int(os.getenv("CHUNK_OVERLAP", "30")),
        os.getenv("RETRIEVAL_MODE", "semantic").lower(),
        os.getenv("CHROMA_COLLECTION", "infradocs"),
        os.getenv("CHROMA_PERSIST_DIR", ".chroma"),
    )


def clear_api_knowledge_base_cache() -> None:
    """Clear cached API indexes after documents or configuration are changed."""
    _cached_api_knowledge_base.cache_clear()


def answer_question(question: str, kb: KnowledgeBase, top_k: int = 4,
                    min_relevance: float = 0.25, use_llm: bool = False) -> dict:
    result = grounded_answer(kb.search(question, top_k), min_relevance)
    if result["abstained"] or not use_llm or not os.getenv("LLM_API_KEY"):
        return result
    context = "\n\n".join(
        f"SOURCE: {x['source']} (chunk {x['chunk_id']})\n{x['text']}"
        for x in result["evidence"]
    )
    try:
        client = OpenAI(
            api_key=os.environ["LLM_API_KEY"],
            base_url=os.getenv("LLM_BASE_URL") or None,
        )
        response = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            temperature=0,
            messages=[
                {"role": "system", "content": "Answer only from supplied excerpts. If insufficient, say so. Do not invent facts or operational instructions. Cite source filenames."},
                {"role": "user", "content": f"Question: {question}\n\nExcerpts:\n{context}"},
            ],
        )
        result["answer"] = response.choices[0].message.content or result["answer"]
        result["generation"] = "llm"
    except Exception as exc:
        result["generation_warning"] = (
            f"LLM unavailable; retrieved evidence returned ({type(exc).__name__})."
        )
    return result
