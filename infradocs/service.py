import os
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from .core import KnowledgeBase, grounded_answer, load_documents

load_dotenv()


def build_knowledge_base() -> KnowledgeBase:
    """Build a fresh index from the current environment and knowledge-base files."""
    directory = Path(os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base"))
    return KnowledgeBase(
        load_documents(directory),
        chunk_size=int(os.getenv("CHUNK_SIZE", "180")),
        overlap=int(os.getenv("CHUNK_OVERLAP", "30")),
    )


@lru_cache(maxsize=1)
def get_api_knowledge_base() -> KnowledgeBase:
    """Return one index per API process; clear the cache after changing source data/config."""
    return build_knowledge_base()


def clear_api_knowledge_base_cache() -> None:
    """Clear the API index cache, for controlled reloads and isolated tests."""
    get_api_knowledge_base.cache_clear()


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
