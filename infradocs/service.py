import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .core import KnowledgeBase, grounded_answer, load_documents

load_dotenv()


def build_knowledge_base() -> KnowledgeBase:
    directory = Path(os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base"))
    return KnowledgeBase(load_documents(directory),
                         chunk_size=int(os.getenv("CHUNK_SIZE", "180")),
                         overlap=int(os.getenv("CHUNK_OVERLAP", "30")))


def answer_question(question: str, kb: KnowledgeBase, top_k: int = 4,
                    min_relevance: float = 0.08, use_llm: bool = False) -> dict:
    result = grounded_answer(kb.search(question, top_k), min_relevance)
    if result["abstained"] or not use_llm or not os.getenv("LLM_API_KEY"):
        return result
    context = "\n\n".join(
        f"SOURCE: {item['source']} (chunk {item['chunk_id']})\n{item['text']}"
        for item in result["evidence"]
    )
    try:
        client = OpenAI(api_key=os.environ["LLM_API_KEY"],
                        base_url=os.getenv("LLM_BASE_URL") or None)
        response = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0,
            messages=[
                {"role": "system", "content": "Answer only from the supplied excerpts. If evidence is insufficient, say so. Do not add facts or operational instructions. Cite source filenames."},
                {"role": "user", "content": f"Question: {question}\n\nExcerpts:\n{context}"},
            ],
        )
        result["answer"] = response.choices[0].message.content or result["answer"]
        result["generation"] = "llm"
    except Exception as exc:
        result["generation_warning"] = f"LLM unavailable; returning retrieved evidence ({type(exc).__name__})."
    return result
