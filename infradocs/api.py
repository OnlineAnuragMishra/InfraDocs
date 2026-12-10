import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import answer_question, get_api_knowledge_base

app = FastAPI(
    title="InfraDocs API",
    version="1.0.0",
    description="Citation-first RAG demo over synthetic infrastructure documents.",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health():
    kb = get_api_knowledge_base()
    return {"status": "ok", "indexed_chunks": len(kb.chunks)}


@app.post("/ask")
def ask(request: AskRequest):
    kb = get_api_knowledge_base()
    if not kb.chunks:
        raise HTTPException(
            status_code=503,
            detail="Knowledge base is empty; add .md or .txt files and reload the API index.",
        )
    return answer_question(
        request.question,
        kb,
        request.top_k,
        float(os.getenv("MIN_RELEVANCE", "0.08")),
        use_llm=bool(os.getenv("LLM_API_KEY")),
    )
