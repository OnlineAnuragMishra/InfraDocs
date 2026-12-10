from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    chunk_id: int


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


def chunk_text(text: str, chunk_size: int = 180, overlap: int = 30) -> list[str]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    words = text.split()
    step = chunk_size - overlap
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), step)]


def load_documents(directory: str | Path) -> list[tuple[str, str]]:
    root = Path(directory)
    if not root.exists():
        return []
    documents = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            content = path.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                documents.append((path.name, content))
    return documents


class KnowledgeBase:
    def __init__(self, documents: Iterable[tuple[str, str]], chunk_size: int = 180, overlap: int = 30):
        self.chunks = [
            Chunk(part, source, index)
            for source, content in documents
            for index, part in enumerate(chunk_text(content, chunk_size, overlap), start=1)
        ]
        self.vectorizer = None
        self.matrix = None
        if self.chunks:
            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self.matrix = self.vectorizer.fit_transform([chunk.text for chunk in self.chunks])

    def search(self, question: str, top_k: int = 4) -> list[RetrievedChunk]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not question.strip() or self.vectorizer is None:
            return []
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix).ravel()
        ranked = np.argsort(scores)[::-1][:top_k]
        return [RetrievedChunk(self.chunks[int(i)], float(scores[i])) for i in ranked if scores[i] > 0]


def grounded_answer(results: list[RetrievedChunk], min_relevance: float = 0.08) -> dict:
    if not results or results[0].score < min_relevance:
        return {"answer": "I could not find sufficient evidence in the indexed documents to answer that question.",
                "abstained": True, "citations": [], "evidence": []}
    selected = [item for item in results if item.score >= min_relevance]
    evidence, citations = [], []
    for item in selected:
        citation = f"{item.chunk.source} · chunk {item.chunk.chunk_id}"
        evidence.append({"source": item.chunk.source, "chunk_id": item.chunk.chunk_id,
                         "score": round(item.score, 4), "text": item.chunk.text})
        if citation not in citations:
            citations.append(citation)
    answer = "Relevant guidance found in the indexed documents:\n\n" + "\n\n".join(
        f"- {item.chunk.text} [{item.chunk.source} · chunk {item.chunk.chunk_id}]" for item in selected
    )
    return {"answer": answer, "abstained": False, "citations": citations, "evidence": evidence}
