from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import os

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
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size >= 1 and 0 <= overlap < chunk_size")
    words=text.split(); step=chunk_size-overlap
    return [" ".join(words[i:i+chunk_size]) for i in range(0,len(words),step)]

def load_documents(directory: str | Path) -> list[tuple[str,str]]:
    root=Path(directory)
    if not root.exists(): return []
    return [(p.name,p.read_text(encoding="utf-8",errors="replace").strip())
            for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in {".md",".txt"}
            and p.read_text(encoding="utf-8",errors="replace").strip()]

class KnowledgeBase:
    def __init__(self, documents: Iterable[tuple[str,str]], chunk_size: int=180, overlap: int=30):
        self.chunks=[Chunk(part,source,index) for source,content in documents
                     for index,part in enumerate(chunk_text(content,chunk_size,overlap),1)]
        self.vectorizer=None; self.matrix=None; self.semantic=None
        if self.chunks:
            self.vectorizer=TfidfVectorizer(stop_words="english",ngram_range=(1,2),sublinear_tf=True)
            self.matrix=self.vectorizer.fit_transform([c.text for c in self.chunks])
        if os.getenv("RETRIEVAL_MODE","semantic").lower()=="semantic" and self.chunks:
            try:
                from .semantic import SemanticIndex
                self.semantic=SemanticIndex([(c.text,c.source,c.chunk_id) for c in self.chunks],
                    collection_name=os.getenv("CHROMA_COLLECTION","infradocs"),
                    persist_dir=os.getenv("CHROMA_PERSIST_DIR",".chroma"))
            except Exception as exc:
                self.semantic_error=type(exc).__name__

    def search(self, question: str, top_k: int=4) -> list[RetrievedChunk]:
        if top_k<1: raise ValueError("top_k must be at least 1")
        if not question.strip() or not self.chunks: return []
        if self.semantic:
            try:
                return [RetrievedChunk(Chunk(x["text"],x["source"],x["chunk_id"]),x["score"])
                        for x in self.semantic.search(question,top_k)]
            except Exception:
                pass
        query=self.vectorizer.transform([question]); scores=cosine_similarity(query,self.matrix).ravel()
        ranked=np.argsort(scores)[::-1][:top_k]
        return [RetrievedChunk(self.chunks[int(i)],float(scores[i])) for i in ranked if scores[i]>0]

def grounded_answer(results: list[RetrievedChunk], min_relevance: float=0.08) -> dict:
    if not results or results[0].score<min_relevance:
        return {"answer":"I could not find sufficient evidence in the indexed documents to answer that question.",
                "abstained":True,"citations":[],"evidence":[]}
    selected=[x for x in results if x.score>=min_relevance]; citations=[]; evidence=[]
    for x in selected:
        citation=f"{x.chunk.source} · chunk {x.chunk.chunk_id}"
        if citation not in citations: citations.append(citation)
        evidence.append({"source":x.chunk.source,"chunk_id":x.chunk.chunk_id,
                         "score":round(x.score,4),"text":x.chunk.text})
    answer="Relevant guidance found in the indexed documents:\n\n"+"\n\n".join(
        f"- {x.chunk.text} [{x.chunk.source} · chunk {x.chunk.chunk_id}]" for x in selected)
    return {"answer":answer,"abstained":False,"citations":citations,"evidence":evidence}
