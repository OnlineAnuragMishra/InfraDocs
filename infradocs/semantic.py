"""Sentence-Transformer embeddings stored in a persistent Chroma collection."""
from __future__ import annotations
import chromadb
from sentence_transformers import SentenceTransformer

class SemanticIndex:
    def __init__(self, records, collection_name="infradocs", persist_dir=".chroma"):
        self.model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.client=chromadb.PersistentClient(path=persist_dir)
        self.collection=self.client.get_or_create_collection(
            name=collection_name,metadata={"hnsw:space":"cosine"})
        ids=[f"{source}-{chunk_id}" for _,source,chunk_id in records]
        texts=[text for text,_,_ in records]
        if records:
            self.collection.upsert(ids=ids,documents=texts,
                metadatas=[{"source":source,"chunk_id":chunk_id} for _,source,chunk_id in records],
                embeddings=self.model.encode(texts,normalize_embeddings=True).tolist())
    def search(self, query, top_k=4):
        vector=self.model.encode([query],normalize_embeddings=True).tolist()
        result=self.collection.query(query_embeddings=vector,n_results=min(top_k,self.collection.count()))
        rows=[]
        for doc,meta,distance in zip(result["documents"][0],result["metadatas"][0],result["distances"][0]):
            rows.append({"text":doc,"source":meta["source"],"chunk_id":int(meta["chunk_id"]),
                         "score":max(0.0,1.0-float(distance))})
        return rows
