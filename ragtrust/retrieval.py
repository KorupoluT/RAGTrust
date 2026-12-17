import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import DEFAULT_EMBEDDING_MODEL

class VectorRetriever:
    def __init__(self, model_name=DEFAULT_EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []

    def fit(self, chunks):
        if not chunks:
            raise ValueError("No chunks available. Add documents to the knowledge base.")
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        vectors = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False
        ).astype("float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        return self

    def search(self, query, top_k=5):
        if self.index is None:
            raise RuntimeError("Retriever has not been fitted.")
        q = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        k = min(max(1, int(top_k)), len(self.chunks))
        scores, indices = self.index.search(q, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                item = dict(self.chunks[int(idx)])
                item["similarity"] = float(score)
                results.append(item)
        return results
