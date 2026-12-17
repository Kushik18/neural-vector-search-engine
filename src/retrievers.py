"""
Interchangeable retrievers for benchmarking.

Each one has fit(docs) and search(queries, k) -> int array of shape (len(queries), k)
holding document positions, best first.
"""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Row-wise indices of the k highest scores, sorted best first."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class RandomRetriever:
    name = "Random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, docs: list[str]):
        self.n = len(docs)
        return self

    def search(self, queries: list[str], k: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return _top_k(rng.random((len(queries), self.n)), k)


class TfidfRetriever:
    name = "TF-IDF"

    def fit(self, docs: list[str]):
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform(docs)
        return self

    def search(self, queries: list[str], k: int) -> np.ndarray:
        scores = (self.vec.transform(queries) @ self.matrix.T).toarray()
        return _top_k(scores, k)


class BM25Retriever:
    name = "BM25"

    def fit(self, docs: list[str]):
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([_tokenize(d) for d in docs])
        return self

    def search(self, queries: list[str], k: int) -> np.ndarray:
        scores = np.vstack([self.bm25.get_scores(_tokenize(q)) for q in queries])
        return _top_k(scores, k)


class DenseRetriever:
    """Sentence-transformer embeddings in a FAISS inner-product index (cosine)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64):
        self.model_name = model_name
        self.name = model_name.split("/")[-1]
        self.batch_size = batch_size

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size,
                                 normalize_embeddings=True,
                                 convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)

    def fit(self, docs: list[str]):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name, device="cpu")
        emb = self._encode(docs)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        return self

    def search(self, queries: list[str], k: int) -> np.ndarray:
        _, idx = self.index.search(self._encode(queries), k)
        return idx
