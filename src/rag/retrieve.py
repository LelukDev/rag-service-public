"""Recherche : BM25, dense, fusion RRF, reranking par cross-encoder."""
import pickle
import time

import numpy as np

from rag import config
from rag.index import load_chunks, tokenize


def rrf(rankings: list[list[int]], k: int = config.RRF_K) -> list[int]:
    """Reciprocal Rank Fusion : score(d) = somme de 1 / (k + rang). On fusionne des rangs, pas des scores."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.chunks = load_chunks()
        with open(config.BM25_PATH, "rb") as f:
            self.bm25 = pickle.load(f)
        self.emb = np.load(config.EMB_PATH)
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        self._reranker = None  # chargé seulement si on en a besoin

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(config.RERANK_MODEL, max_length=512)
        return self._reranker

    def bm25_search(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return list(np.argsort(-scores)[:k])

    def dense_search(self, query: str, k: int) -> list[int]:
        prefix = "query: " if "e5" in config.EMBED_MODEL.lower() else ""
        q = self.embedder.encode([prefix + query], normalize_embeddings=True)[0]
        scores = self.emb @ q  # vecteurs normalisés -> produit scalaire = cosinus
        return list(np.argsort(-scores)[:k])

    def search(self, query: str, mode: str = "hybrid_rerank", k: int = config.TOP_K_FINAL) -> tuple[list[dict], float]:
        """mode = "bm25" | "hybrid" | "hybrid_rerank". Renvoie (chunks, latence en secondes)."""
        t0 = time.perf_counter()
        if mode == "bm25":
            ids = self.bm25_search(query, k)
        else:
            fused = rrf([self.bm25_search(query, config.TOP_K_EACH),
                         self.dense_search(query, config.TOP_K_EACH)])
            if mode == "hybrid":
                ids = fused[:k]
            elif mode == "hybrid_rerank":
                cands = fused[: config.RERANK_CANDIDATES]
                scores = self.reranker.predict([(query, self.chunks[i]["text"]) for i in cands])
                ids = [cands[j] for j in np.argsort(-scores)[:k]]
            else:
                raise ValueError(f"mode inconnu : {mode}")
        return [self.chunks[i] for i in ids], time.perf_counter() - t0
