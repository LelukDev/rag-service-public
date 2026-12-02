"""Étape 3 : construire les deux index (BM25 + embeddings denses).

Usage : uv run python -m rag.index
"""
import json
import pickle
import re

import numpy as np

from rag import config

# petite liste de mots vides français pour BM25
STOPWORDS = set("""au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me
même mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une
vos votre vous c d j l à m n s t y été est sont être a ai as avons avez ont avoir est-ce quel quelle quels
quelles comment combien quand peut puis dois doit""".split())


def tokenize(text: str) -> list[str]:
    """Tokenisation pour BM25 : minuscules, mots, sans mots vides."""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def load_chunks() -> list[dict]:
    return [json.loads(l) for l in config.CHUNKS_PATH.read_text(encoding="utf-8").splitlines()]


def passage_prefix() -> str:
    # les modèles e5 attendent des préfixes "query: " / "passage: " ; bge-m3 non
    return "passage: " if "e5" in config.EMBED_MODEL.lower() else ""


def main():
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    chunks = load_chunks()
    texts = [c["text"] for c in chunks]

    print("Index BM25 ...")
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    with open(config.BM25_PATH, "wb") as f:
        pickle.dump(bm25, f)

    print(f"Embeddings avec {config.EMBED_MODEL} ({len(texts)} chunks, peut prendre 10-30 min sur CPU) ...")
    model = SentenceTransformer(config.EMBED_MODEL)
    emb = model.encode([passage_prefix() + t for t in texts], batch_size=16,
                       normalize_embeddings=True, show_progress_bar=True)
    np.save(config.EMB_PATH, emb.astype(np.float32))
    print(f"OK : {emb.shape} sauvegardé dans {config.EMB_PATH}")


if __name__ == "__main__":
    main()
