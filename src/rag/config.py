"""Tous les réglages du projet au même endroit (modifiables via le fichier .env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CORPUS_PATH = DATA_DIR / "corpus.jsonl"    # ~500 fiches nettoyées
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"    # morceaux (chunks) + métadonnées
EMB_PATH = DATA_DIR / "embeddings.npy"     # vecteurs denses des chunks
BM25_PATH = DATA_DIR / "bm25.pkl"          # index BM25
GOLDEN_PATH = ROOT / "eval" / "golden.jsonl"

# Corpus
HF_DATASET = "AgentPublic/service-public"
THEME = "Logement"            # on garde un seul thème cohérent
AUDIENCE = "Particuliers"
N_DOCS = 500
SEED = 42

# Découpage (cours séance 5 : 300-800 tokens, 10-20 % de recouvrement)
CHUNK_TOKENS = 500
CHUNK_OVERLAP = 75            # 15 %

# Modèles
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen2.5:7b")   # autre famille que le générateur

# Recherche
TOP_K_EACH = 30        # candidats BM25 et candidats denses
RRF_K = 60             # constante RRF du cours
RERANK_CANDIDATES = 30 # le cours dit ~50 ; 30 pour garder une latence correcte sur CPU
TOP_K_FINAL = 5        # chunks donnés au LLM

# Agent
MAX_ITERATIONS = 8

# Coût (prix de référence d'une API équivalente, USD par million de tokens)
PRICE_IN_PER_M = float(os.getenv("PRICE_IN_PER_M", "0.15"))
PRICE_OUT_PER_M = float(os.getenv("PRICE_OUT_PER_M", "0.60"))

ABSTAIN_TEXT = "Non trouvé dans les sources."
