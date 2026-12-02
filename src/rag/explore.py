"""Lire ses données (conseil du sujet) : 20 fiches et 20 chunks au hasard.

Usage : uv run python -m rag.explore > data/echantillon.txt
"""
import json
import random

from rag import config

rng = random.Random(0)
docs = [json.loads(l) for l in config.CORPUS_PATH.read_text(encoding="utf-8").splitlines()]
chunks = [json.loads(l) for l in config.CHUNKS_PATH.read_text(encoding="utf-8").splitlines()]

print("===== 20 FICHES AU HASARD =====")
for d in rng.sample(docs, min(20, len(docs))):
    print(f"\n--- {d['doc_id']} | {d['title']} | {len(d['text'].split())} mots\n{d['text'][:600]}")

print("\n\n===== 20 CHUNKS AU HASARD =====")
for c in rng.sample(chunks, min(20, len(chunks))):
    print(f"\n--- {c['chunk_id']}\n{c['text']}")
