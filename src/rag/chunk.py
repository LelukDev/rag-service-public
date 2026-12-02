"""Étape 2 : découper chaque fiche en morceaux (chunks) d'environ 500 tokens.

Méthode (cours séance 5) :
- on coupe d'abord sur la structure (paragraphes) au lieu de couper au milieu d'une phrase ;
- on regroupe les paragraphes jusqu'à ~500 tokens, avec ~15 % de recouvrement ;
- chaque chunk commence par une ligne d'en-tête (titre de la fiche) = "contextual chunk".

Usage : uv run python -m rag.chunk
"""
import json

from rag import config


def count_tokens_fn():
    """Compte les tokens avec le tokenizer du modèle d'embedding (le vrai découpage vu par le modèle)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(config.EMBED_MODEL)
    return lambda s: len(tok.encode(s, add_special_tokens=False))


def split_long(paragraph: str, n_tokens, max_tokens: int) -> list[str]:
    """Un paragraphe trop long est coupé en phrases (cas rare)."""
    if n_tokens(paragraph) <= max_tokens:
        return [paragraph]
    parts, current = [], ""
    for sentence in paragraph.replace("\n", " ").split(". "):
        candidate = (current + ". " + sentence) if current else sentence
        if current and n_tokens(candidate) > max_tokens:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def chunk_document(doc: dict, n_tokens, max_tokens=config.CHUNK_TOKENS, overlap=config.CHUNK_OVERLAP) -> list[dict]:
    header = f"Fiche : {doc['title']}"
    paragraphs = []
    for p in doc["text"].split("\n\n"):
        if p.strip():
            paragraphs.extend(split_long(p.strip(), n_tokens, max_tokens))

    chunks, current, current_len = [], [], 0
    for p in paragraphs:
        p_len = n_tokens(p)
        if current and current_len + p_len > max_tokens:
            chunks.append(current)
            # recouvrement : on reprend les derniers paragraphes jusqu'à ~overlap tokens
            kept, kept_len = [], 0
            for q in reversed(current):
                q_len = n_tokens(q)
                if kept_len + q_len > overlap:
                    break
                kept.insert(0, q)
                kept_len += q_len
            current, current_len = kept, kept_len
        current.append(p)
        current_len += p_len
    if current:
        chunks.append(current)

    return [
        {
            "chunk_id": f"{doc['doc_id']}_{i}",
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "url": doc["url"],
            "text": header + "\n" + "\n\n".join(parts),
        }
        for i, parts in enumerate(chunks)
    ]


def main():
    n_tokens = count_tokens_fn()
    docs = [json.loads(l) for l in config.CORPUS_PATH.read_text(encoding="utf-8").splitlines()]
    all_chunks = []
    for d in docs:
        all_chunks.extend(chunk_document(d, n_tokens))
    with open(config.CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    sizes = sorted(n_tokens(c["text"]) for c in all_chunks)
    print(f"{len(docs)} fiches -> {len(all_chunks)} chunks "
          f"(tokens : médiane {sizes[len(sizes)//2]}, max {sizes[-1]})")
    stats_path = config.DATA_DIR / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    stats.update({"n_chunks": len(all_chunks), "chunk_tokens_median": sizes[len(sizes) // 2],
                  "chunk_tokens_max": sizes[-1]})
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
