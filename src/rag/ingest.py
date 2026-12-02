"""Étape 1 : télécharger les fiches Service-Public, garder ~500 fiches "Logement", nettoyer.

Usage : uv run python -m rag.ingest
"""
import json
import random
import re

from rag import config


def clean_text(text: str) -> str:
    """Nettoyage simple : espaces multiples, lignes vides en trop."""
    text = text.replace("\xa0", " ").replace("\u202f", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def rebuild_text(g) -> str:
    """Recolle les morceaux d'une fiche : introduction, puis chaque section avec son titre (colonne context)."""
    parts, last_section = [], None
    intro = g.iloc[0].get("introduction")
    if isinstance(intro, str) and intro.strip():
        parts.append(intro.strip())
    for _, row in g.iterrows():
        ctx = row.get("context")
        section = " > ".join(str(x) for x in ctx) if ctx is not None and len(ctx) > 0 else None
        if section and section != last_section:
            parts.append(f"## {section}")
            last_section = section
        parts.append(str(row["text"]))
    return "\n\n".join(parts)


def load_gold_doc_ids() -> set[str]:
    """Les fiches citées dans le golden set doivent être dans le corpus."""
    ids = set()
    if config.GOLDEN_PATH.exists():
        for line in config.GOLDEN_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.update(json.loads(line).get("gold_docs", []))
    return ids


def main():
    from datasets import load_dataset

    print(f"Téléchargement de {config.HF_DATASET} ...")
    ds = load_dataset(config.HF_DATASET, split="train")
    print("Colonnes :", ds.column_names)
    # on ne charge pas la colonne d'embeddings (très lourde) : on refait les nôtres
    ds = ds.select_columns([c for c in ["doc_id", "chunk_index", "audience", "theme", "title", "url",
                                        "introduction", "context", "text"] if c in ds.column_names])
    df = ds.to_pandas()
    n_rows = len(df)

    # Le dataset est déjà découpé en chunks : on reconstruit chaque fiche entière
    # pour appliquer NOTRE propre découpage ensuite.
    df = df[df["doc_id"].astype(str).str.startswith("F")]  # F = fiches pratiques / questions-réponses
    df = df[df["audience"].astype(str).str.contains(config.AUDIENCE, na=False)]
    df = df[df["theme"].astype(str).str.contains(config.THEME, na=False)]
    sort_col = "chunk_index" if "chunk_index" in df.columns else "chunk_id"
    df = df.sort_values(["doc_id", sort_col])

    docs = []
    for doc_id, g in df.groupby("doc_id"):
        first = g.iloc[0]
        text = clean_text(rebuild_text(g))
        if len(text) < 200:  # fiches quasi vides
            continue
        docs.append({
            "doc_id": doc_id,
            "title": str(first["title"]),
            "theme": str(first["theme"]),
            "url": str(first["url"]),
            "text": text,
        })
    print(f"{n_rows} lignes -> {len(docs)} fiches '{config.THEME}' ({config.AUDIENCE})")

    # Sélection de ~500 fiches : toutes les fiches du golden set + tirage aléatoire (graine fixe)
    gold = load_gold_doc_ids()
    by_id = {d["doc_id"]: d for d in docs}
    missing = sorted(gold - by_id.keys())
    if missing:
        print(f"ATTENTION : {len(missing)} fiches du golden set absentes du dataset : {missing}")
    selected = [by_id[i] for i in sorted(gold & by_id.keys())]
    others = [d for d in docs if d["doc_id"] not in gold]
    random.Random(config.SEED).shuffle(others)
    selected += others[: max(0, config.N_DOCS - len(selected))]
    selected.sort(key=lambda d: d["doc_id"])

    config.DATA_DIR.mkdir(exist_ok=True)
    with open(config.CORPUS_PATH, "w", encoding="utf-8") as f:
        for d in selected:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    lengths = sorted(len(d["text"].split()) for d in selected)
    stats = {
        "n_docs": len(selected),
        "n_docs_available_in_theme": len(docs),
        "words_total": sum(lengths),
        "words_median": lengths[len(lengths) // 2],
        "words_min": lengths[0],
        "words_max": lengths[-1],
        "gold_docs_missing": missing,
    }
    (config.DATA_DIR / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Corpus écrit dans {config.CORPUS_PATH}")


if __name__ == "__main__":
    main()
