"""Ajoute le score du juge à un eval/results.jsonl déjà calculé (sans relancer la génération).

Usage : uv run python eval/judge_results.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import verdict_score  # noqa: E402
from run_eval import fmt, judge, summarize  # noqa: E402

from rag import config  # noqa: E402
from rag.index import load_chunks  # noqa: E402


class Chunks:  # le juge n'a besoin que du texte des chunks
    chunks = load_chunks()


golden = {q["id"]: q for q in map(json.loads, Path("eval/golden.jsonl").read_text(encoding="utf-8").splitlines())}
path = Path("eval/results.jsonl")
rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

for r in rows:
    item = golden[r["id"]]
    if item["category"] in ("factual", "multi_doc") or (item["category"] == "injection" and item["gold_docs"]):
        r["verdict"] = judge(item, r, Chunks)
        r["score"] = verdict_score(r["verdict"])
        print(r["id"], r["score"])

path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
summary = {"all": summarize(rows), "test (held-out)": summarize([r for r in rows if r["split"] == "test"])}
Path("eval/summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
lines = [f"Modèle : {config.LLM_MODEL} | juge : {config.JUDGE_MODEL} | embeddings : {config.EMBED_MODEL} "
         f"| reranker : {config.RERANK_MODEL}", "", "| métrique | all | test (held-out) |", "|---|---|---|"]
for k in summary["all"]:
    lines.append(f"| {k} | {fmt(summary['all'][k])} | {fmt(summary['test (held-out)'][k])} |")
Path("eval/summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
