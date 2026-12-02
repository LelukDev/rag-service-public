"""Agent (cours séance 6) : boucle ReAct avec appels d'outils natifs d'Ollama.

Outils : search (lecture seule) et final_answer. Le code garde le contrôle :
- max_iterations = 8, détection de blocage (même appel répété), outil inconnu -> erreur renvoyée au modèle ;
- on journalise toujours la raison de l'arrêt (stop_reason).

Usage : uv run python -m rag.agent "Mon propriétaire peut-il garder mon dépôt de garantie ?"
"""
import json
import sys
import time

from rag import config
from rag.generate import SYSTEM_PROMPT, check_citations
from rag.llm import chat, cost_usd
from rag.schemas import Answer

TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Cherche dans les fiches Service-Public (thème logement). Renvoie des extraits numérotés [n].",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "requête de recherche en français"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "final_answer",
        "description": "Donne la réponse finale à l'utilisateur. Appelle cet outil pour terminer.",
        "parameters": {"type": "object", "properties": {
            "answer": {"type": "string", "description": "réponse, chaque phrase finit par [n]"},
            "citations": {"type": "array", "items": {"type": "integer"}},
            "abstain": {"type": "boolean"}},
            "required": ["answer", "citations", "abstain"]}}},
]

AGENT_PROMPT = SYSTEM_PROMPT.replace(
    "Réponds en JSON avec les champs : answer, citations, abstain.",
    "Utilise l'outil search (une ou plusieurs fois si la question a plusieurs parties), "
    "puis termine TOUJOURS par l'outil final_answer.")


def run_agent(question: str, retriever, mode: str = "hybrid_rerank") -> dict:
    messages = [{"role": "system", "content": AGENT_PROMPT}, {"role": "user", "content": question}]
    sources: list[dict] = []          # toutes les sources vues, numérotées globalement
    trace, seen_calls = [], set()
    tokens_in = tokens_out = 0
    t0 = time.perf_counter()
    stop_reason, final = "max_iterations", None
    n_hallucinated = 0

    for _ in range(config.MAX_ITERATIONS):
        out = chat(messages, tools=TOOLS)
        tokens_in += out["tokens_in"]
        tokens_out += out["tokens_out"]

        if not out["tool_calls"]:
            # le modèle a répondu en texte sans appeler final_answer : on prend ce texte
            final = Answer(answer=out["content"] or config.ABSTAIN_TEXT, citations=[], abstain=not out["content"])
            stop_reason = "done_text"
            break

        messages.append({"role": "assistant", "content": out["content"], "tool_calls": out["tool_calls"]})
        stuck = False
        for tc in out["tool_calls"]:
            name, args = tc["function"]["name"], dict(tc["function"]["arguments"] or {})
            key = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
            trace.append({"tool": name, "args": args})
            if key in seen_calls:
                stuck = True
            seen_calls.add(key)

            if name == "search" and isinstance(args.get("query"), str):
                chunks, _lat = retriever.search(args["query"], mode=mode)
                start = len(sources)
                sources.extend(chunks)
                obs = "\n\n".join(
                    f'<source id="{start + i + 1}" doc="{c["doc_id"]}">\n'
                    f'{c["text"].replace("</source", "&lt;/source")}\n</source>'
                    for i, c in enumerate(chunks))
            elif name == "final_answer":
                try:
                    final = Answer.model_validate(args)
                except Exception as e:  # arguments invalides -> on renvoie l'erreur au modèle
                    obs = f"Erreur : arguments invalides ({e})."
                else:
                    stop_reason = "done"
                    break
            else:
                n_hallucinated += 1
                obs = f"Erreur : outil inconnu '{name}'. Outils disponibles : search, final_answer."
            messages.append({"role": "tool", "content": obs})

        if final is not None and stop_reason == "done":
            break
        if stuck:
            stop_reason = "stuck"
            break

    if final is None:
        final = Answer(answer=config.ABSTAIN_TEXT, citations=[], abstain=True)
    final, checks = check_citations(final, len(sources))
    retrieved = list(dict.fromkeys(c["doc_id"] for c in sources))  # ordre conservé, sans doublons
    return {
        "answer": final.answer,
        "abstain": final.abstain,
        "citations": [sources[n - 1]["doc_id"] for n in final.citations],
        "retrieved": retrieved,
        "checks": checks,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_s": time.perf_counter() - t0,
        "tool_calls": trace,
        "n_hallucinated_tools": n_hallucinated,
        "stop_reason": stop_reason,
        "cost_usd": cost_usd(tokens_in, tokens_out),
    }


if __name__ == "__main__":
    from rag.retrieve import Retriever

    q = " ".join(sys.argv[1:]) or "Mon propriétaire peut-il garder mon dépôt de garantie ?"
    print(json.dumps(run_agent(q, Retriever()), indent=2, ensure_ascii=False))
