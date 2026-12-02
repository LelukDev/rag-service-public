"""Appel au LLM local (Ollama) + suivi des tokens, de la latence et du coût."""
import time

import ollama

from rag import config


def cost_usd(tokens_in: int, tokens_out: int) -> float:
    """Coût estimé si le même trafic passait par une API (le modèle local, lui, est gratuit)."""
    return (tokens_in * config.PRICE_IN_PER_M + tokens_out * config.PRICE_OUT_PER_M) / 1_000_000


def chat(messages: list[dict], model: str = config.LLM_MODEL, schema: dict | None = None,
         tools: list | None = None) -> dict:
    """Un appel LLM. Les comptes de tokens sont lus dans la réponse d'Ollama (pas estimés)."""
    t0 = time.perf_counter()
    resp = ollama.chat(
        model=model,
        messages=messages,
        format=schema,        # sortie contrainte par le schéma JSON (si fourni)
        tools=tools,
        options={"temperature": 0},
    )
    msg = resp["message"]
    return {
        "content": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "tokens_in": resp.get("prompt_eval_count") or 0,
        "tokens_out": resp.get("eval_count") or 0,
        "latency_s": time.perf_counter() - t0,
    }
