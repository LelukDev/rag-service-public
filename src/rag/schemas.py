"""Sorties structurées (cours séance 4) : le LLM doit renvoyer du JSON conforme à ces schémas."""
from typing import Literal

from pydantic import BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(description="Réponse en français, chaque phrase se termine par sa citation [n]")
    citations: list[int] = Field(description="Numéros des sources utilisées")
    abstain: bool = Field(description="true si les sources ne permettent pas de répondre")


class Verdict(BaseModel):
    """Verdict du juge LLM (cours séance 8)."""
    correct: Literal["yes", "partially", "no"]
    supported_by_sources: bool
    reason: str
