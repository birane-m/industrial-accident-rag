"""Interface commune à toutes les méthodes de recherche.

Chaque méthode (BM25, embeddings, hybride) expose la même méthode `search`, ce qui permet
de les évaluer avec le même code et de les interchanger dans le pipeline.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Hit:
    """Un accident retrouvé : son numéro ARIA et son score (plus il est élevé, plus il est proche).

    Les scores ne sont comparables qu'à l'intérieur d'une même méthode.
    """

    numero_aria: int
    score: float


class Retriever(Protocol):
    """Ce que doit savoir faire une méthode de recherche."""

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Renvoie au plus k accidents, du plus proche au moins proche."""
        ...
