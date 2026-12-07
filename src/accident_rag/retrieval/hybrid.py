"""Recherche hybride : fusion des classements de plusieurs méthodes par RRF.

RRF (Reciprocal Rank Fusion, Cormack et al., 2009) : chaque méthode classe les accidents, et
un accident reçoit, pour chaque méthode, 1 / (k + rang). On additionne, puis on trie.

Exemple avec k = 60 : un accident 1er pour BM25 et 3e pour bge-m3 obtient
1/61 + 1/63 ≈ 0,0323 ; un accident 1er pour BM25 seulement obtient 1/61 ≈ 0,0164.
Être bien classé par les deux méthodes l'emporte.

Pourquoi des rangs et pas des scores : un score BM25 (par exemple 9,6) et un cosinus (0,84)
ne sont pas sur la même échelle. Les combiner demanderait une normalisation arbitraire ;
les rangs, eux, sont directement comparables. La constante k atténue l'écart entre les
premiers rangs, pour qu'une méthode ne domine pas l'autre à elle seule.
"""

from collections import defaultdict
from collections.abc import Sequence

from accident_rag.retrieval.base import Hit, Retriever


class HybridRetriever:
    """Combine plusieurs méthodes de recherche par fusion de leurs classements (RRF)."""

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, depth: int = 100):
        """
        retrievers : méthodes à combiner (par exemple BM25 et bge-m3).
        rrf_k : constante de la formule 1 / (k + rang) ; 60 est la valeur de l'article d'origine.
        depth : nombre de résultats demandés à chaque méthode avant la fusion.
        """
        if not retrievers:
            raise ValueError("Il faut au moins une méthode à combiner")
        self.retrievers = list(retrievers)
        self.rrf_k = rrf_k
        self.depth = depth

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Renvoie les k accidents au meilleur score RRF, du plus élevé au plus faible."""
        scores: dict[int, float] = defaultdict(float)
        for retriever in self.retrievers:
            hits = retriever.search(query, k=max(k, self.depth))
            for rank, hit in enumerate(hits, start=1):
                scores[hit.numero_aria] += 1.0 / (self.rrf_k + rank)
        # À score égal, le plus petit numéro ARIA d'abord : résultat reproductible.
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [Hit(numero_aria, score) for numero_aria, score in ranked[:k]]
