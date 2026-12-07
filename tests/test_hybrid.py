"""Tests de la fusion de classements (RRF), avec de fausses méthodes de recherche."""

import pytest

from accident_rag.retrieval.base import Hit
from accident_rag.retrieval.hybrid import HybridRetriever


class FixedRetriever:
    """Fausse méthode qui renvoie toujours le même classement."""

    def __init__(self, ranking):
        self.ranking = ranking

    def search(self, query, k=10):
        return [Hit(i, 1.0) for i in self.ranking][:k]


def test_accident_classe_par_les_deux_methodes_en_tete():
    bm25 = FixedRetriever([1, 2, 3])
    dense = FixedRetriever([4, 5, 1])
    hits = HybridRetriever([bm25, dense], rrf_k=60).search("question")
    assert hits[0].numero_aria == 1  # 1er et 3e : bien classé partout
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 63)


def test_tous_les_accidents_sont_fusionnes():
    hits = HybridRetriever([FixedRetriever([1, 2]), FixedRetriever([3])]).search("q", k=10)
    assert {hit.numero_aria for hit in hits} == {1, 2, 3}


def test_egalite_departagee_par_numero():
    # 1 et 3 sont tous deux premiers d'une méthode : même score, le plus petit numéro d'abord
    hits = HybridRetriever([FixedRetriever([3]), FixedRetriever([1])]).search("q")
    assert [hit.numero_aria for hit in hits] == [1, 3]


def test_k_limite_le_resultat():
    hits = HybridRetriever([FixedRetriever([1, 2, 3, 4])]).search("q", k=2)
    assert len(hits) == 2


def test_methode_sans_resultat():
    hits = HybridRetriever([FixedRetriever([]), FixedRetriever([7])]).search("q")
    assert [hit.numero_aria for hit in hits] == [7]


def test_aucune_methode():
    with pytest.raises(ValueError):
        HybridRetriever([])
