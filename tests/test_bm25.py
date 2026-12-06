"""Tests de la recherche BM25 sur un petit corpus construit à la main."""

import pytest

from accident_rag.retrieval.bm25 import BM25Retriever

IDS = [101, 102, 103, 104]
TEXTS = [
    "Fuite d'ammoniac lors du dépotage d'un camion-citerne dans une laiterie.",
    "Incendie dans un entrepôt de stockage de pneumatiques.",
    "Explosion d'un réservoir de propane suivie d'un incendie.",
    "Pollution d'une rivière par des effluents d'une station d'épuration.",
]


@pytest.fixture
def retriever():
    return BM25Retriever(stem=False).build(IDS, TEXTS)


def test_document_le_plus_proche_en_tete(retriever):
    hits = retriever.search("fuite d'ammoniac pendant un dépotage")
    assert hits[0].numero_aria == 101


def test_scores_decroissants(retriever):
    hits = retriever.search("incendie réservoir")
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert {hit.numero_aria for hit in hits} == {102, 103}


def test_documents_sans_mot_commun_exclus(retriever):
    hits = retriever.search("pollution rivière")
    assert [hit.numero_aria for hit in hits] == [104]


def test_requete_sans_mot_connu(retriever):
    assert retriever.search("tremblement de terre") == []
    assert retriever.search("") == []


def test_k_limite_le_nombre_de_resultats(retriever):
    assert len(retriever.search("incendie réservoir", k=1)) == 1
    # k plus grand que le corpus : pas d'erreur
    assert len(retriever.search("incendie", k=50)) == 2


def test_requete_sans_accents(retriever):
    assert retriever.search("depotage")[0].numero_aria == 101


def test_avec_racinisation():
    pytest.importorskip("Stemmer")
    retriever = BM25Retriever(stem=True).build(IDS, TEXTS)
    # « incendies » (pluriel) retrouve les documents qui contiennent « incendie »
    assert {hit.numero_aria for hit in retriever.search("incendies")} == {102, 103}


def test_aller_retour_sauvegarde(retriever, tmp_path):
    retriever.save(tmp_path / "bm25")
    reloaded = BM25Retriever.load(tmp_path / "bm25")
    query = "explosion d'un réservoir"
    assert reloaded.search(query) == retriever.search(query)
    assert reloaded.stem is False


def test_recherche_avant_construction():
    with pytest.raises(RuntimeError):
        BM25Retriever().search("incendie")


def test_longueurs_differentes():
    with pytest.raises(ValueError):
        BM25Retriever(stem=False).build([1, 2], ["un seul texte"])
