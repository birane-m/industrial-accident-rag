"""Tests de la recherche par embeddings (avec un faux modèle, sans Ollama)."""

import pytest

from accident_rag.retrieval.dense import DenseRetriever, load_embeddings, save_embeddings

IDS = [101, 102, 103, 104]
TEXTS = [
    "fuite ammoniac camion citerne dépotage",
    "incendie entrepôt pneumatiques",
    "explosion réservoir propane incendie",
    "pollution rivière effluents station",
]


@pytest.fixture
def retriever(fake_embedder):
    return DenseRetriever(fake_embedder, IDS, fake_embedder.embed(TEXTS))


def test_document_le_plus_proche_en_tete(retriever):
    assert retriever.search("fuite ammoniac")[0].numero_aria == 101


def test_scores_decroissants_et_cosinus(retriever):
    hits = retriever.search("incendie réservoir", k=4)
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0001 <= s <= 1.0001 for s in scores)


def test_k_plus_grand_que_le_corpus(retriever):
    assert len(retriever.search("incendie", k=50)) == 4


def test_requete_vide(retriever):
    assert retriever.search("   ") == []


def test_prefixe_ajoute_a_la_question_seulement(fake_embedder):
    vectors = fake_embedder.embed(TEXTS)
    retriever = DenseRetriever(fake_embedder, IDS, vectors, query_prefix="Query: ")
    retriever.search("incendie")
    assert fake_embedder.calls[-1] == ["Query: incendie"]
    assert fake_embedder.calls[0] == TEXTS  # les récits ont été encodés sans préfixe


def test_aller_retour_sauvegarde(fake_embedder, retriever, tmp_path):
    save_embeddings(tmp_path / "modele", IDS, fake_embedder.embed(TEXTS), model="faux")
    ids, vectors, model = load_embeddings(tmp_path / "modele")
    assert ids == IDS and model == "faux" and vectors.shape == (4, 64)
    reloaded = DenseRetriever.load(tmp_path / "modele", fake_embedder)
    assert reloaded.search("pollution rivière") == retriever.search("pollution rivière")


def test_longueurs_differentes(fake_embedder):
    with pytest.raises(ValueError):
        DenseRetriever(fake_embedder, [1, 2], fake_embedder.embed(["un seul texte"]))
