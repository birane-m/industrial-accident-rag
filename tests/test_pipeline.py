"""Tests du pipeline complet, avec une fausse recherche et un faux modèle de langage."""

import pandas as pd
import pytest

from accident_rag.pipeline import RAGPipeline
from accident_rag.retrieval.base import Hit


@pytest.fixture
def accidents():
    return pd.DataFrame(
        {
            "numero_aria": [10, 20, 30],
            "titre": ["Fuite d'ammoniac", "Incendie d'entrepôt", "Explosion de silo"],
            "date": pd.to_datetime(["2006-03-12", None, "1999-07-01"]),
            "url": [f"https://exemple.fr/{i}" for i in (10, 20, 30)],
            "contenu": ["Récit 10.", "Récit 20.", "Récit 30."],
            "causes_premieres": [["Rupture"], [], ["Défauts matériels"]],
            "equipements": [["Flexible"], [], []],
        }
    )


class FixedRetriever:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k=10):
        return [Hit(i, 1.0 / rank) for rank, i in enumerate(self.ids, start=1)][:k]


class FakeGenerator:
    def __init__(self, answer):
        self.answer = answer
        self.messages = None

    def generate(self, messages, on_token=None):
        self.messages = messages
        if on_token:
            on_token(self.answer)
        return self.answer


def test_reponse_et_citations(accidents):
    generator = FakeGenerator("Fuite lors du dépotage [ARIA 10]. Voir aussi [ARIA 99].")
    pipeline = RAGPipeline(FixedRetriever([10, 30]), generator, accidents, k=5)
    answer = pipeline.answer("dépotage d'ammoniac")

    assert [a["numero_aria"] for a in answer.accidents] == [10, 30]
    assert answer.cited == [10]
    assert answer.invalid_citations == [99]  # 99 n'a pas été fourni au modèle : inventé
    assert "[ARIA 10] Fuite d'ammoniac (12/03/2006)" in generator.messages[1]["content"]
    assert set(answer.durations) == {"recherche", "generation"}


def test_k_limite_les_accidents_fournis(accidents):
    pipeline = RAGPipeline(FixedRetriever([10, 20, 30]), FakeGenerator("ok"), accidents, k=2)
    assert len(pipeline.answer("q").accidents) == 2


def test_date_inconnue(accidents):
    pipeline = RAGPipeline(FixedRetriever([20]), FakeGenerator("ok"), accidents)
    assert pipeline.answer("q").accidents[0]["date"] == "date inconnue"


def test_aucun_accident_trouve(accidents):
    generator = FakeGenerator("ne doit pas être appelé")
    answer = RAGPipeline(FixedRetriever([]), generator, accidents).answer("q")
    assert answer.accidents == [] and "Aucun accident" in answer.text
    assert generator.messages is None


def test_sources_avec_liens(accidents):
    generator = FakeGenerator("Résumé [ARIA 30].")
    answer = RAGPipeline(FixedRetriever([10, 30]), generator, accidents).answer("q")
    sources = answer.sources_markdown()
    assert "- [ARIA 10](https://exemple.fr/10) : Fuite d'ammoniac (12/03/2006)\n" in sources
    assert sources.endswith("(cité)")


def test_affichage_progressif(accidents):
    received = []
    RAGPipeline(FixedRetriever([10]), FakeGenerator("texte"), accidents).answer(
        "q", on_token=received.append
    )
    assert received == ["texte"]
